#!/usr/bin/env python3
"""
run_machine_worker.py
Single-Machine Concurrent Shot Pool Runner for Cloud RTX 4090 White-Model Production.

Features (implementing Turns 8–22 best practices):
  - Fixed-size worker pool (default 6 concurrent `agy-worker -p` processes per machine,
    sweet spot for 1 Google AI Ultra 20x account + 64GB~128GB RAM).
  - Strict per-shot directory isolation (`/data/workspaces/{shot_id}/`) so concurrent agents
    never overwrite or pollute each other's files.
  - Fault isolation (`try...except` + up to 2 automatic retries per shot): a single difficult
    shot NEVER cancels the remaining shots in the queue.
  - Optional `--dual-model-pool` flag: routes first 50% of shots to Gemini 4 and second 50%
    to Claude Sonnet so one Ultra 20x account bypasses the 5-hour rolling quota lock.
  - Optional `--rclone-dest` streaming upload: pushes `{id}.zip` -> `comparison.mp4` -> `{id}.zip.sha256`
    in exact V1.1 order over direct gigabit network (0 proxy traffic) right as each shot finishes!
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ID_REGEX = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def direct_network_env() -> dict:
    """Strip all proxy variables so rclone/object-storage transfers run at full direct speed."""
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    return env


def stream_upload_quarantine(
    delivery_dir: Path,
    scratch_dir: Path,
    quarantine_dir: Path,
    shot_id: str,
    rclone_dest: str,
) -> str:
    """Save & optionally upload quarantined clip evidence (comparison.mp4 + critic verdicts + QA sheets)
    so stubborn edge cases NEVER loop 70 times or block the batch — they isolate cleanly for quick review!"""
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("comparison.mp4",):
        src = delivery_dir / fn
        if src.is_file():
            shutil.copy2(src, quarantine_dir / fn)
    for vp in sorted(scratch_dir.glob("critic_verdict_r*.json")):
        shutil.copy2(vp, quarantine_dir / vp.name)
    qa_dir = scratch_dir / "post_export_qa_verify"
    if qa_dir.is_dir():
        for jp in sorted(qa_dir.glob("*.jpg")) + sorted(qa_dir.glob("qa_report.json")):
            shutil.copy2(jp, quarantine_dir / jp.name)
    if rclone_dest:
        remote_q = f"{rclone_dest.rstrip('/')}/quarantine/{shot_id}"
        subprocess.run(
            ["rclone", "copy", str(quarantine_dir), remote_q, "--transfers", "4"],
            check=False,
            env=direct_network_env(),
        )
        return remote_q
    return str(quarantine_dir)


def stream_upload_trio(delivery_dir: Path, shot_id: str, rclone_dest: str, repair: bool = False) -> None:
    """Upload in strict V1.1 downstream trigger order: 1) ZIP -> 2) comparison.mp4 -> 3) .sha256."""
    suffix = "-repair" if repair else ""
    zip_name = f"{shot_id}{suffix}.zip"
    sha_name = f"{zip_name}.sha256"
    sub_path = f"repair/{shot_id}" if repair else f"data/{shot_id}/v1"
    remote_dir = f"{rclone_dest.rstrip('/')}/{sub_path}"

    ordered_files = [
        delivery_dir / zip_name,
        delivery_dir / "comparison.mp4",
        delivery_dir / sha_name,
    ]
    for fp in ordered_files:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing expected delivery file before upload: {fp}")
        subprocess.run(
            ["rclone", "copyto", str(fp), f"{remote_dir}/{fp.name}", "--transfers", "4"],
            check=True,
            env=direct_network_env(),
        )


def build_agent_prompt(
    shot_id: str,
    source_mp4: Path,
    staging_dir: Path,
    scratch_dir: Path,
    delivery_dir: Path,
    ctx: dict,
    repair: bool,
) -> str:
    repair_flag = " --repair" if repair else ""
    spec = ctx["video_spec"]
    cuts = ctx.get("detected_cut_start_frames", [1])
    cuts_csv = ",".join(str(c) for c in cuts if c > 1)
    tier_prof = ctx.get("tier_profile") or {}
    tier_code = tier_prof.get("tier_code", "G2")
    tier_name = tier_prof.get("tier", "G2_MEDIUM_NARRATIVE")
    tier_zh = tier_prof.get("tier_label_zh", "常规叙事/运镜组")
    strat = tier_prof.get("strategy") or {}
    prev_frames = int(strat.get("preview_frames", 16))
    prev_cu_flag = " --closeups" if strat.get("preview_closeups") else ""
    qa_sheets = int(strat.get("qa_max_sheets", 3))
    audit_tier = strat.get("audit_tier", tier_code)

    tier_playbook = {
        "G1": (
            "【G1 轻简慢动极速通道（目标 1–4 分钟 1 次成片！）】\n"
            "- 采用 **Pose-to-Pose 稀疏关键帧直出**（仅打每镜起止 + 关键节拍帧 + 轻呼吸微动，跳过逐帧烘焙！）；\n"
            "- 场景做完整干净的 360° 建筑框架（`env_polys >= 260` + `>=3` 色分层）；\n"
            "- 调用 `bk.finalize_and_solve_scene(..., tier='G1', simplify=False)`（无重型贴合时极速通过！）；\n"
            f"- 跑 1 次 `fast_preview.py --max-frames {prev_frames} --scale 35`（~2s）核准无误后，直接 1 次全帧 1080p 渲染 + `--verified-audit-json` 极速封包 + `qa_compare_motion.py --max-sheets {qa_sheets}`！"
        ),
        "G2": (
            "【G2 常规叙事/运镜标准通道（目标 3–8 分钟 1 次成片！）】\n"
            "- 按镜头拆分为独立模块函数 `shot_01()..shot_K()`，单镜局部调试使用 `audit_blend_redlines.py --frame-range F0:F1`（2s 快审）；\n"
            "- 若有搭肩/递物/端杯/拿手机等轻接触，写简洁 `contacts.json` 并一键调用 `bk.finalize_and_solve_scene(..., tier='G2')`；\n"
            f"- 跑 1 次 `fast_preview.py --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 35`（~3s）核准构图/朝向/手势，清零后再跑唯一 1 次 1080p 全渲染 + `--verified-audit-json` 封包！"
        ),
        "G3": (
            "【G3 高速奔跑/特技/暗景长廊通道（目标 4–12 分钟 1 次成片！）】\n"
            "- 必先核准 CLAHE 提亮高密条带中的**绝对前后景深度顺序**与 **2D 互不相交平面包络**（严禁把后墙书架摆到前景挡人！）；\n"
            "- 三层影视布景合批（`ArchBatchBuilder` 或 `previs_terrain.py`）+ `CinemaHeroController` 机位-角色解耦反跑步机；\n"
            "- 压低重心/钻洞/闪躲必须配真实深屈髋屈膝（防止 `clamp_character_above_ground` 抵消垂直位移！）；\n"
            f"- 先跑 `fast_preview.py --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 35 --closeups`（~3.5s）清零动作/深度偏差，再一键 `bk.finalize_and_solve_scene(..., tier='G3')` → 唯一 1 次 1080p 全渲染 + 封包！"
        ),
        "G4": (
            "【G4 极端近身格斗/高密多切镜两段式精密通道（省 70% 渲染时间，目标 6–18 分钟！）】\n"
            "- **严禁写单片脚本盲调！** 按每镜独立函数模块化构建 + 为全部有接触的镜头建立完整 `contacts.json`（含全帧抱/锁/抓与 `peak_impact` 击打帧）；\n"
            "- **严禁在 640p 构图未 100% 确认前跑 1080p 全渲染！** 先跑 `fast_preview.py --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 35 --closeups`（~4s），用 `read_file` 逐格核验全部 32 帧 + 3× 近身手部特写，局部热修只用 `audit_blend_redlines.py --frame-range F0:F1`（2s）+ `fast_preview.py --frames ...`（2s）；\n"
            "- 全片仅调用 1 次统一闭环引擎 `bk.finalize_and_solve_scene(..., contacts_spec=contacts_json, tier='G4')`（Pre-Solve 插值锁 → 0 穿模 → 0.35cm 安全垫表面贴合 → 联合窗口防抽搐 → `skip_ik_hands=True` RDP → 清空空集合）；\n"
            "- 全片 `AUDIT_REDLINES_OK` 后仅跑 **唯一 1 次** 1080p 全渲染 + `build_and_check_package.py --verified-audit-json`（免重跑 25s 审计！）+ `qa_compare_motion.py --max-sheets 4`！"
        ),
    }.get(tier_code, "")

    bright_line = ""
    if ctx.get("is_dark_scene") and ctx.get("ref_grid_12f_bright_png"):
        bright_line = (
            f"- 【暗景自动 CLAHE 提亮图 (mean_luma={ctx.get('mean_luma')})】: `{ctx['ref_grid_12f_bright_png']}`\n"
        )
    cv_line = ""
    if ctx.get("cv_pose_truth_jpg"):
        cv_line = (
            f"- 【V5.0 CV 姿态/光流量化真值】: `{ctx['cv_pose_truth_jpg']}`（含 17 关节骨骼与精确 `(u,v,h_frac)` 标注）及 `{ctx.get('cv_truth_json', '')}`\n"
        )
        if ctx.get("forensic_auto_sheets"):
            cv_line += f"- 【V5.0 自动长镜/暗景高密 CLAHE 条带】: `{ctx['forensic_auto_sheets']}`（动工前必逐张 `read_file` 核准前后景顺序与全部急停/拐弯/击打节拍！）\n"
    return (
        f"请立即读取并严格遵循以下 V11.0 生产与防降智 Skill 完成高速高质量三维白模构建、严苛审核与 V1.1 封包：\n"
        f"  - `$HOME/.gemini/config/skills/blender-white-model-delivery/SKILL.md`（V11.0 球手人偶 + 彩色精细3D场景 + 2D反投影硬对位 + 零抽搐零跳变 + 16大根因铁律）\n"
        f"  - `$HOME/.gemini/config/skills/blender-previs-craft/SKILL.md`（彩色三层建筑/有机地形/真弯曲 VFX/反跑步机运镜）\n"
        f"  - `$HOME/.gemini/config/skills/agy-anti-downgrade/SKILL.md` 与 `verification-before-completion/SKILL.md`（严禁未经实测与目视验片宣称完成，2次微调无效即根因重构！）\n"
        f"【0-Token 预处理 + V11.0 四组别自动分级已就绪！】\n"
        f"- 自动判定难度组别: **`{tier_name}` ({tier_zh})** | 依据: `{tier_prof.get('reasons', [])}`\n"
        f"- 永久基础包名 `{{id}}`: `{shot_id}`（严禁使用 `clip_` 占位，必须为英文片名-序号）\n"
        f"- 已就绪原视频: `{staging_dir / 'target' / 'original.mp4'}` (`{spec['width']}x{spec['height']}`, `{spec['frames']}` 帧, `{spec['fps']}/{spec['fps_base']}` fps)\n"
        f"- 渲染管线: `bk.setup_soft_ao_scene(..., samples=8)`（V11.1 EEVEE 8采样极速柔光 AO 色卡标定，比12采样快~30%且画质一致，宽银幕自动精准还原上下黑边，主工程与白模强制 `>=1080p`！）\n"
        f"- **彩色精细 3D 场景 1 行预设库（省 40% Token 与时间！）**：优先调用 `import previs_sets as ps; ps.build_preset_set('<预设名>', zone_tag='S1')` 一键建齐彩色多层次 3D 背景，再按原片微调前景道具！内置 8 套预设：`chinese_tea_bedroom`、`colonial_banquet_courtyard`、`colonial_hotel_corridor`、`retro_hk_office`、`modern_living_room`、`coastal_highway`、`night_city_road`、`shopping_mall_atrium`。\n"
        f"- 自动检测到的切镜起始帧(1-based): `{cuts}`\n"
        f"- 带 `(u,v)` 坐标辅助线的 12 帧参考拼图: `{scratch_dir / 'ref_grid_12f.png'}`\n"
        f"{bright_line}"
        f"{cv_line}"
        f"- 已初始化好的主工程路径: `{staging_dir / 'model_3d' / f'{shot_id}.blend'}`\n"
        f"- 独立暂存目录 `<staging_dir>`: `{staging_dir}`\n"
        f"- 最终三件套目录 `<delivery_dir>`: `{delivery_dir}`\n\n"
        f"{tier_playbook}\n\n"
        f"V11.0 硬性红线与交付命令（全组别统一底线）：\n"
        f"1. **默认平滑哑光球手人偶**：`create_blockman(..., silhouette='volumetric_v6', with_hands=True, hand_style='ball', use_arm_ik=True)`（26 骨骼胶囊人偶 + 衣服体块 + 头发胶囊头 + 球手），胸贴眼片纯白、身前道具明黄、全员五色、**彩色精细 3D 背景（严禁黑白灰盒！）**、0 空集合。\n"
        f"2. **真动捕零抽搐零跳变**：优先跑 `mocap_extract.py --device cuda` + `fit_shot_camera_and_heroes_v7()`；固定/缓推镜严禁注入原始光流抖动（`camera_sign_flips == 0`）；卧姿必须水平贴实床面+脊柱反弓严禁侧歪木板；手持道具用单条 C² 连续轨迹反推球手腕位（0 跳变，严禁对持物臂盲跑 `auto_resolve_arm_clips`）；双人挽臂用 V6 高位交叉臂钩。\n"
        f"3. 先 `fast_preview.py --source {staging_dir / 'target' / 'original.mp4'} --blend {staging_dir / 'model_3d' / f'{shot_id}.blend'} --out-dir {scratch_dir / 'fast_preview'} --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 40{prev_cu_flag}` 极速核验并清零问题。\n"
        f"4. 全帧硬门禁：`audit_alignment_2d.py --step 1 --strict` + `audit_blend_redlines.py --step 1 --strict --tier {audit_tier} [--contacts-json ...] --json-out {scratch_dir / 'audit_report.json'}` 输出 `AUDIT_REDLINES_OK`。\n"
        f"5. **仅执行 1 次** 1080p 全渲染 + 导出 + 封包 + 质检：`compose_videos.py --comparison-mode vstack_2h` → `export_scene_json.py --source-width {spec['width']} --source-height {spec['height']}` → `build_and_check_package.py --comparison-mode vstack_2h --verified-audit-json {scratch_dir / 'audit_report.json'}{repair_flag}` 输出 `PACK_AND_CHECK_OK` → `qa_compare_motion.py --comparison {delivery_dir / 'comparison.mp4'} --out-dir {scratch_dir / 'post_export_qa'} --cuts \"{cuts_csv}\" --max-sheets {qa_sheets} --skip-pose-align` 输出 `QA_COMPARE_OK`，并用 `read_file` 亲眼核验全部拼图！\n"
        f"6. **严禁死循环刷补丁（硬熔断纪律）**：同一穿模/对齐/动作问题最多局部微调 `2` 次；第 2 次仍未消除必须立刻停手微调，改用根因重构（如拉开站距 3–4cm、切换 `previs_sets` 场景或简化接触姿态），单轮内严禁反复全量 1080p 重渲超过 1 次！"
    )


def verify_delivery_trio(delivery_dir: Path, shot_id: str, skill_dir: Path, repair: bool, scratch_dir: Path | None = None, cuts: list[int] | None = None, max_sheets: int = 4) -> dict:
    suffix = "-repair" if repair else ""
    zip_path = delivery_dir / f"{shot_id}{suffix}.zip"
    comp_path = delivery_dir / "comparison.mp4"
    sha_path = delivery_dir / f"{shot_id}{suffix}.zip.sha256"

    for p in (zip_path, comp_path, sha_path):
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"Delivery file missing or empty: {p}")

    # Validate two-space .sha256 format
    sha_line = sha_path.read_text(encoding="utf-8")
    expected_hash = sha256_file(zip_path)
    expected_line = f"{expected_hash}  {zip_path.name}\n"
    if sha_line != expected_line:
        raise RuntimeError(f"SHA256 format mismatch in {sha_path}: got {sha_line!r}, expected {expected_line!r}")

    # If normal package, also run standalone check_package verification (explicitly vstack_2h!)
    if not repair:
        checker = skill_dir / "scripts" / "build_and_check_package.py"
        res = subprocess.run(
            [
                sys.executable, str(checker),
                "--check-only-zip", str(zip_path),
                "--check-only-comp", str(comp_path),
                "--comparison-mode", "vstack_2h",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Post-agent check_package failed:\n{res.stdout}\n{res.stderr}")

    # V2.7 Automated Post-Export Pixel QA (verifies per-shot min_std > 8 & zero flickers on final MP4!)
    qa_script = skill_dir / "scripts" / "qa_compare_motion.py"
    if qa_script.is_file():
        qa_out = (scratch_dir / "post_export_qa_verify") if scratch_dir else (delivery_dir.parent / "_qa_verify")
        cuts_csv = ",".join(str(c) for c in (cuts or []) if c > 1)
        qa_res = subprocess.run(
            [sys.executable, str(qa_script), "--comparison", str(comp_path), "--out-dir", str(qa_out), "--cuts", cuts_csv, "--max-sheets", str(max(1, int(max_sheets))), "--skip-pose-align"],
            capture_output=True,
            text=True,
        )
        if qa_res.returncode != 0 or "QA_COMPARE_OK" not in qa_res.stdout:
            raise RuntimeError(f"Post-export qa_compare_motion failed/warned:\n{qa_res.stdout[-800:]}\n{qa_res.stderr[-400:]}")

    return {
        "shot_id": shot_id,
        "zip_name": zip_path.name,
        "zip_path": str(zip_path),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": expected_hash,
        "comparison_path": str(comp_path),
        "comparison_bytes": comp_path.stat().st_size,
        "comparison_sha256": sha256_file(comp_path),
        "sha256_file": str(sha_path),
    }


def build_engine_cmd(
    engine: str,
    prompt: str,
    shot_ws: Path,
    model_override: str,
    agy_bin: str,
    claude_bin: str,
    codex_bin: str,
) -> list[str]:
    eng = engine.strip().lower()
    if eng == "claude":
        cmd = [
            claude_bin,
            "-p", prompt,
            "--dangerously-skip-permissions",
            "--output-format", "json",
        ]
        if model_override:
            cmd += ["--model", model_override]
        return cmd
    if eng == "codex":
        cmd = [
            codex_bin,
            "exec",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--json",
            "-C", str(shot_ws),
        ]
        if model_override:
            cmd += ["-m", model_override]
        cmd.append(prompt)
        return cmd
    # Default: Google Antigravity CLI (`agy`)
    cmd = [
        agy_bin,
        "-p", prompt,
        "--dangerously-skip-permissions",
        "--output-format", "json",
    ]
    if model_override:
        cmd += ["--model", model_override]
    return cmd


def process_one_shot(
    task: dict,
    workspace_root: Path,
    batch_out_root: Path,
    engine: str,
    agy_bin: str,
    claude_bin: str,
    codex_bin: str,
    skill_dir: Path,
    model_override: str,
    max_retries: int,
    rclone_dest: str,
    critic_rounds: int = 2,
    critic_engine: str = "",
    critic_model: str = "",
) -> dict:
    shot_id = task["shot_id"]
    repair = bool(task.get("repair", False))

    if not ID_REGEX.match(shot_id):
        return {"shot_id": shot_id, "status": "FAILED", "engine": engine, "error": f"Invalid shot_id regex: {shot_id}"}

    shot_ws = workspace_root / shot_id
    staging_dir = shot_ws / "staging"
    scratch_dir = shot_ws / "_scratch"
    sub_out = f"repair/{shot_id}" if repair else f"data/{shot_id}/v1"
    delivery_dir = batch_out_root / sub_out

    # Cloud-native R2/S3 direct input pull (0 proxy traffic, 0 local Windows PC bottleneck!)
    rclone_src = (task.get("rclone_source") or "").strip()
    source_video = Path(task["source_video"]).resolve() if task.get("source_video") else (scratch_dir / f"input{Path(rclone_src).suffix or '.mp4'}")
    if rclone_src and not source_video.is_file():
        source_video.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rclone", "copyto", rclone_src, str(source_video), "--transfers", "4"],
            check=True,
            env=direct_network_env(),
        )
    if not source_video.is_file():
        return {"shot_id": shot_id, "status": "FAILED", "engine": engine, "error": f"Source video not found: {source_video}"}

    t0 = time.time()
    last_err = ""
    repair_feedback = ""
    prev_critic_json_path = ""
    eff_critic_eng = (critic_engine or engine).strip().lower()
    # V11.3 HARD CIRCUIT BREAKER (Anti-70-Loop Guarantee!):
    #   - Every clip gets 1 initial build + AT MOST 2 post-render visual rework rounds (MAX 3 renders EVER!)
    #   - Separate crash budget (max 1 transient crash retry) so total attempts NEVER exceed 4!
    #   - Per-attempt hard timeout by tier (G1/G2: 12m, G3: 15m, G4: 20m) prevents inner agent thrashing!
    #   - If STILL rejected after 2 visual rework rounds -> immediately QUARANTINE (never block other clips or loop!)
    max_rework_rounds = 2 if critic_rounds < 0 else min(2, max(1, critic_rounds))
    max_crash_retries = min(1, max(0, max_retries))
    rework_used = 0
    crash_used = 0
    attempt = 0

    # Isolate per-shot TMPDIR so 4-6 concurrent clips on one GPU never collide on temp files!
    shot_tmp = shot_ws / "_tmp"
    shot_tmp.mkdir(parents=True, exist_ok=True)
    worker_env = os.environ.copy()
    worker_env["TMPDIR"] = str(shot_tmp)
    worker_env["TEMP"] = str(shot_tmp)
    worker_env["TMP"] = str(shot_tmp)

    while True:
        attempt += 1
        try:
            if not repair_feedback:
                shutil.rmtree(staging_dir, ignore_errors=True)
                for d in ("comparison", "target", "white_model", "model_3d", "meta"):
                    (staging_dir / d).mkdir(parents=True, exist_ok=True)
                scratch_dir.mkdir(parents=True, exist_ok=True)
                delivery_dir.mkdir(parents=True, exist_ok=True)

                local_src = scratch_dir / f"input{source_video.suffix.lower()}"
                if not local_src.is_file():
                    shutil.copy2(source_video, local_src)

                prep_script = skill_dir / "scripts" / "prep_shot.py"
                prep_cmd = [
                    sys.executable, str(prep_script),
                    "--source", str(local_src),
                    "--staging", str(staging_dir),
                    "--scratch", str(scratch_dir),
                    "--id", shot_id,
                ]
                if task.get("tier"):
                    prep_cmd += ["--tier", str(task["tier"])]
                subprocess.run(
                    prep_cmd,
                    check=True,
                    capture_output=True,
                    text=True,
                    env=worker_env,
                )
            else:
                local_src = scratch_dir / f"input{source_video.suffix.lower()}"
            ctx = json.loads((scratch_dir / "shot_context.json").read_text(encoding="utf-8"))
            tier_prof = ctx.get("tier_profile") or {}
            tier_code = tier_prof.get("tier_code", "G2")
            qa_sheets = int((tier_prof.get("strategy") or {}).get("qa_max_sheets", 3))
            tier_timeout_sec = {"G1": 720, "G2": 720, "G3": 900, "G4": 1200}.get(tier_code, 900)
            critic_min_score = 80 if tier_code in ("G1", "G2") else 85

            prompt = build_agent_prompt(shot_id, local_src, staging_dir, scratch_dir, delivery_dir, ctx, repair)
            if repair_feedback:
                prompt += (
                    f"\n\n【定向返工指令（第 {rework_used}/{max_rework_rounds} 轮，硬上限 {max_rework_rounds} 轮后熔断隔离！）】\n"
                    "请保留已有工程中正确的部分，**仅针对以下裁判列出的具体缺陷从根因修复**（禁止反复盲调微参数，先用 `audit_blend_redlines.py --frame-range` 与 `fast_preview.py` 验证通过后，再跑唯一 1 次 1080p 渲染与封包）：\n"
                    f"{repair_feedback}\n"
                )
            cmd = build_engine_cmd(engine, prompt, shot_ws, model_override, agy_bin, claude_bin, codex_bin)

            log_file = shot_ws / f"{engine}_attempt_{attempt}.json"
            print(f"[{shot_id}] Starting attempt #{attempt} (tier={tier_code}, rework={rework_used}/{max_rework_rounds}, timeout={tier_timeout_sec}s, engine={engine})...", flush=True)
            proc = subprocess.run(
                cmd,
                cwd=str(shot_ws),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=tier_timeout_sec,
                env=worker_env,
            )
            log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")

            if proc.returncode != 0:
                raise RuntimeError(f"{engine} exited with code {proc.returncode}: {proc.stderr[-600:]}")

            verified = verify_delivery_trio(
                delivery_dir, shot_id, skill_dir, repair,
                scratch_dir=scratch_dir,
                cuts=ctx.get("detected_cut_start_frames", []),
                max_sheets=qa_sheets,
            )
            verified["tier"] = tier_prof.get("tier", tier_code)

            # V11.3 MANDATORY POST-RENDER ZERO-CONTEXT VISUAL INSPECTION + HARD 2-ROUND CIRCUIT BREAKER
            # NEVER delivers or uploads to R2 unless visual_critic_judge.py inspects final comparison sheets + 3x closeups and returns PASS!
            critic_script = skill_dir / "scripts" / "visual_critic_judge.py"
            if not critic_script.is_file():
                raise RuntimeError(f"Mandatory post-render visual critic script missing: {critic_script}")
            qa_dir = scratch_dir / "post_export_qa_verify"
            audit_json = scratch_dir / "audit_report.json"
            verdict_out = scratch_dir / f"critic_verdict_r{attempt}.json"
            c_cmd = [
                sys.executable, str(critic_script),
                "--qa-dir", str(qa_dir),
                "--engine", eff_critic_eng,
                "--min-score", str(critic_min_score),
                "--out-json", str(verdict_out),
            ]
            if audit_json.is_file():
                c_cmd += ["--audit-json", str(audit_json)]
            if prev_critic_json_path and Path(prev_critic_json_path).is_file():
                c_cmd += ["--prev-verdict-json", prev_critic_json_path]
            if critic_model:
                c_cmd += ["--model", critic_model]
            print(f"[{shot_id}] Running MANDATORY Post-Render Visual Inspection (tier={tier_code}, min_score={critic_min_score}, rework={rework_used}/{max_rework_rounds})...", flush=True)
            c_res = subprocess.run(c_cmd, cwd=str(shot_ws), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=360, env=worker_env)
            if c_res.returncode != 0 or "VISUAL_CRITIC_PASS" not in c_res.stdout:
                v_txt = verdict_out.read_text(encoding="utf-8") if verdict_out.is_file() else c_res.stdout[-1200:]
                prev_critic_json_path = str(verdict_out) if verdict_out.is_file() else ""
                repair_feedback = v_txt
                last_err = f"Post-Render Visual Check REJECTED (rework {rework_used}/{max_rework_rounds}): {v_txt[:400]}"
                if rework_used < max_rework_rounds:
                    rework_used += 1
                    print(f"[{shot_id}] Post-Render Check FOUND ISSUES -> triggering targeted rework {rework_used}/{max_rework_rounds}!", flush=True)
                    continue
                # HARD CIRCUIT BREAKER HIT: Quarantine cleanly instead of looping forever!
                q_dest = stream_upload_quarantine(
                    delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
                )
                print(f"[{shot_id}] CIRCUIT BREAKER TRIPPED after {max_rework_rounds} rework rounds -> QUARANTINED to {q_dest} (batch continues uninterrupted!)", flush=True)
                return {
                    "shot_id": shot_id,
                    "status": "QUARANTINED_NEEDS_HUMAN",
                    "engine": engine,
                    "critic_engine": eff_critic_eng,
                    "attempts": attempt,
                    "rework_rounds_used": rework_used,
                    "quarantine_path": q_dest,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "error": last_err,
                }
            verified["critic_verdict"] = json.loads(verdict_out.read_text(encoding="utf-8")) if verdict_out.is_file() else {"verdict": "PASS"}

            if rclone_dest:
                stream_upload_trio(delivery_dir, shot_id, rclone_dest, repair=repair)
                verified["uploaded_to"] = rclone_dest

            verified["status"] = "SUCCESS"
            verified["engine"] = engine
            verified["critic_engine"] = eff_critic_eng
            verified["attempts"] = attempt
            verified["rework_rounds_used"] = rework_used
            verified["elapsed_sec"] = round(time.time() - t0, 2)
            print(f"[{shot_id}] PASS (Builder={engine}, Critic={eff_critic_eng}, reworks={rework_used}) in {verified['elapsed_sec']}s ({verified['zip_bytes']} bytes)", flush=True)
            return verified

        except Exception as exc:
            last_err = str(exc)
            print(f"[{shot_id}] Attempt #{attempt} ({engine}) crashed/timed out: {last_err}", file=sys.stderr, flush=True)
            if crash_used < max_crash_retries:
                crash_used += 1
                time.sleep(3)
                continue
            q_dest = stream_upload_quarantine(
                delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
            )
            return {
                "shot_id": shot_id,
                "status": "FAILED",
                "engine": engine,
                "attempts": attempt,
                "rework_rounds_used": rework_used,
                "quarantine_path": q_dest,
                "elapsed_sec": round(time.time() - t0, 2),
                "error": last_err,
            }


def main():
    ap = argparse.ArgumentParser(description="Run concurrent Tri-Engine (agy/claude/codex) white-model pool on cloud GPU")
    ap.add_argument("--manifest-json", required=True, help="JSON list of {shot_id, source_video, movie_title?, repair?}")
    ap.add_argument("--workspace-root", default="/data/workspaces", help="Per-shot isolated scratch root")
    ap.add_argument("--batch-out-root", default="/data/batch_output", help="Output batch root containing data/{id}/v1/")
    ap.add_argument("--concurrency", type=int, default=6, help="Max concurrent subagents on this machine (recommended: 6)")
    ap.add_argument("--max-retries", type=int, default=2, help="Per-shot automatic retries on failure")
    ap.add_argument("--engine", choices=["agy", "claude", "codex", "mixed"], default="agy", help="Primary CLI agent engine (or 'mixed' to round-robin --engines)")
    ap.add_argument("--engines", default="", help="Optional comma-separated engine pool, e.g. 'agy,claude,codex' or 'claude,codex'")
    ap.add_argument("--agy-bin", default="/usr/local/bin/agy-worker", help="Proxied agy wrapper binary")
    ap.add_argument("--claude-bin", default="/usr/local/bin/claude-worker", help="Proxied Claude Code wrapper binary")
    ap.add_argument("--codex-bin", default="/usr/local/bin/codex-worker", help="Proxied OpenAI Codex wrapper binary")
    ap.add_argument("--model", default="", help="Optional explicit model override for single-engine runs")
    ap.add_argument("--dual-model-pool", action="store_true", help="(agy mode) Split 50/50 between Gemini and Claude Ultra quota pools")
    ap.add_argument("--gemini-model", default="", help="Model label for agy Gemini pool")
    ap.add_argument("--claude-model", default="", help="Model label for Claude Code CLI (or agy Claude pool when --dual-model-pool)")
    ap.add_argument("--codex-model", default="", help="Model label for OpenAI Codex CLI (e.g. gpt-5.3-codex / o3)")
    ap.add_argument("--rclone-dest", default="", help="Optional rclone remote path for instant 0-proxy upload")
    ap.add_argument("--critic-rounds", type=int, default=-1, help="V11.4 MANDATORY Post-Render Visual Inspection + hard-capped rework rounds (-1 = 2 rework rounds / max 3 renders total, then auto-quarantine; NEVER skipped!)")
    ap.add_argument("--critic-engine", default="", choices=["", "agy", "claude", "codex"], help="Optional cross-engine visual critic (e.g. Builder=agy, Critic=claude!)")
    ap.add_argument("--critic-model", default="", help="Optional critic model override")
    ap.add_argument("--report-out", default="/data/batch_output/worker_report.json", help="Summary report JSON path")
    args = ap.parse_args()

    tasks = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
    ws_root = Path(args.workspace_root).resolve()
    out_root = Path(args.batch_out_root).resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    skill_dir = Path.home() / ".gemini" / "config" / "skills" / "blender-white-model-delivery"

    if args.engines.strip():
        engine_pool = [e.strip().lower() for e in args.engines.split(",") if e.strip().lower() in ("agy", "claude", "codex")]
    elif args.engine == "mixed":
        engine_pool = ["agy", "claude", "codex"]
    else:
        engine_pool = [args.engine]
    if not engine_pool:
        engine_pool = ["agy"]

    print(f"=== Starting Tri-Engine Machine Pool: {len(tasks)} shots | engines={engine_pool} | concurrency={args.concurrency} ===")
    t_start = time.time()
    results = []

    with ThreadPoolExecutor(max_workers=max(1, min(args.concurrency, 10))) as pool:
        fut_map = {}
        mid = len(tasks) // 2
        for idx, task in enumerate(tasks):
            eng = task.get("engine") or engine_pool[idx % len(engine_pool)]
            if eng == "agy":
                if args.dual_model_pool:
                    chosen_model = args.gemini_model if idx < mid else (args.claude_model or "claude-sonnet-4-5")
                else:
                    chosen_model = args.gemini_model or args.model
            elif eng == "claude":
                chosen_model = args.claude_model or args.model
            else:
                chosen_model = args.codex_model or args.model

            fut = pool.submit(
                process_one_shot,
                task,
                ws_root,
                out_root,
                eng,
                args.agy_bin,
                args.claude_bin,
                args.codex_bin,
                skill_dir,
                chosen_model,
                args.max_retries,
                args.rclone_dest,
                args.critic_rounds,
                args.critic_engine,
                args.critic_model,
            )
            fut_map[fut] = task["shot_id"]

        for fut in as_completed(fut_map):
            res = fut.result()
            results.append(res)

    results.sort(key=lambda r: r["shot_id"])
    ok_cnt = sum(1 for r in results if r["status"] == "SUCCESS")
    q_cnt = sum(1 for r in results if r["status"] == "QUARANTINED_NEEDS_HUMAN")
    fail_cnt = len(results) - ok_cnt - q_cnt
    summary = {
        "total_shots": len(results),
        "engines_used": sorted({r.get("engine", "agy") for r in results}),
        "succeeded": ok_cnt,
        "quarantined_needs_human": q_cnt,
        "failed": fail_cnt,
        "wall_clock_sec": round(time.time() - t_start, 2),
        "results": results,
    }

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"=== Machine Pool Finished: {ok_cnt} PASS | {q_cnt} QUARANTINED | {fail_cnt} FAILED / {len(results)} total in {summary['wall_clock_sec']}s ===")
    if fail_cnt > 0 or q_cnt > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
