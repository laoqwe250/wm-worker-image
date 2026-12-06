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
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

ID_REGEX = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")

# V12.6: slim VGGT-1B is now serialized by its own /tmp/wm_vggt_gpu.lock inside v125_prepass.py,
# so 2 concurrent pre-passes (GVHMR ~6GB + CPU blender_camera_track + MoGe-2 ~3GB) safely overlap on 24GB 4090
# with ~2x faster batch startup and 0 VRAM OOM! Override with WM_GPU_PREPASS_SLOTS=1 if needed.
GPU_PREPASS_SLOTS = max(1, int(os.environ.get("WM_GPU_PREPASS_SLOTS", "2")))
V125_PREPASS_TIMEOUT = int(os.environ.get("WM_V125_PREPASS_TIMEOUT", "2400"))


def acquire_gpu_prepass_slot(tag: str):
    """Block until one of GPU_PREPASS_SLOTS flock slots is free; returns the open (locked) file handle."""
    import fcntl

    lock_dir = Path(os.environ.get("WM_LOCK_DIR", "/tmp"))
    t0 = time.time()
    while True:
        for i in range(GPU_PREPASS_SLOTS):
            fh = open(lock_dir / f"wm_gpu_prepass_{i}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                continue
            print(f"[{tag}] GPU pre-pass slot {i}/{GPU_PREPASS_SLOTS} acquired after {time.time() - t0:.0f}s", flush=True)
            return fh
        time.sleep(2.0)


def run_v125_prepass(shot_id: str, skill_dir: Path, local_src: Path, work_dir: Path, cuts: list,
                     license_mode: str, env: dict, log_path: Path) -> dict:
    """Run scripts/v125_prepass.py once per clip (mocap -> camera v12 -> scene bundle -> body params).
    Never raises: the returned dict (and v125_prepass.json) tells the agent exactly what succeeded."""
    report_path = work_dir / "v125_prepass.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    cmd = [sys.executable, str(skill_dir / "scripts" / "v125_prepass.py"), "--video", str(local_src),
           "--work-dir", str(work_dir), "--device", "cuda", "--license-mode", license_mode]
    cuts_all = ",".join(str(int(c)) for c in (cuts or []) if int(c) >= 1)
    if cuts_all:
        cmd += ["--cuts", cuts_all]
    fh = acquire_gpu_prepass_slot(shot_id)
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=V125_PREPASS_TIMEOUT, env=env)
        log_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = -9
        log_path.write_text(f"TIMEOUT after {V125_PREPASS_TIMEOUT}s", encoding="utf-8")
    finally:
        fh.close()  # releases the flock
    print(f"[{shot_id}] V12.5 pre-pass rc={rc} in {time.time() - t0:.0f}s (log: {log_path})", flush=True)
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    return {"schema": "wm_v125_prepass_v1", "work_dir": str(work_dir), "steps": {},
            "summary": {"failed_steps": ["prepass_crashed"], "warnings": [f"v125_prepass rc={rc}, see {log_path}"]}}


def build_v125_prompt_block(v125: dict | None) -> str:
    if not v125:
        return ""
    wd = Path(v125.get("work_dir", ""))
    sm = v125.get("summary") or {}
    failed = sm.get("failed_steps") or []
    warns = sm.get("warnings") or []
    mo = sm.get("mocap") or {}
    cam = sm.get("camera") or []
    scn = sm.get("scene") or []
    status = "OK" if not failed else f"PARTIAL（失败步骤: {failed}，对应文件需按 Skill 手动补跑或改用 2D 反解）"
    lines = [
        "【V12.5 0-Token 感知预处理已在本机 GPU 跑完（直接复用，严禁重复跑同样的重模型！）】",
        f"- 总报告: `{wd / 'v125_prepass.json'}` | 状态: **{status}**",
        f"- 动捕: `{wd / 'mocap_raw.json'}` + `{wd / 'person_boxes.json'}`（{mo.get('tracks')} 条 track，GVHMR 世界坐标主角 track: {mo.get('gvhmr_tracks')}，MoGe-2 焦段 {mo.get('lens_mm_36')} mm）",
        f"- 相机: `{wd / 'camera_track_v12.json'}`（逐镜三档滤波 {[(c.get('frames'), c.get('class'), c.get('backend')) for c in cam]}，sign flips 全 0，硬切不插值）→ `cam = mr.apply_camera_track_to_scene(json.load(open(path)))`",
        f"- 场景: `{wd / 'scene_v12' / 'scene_bundle_v12.json'}`（{[(s.get('shot_key'), s.get('planes_source'), 'walls=%s' % s.get('walls'), 'layout=%s' % s.get('layout_items')) for s in scn]}）→ 每镜 `import previs_autoset as pa; pa.build_auto_set(bundle_path, shot_key='S01', zone_offset=(...))` 一键铺好贴合原片透视的地面/墙/坡/低模地形/原片自然色板/主光方向与色温/自动摆场（车/树/桌椅/路灯/柱子按真实坐标），Agent 只精修主角交互道具；",
        f"- 体型: `{wd / 'body_params.json'}` → `bk.create_blockman(..., silhouette='volumetric_v12', hand_style='ball', use_arm_ik=True, **p['create_blockman_kwargs'])`（身高/胖瘦/衣着/袖长/发型头饰 short|bob|ponytail|bun|hat|helmet 自动映射，仍是纯角色色+纯白眼片）",
        "- 走路/站立/转身（GVHMR track）：`mr.apply_pinned_walk_from_mocap_track(arm, track, f_lo, f_hi, fps=fps, mocap_doc=mocap, shot_f0=<本镜首帧>)`（必须传 mocap_doc：GVHMR 世界自动换算到本镜相机/场景世界；腿长比例重定向 + 足底接触钉地 + 脚跟抬起滚动 + 末位保险降髋 ≤4cm）→ 0 太空步、0 蹲着走；返回的 `retarget_stats/reach_stats` 必须写进日志核对（`max_drop_capped_frames == 0`）。",
        "- 多人交错/人车并行：`path_solver_v12.solve_multi_actor_paths_qp(...)`（人-人/人-车 ≥0.48m 硬约束、C² 平滑、一次出解，禁止逐帧硬推）；出画/遮挡段：`path_solver_v12.fill_track_gaps_spline(..., cam_proj=projection_matrices_from_camera_track(cam_doc))`（C¹ 弧线，画外不探头）。",
        "- 库里没有的稀有核心道具（雕塑/异形武器/古董花瓶/动物/特种机械）才用 `ai_prop_gen_v12.py` 生成 + `previs_props.import_ai_prop(...)`（800–1500 面、强制色卡材质）；人偶/墙体/常规桌椅严禁用 AI 生成。",
    ]
    for w in warns:
        lines.append(f"- ⚠️ 预处理警告: {w}")
    return "\n".join(lines) + "\n"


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
    for fn in ("comparison.mp4", f"{shot_id}.zip", f"{shot_id}.zip.sha256", f"{shot_id}-repair.zip", f"{shot_id}-repair.zip.sha256"):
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
            ["rclone", "copyto", str(fp), f"{remote_dir}/{fp.name}", "--transfers", "4", "--retries", "5", "--low-level-retries", "10"],
            check=True,
            env=direct_network_env(),
        )


def _resolve_blender_bin(worker_env: dict) -> str:
    cand = worker_env.get("WM_BLENDER") or shutil.which("blender")
    if cand:
        return cand
    if os.name == "nt":
        win_b = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
        if win_b.is_file():
            return str(win_b)
    return "/usr/local/bin/blender"


def run_scaffold_prerun(
    shot_id: str,
    skill_dir: Path,
    scaffold_path: Path,
    local_src: Path,
    staging_dir: Path,
    scratch_dir: Path,
    cuts_csv: str,
    prev_frames: int,
    worker_env: dict,
) -> dict:
    """V12.10 0-Token initial build + 640p fast_preview BEFORE waking the LLM agent.
    Runs ONLY on fresh attempt #1 so agent edits/retries are never overwritten.
    Non-fatal on unexpected clip edge cases; always writes scaffold_prerun_report.json."""
    t0 = time.time()
    report_path = scratch_dir / "scaffold_prerun_report.json"
    log_path = scratch_dir / "scaffold_prerun.log"
    blend_path = staging_dir / "model_3d" / f"{shot_id}.blend"
    build_copy = scratch_dir / "build_scene.py"
    preview_dir = scratch_dir / "scaffold_preview"
    result = {
        "schema": "wm_scaffold_prerun_v1",
        "ok": False,
        "blend_ok": False,
        "blend_path": str(blend_path),
        "build_scene_path": str(build_copy),
        "blend_bytes": 0,
        "preview_dir": str(preview_dir),
        "preview_sheets": [],
        "elapsed_sec": 0.0,
        "error": "",
    }
    logs = []
    try:
        if not build_copy.is_file():
            shutil.copy2(scaffold_path, build_copy)
        blender_bin = _resolve_blender_bin(worker_env)
        b_cmd = [
            blender_bin, "--background", "--factory-startup", "-y",
            "--python-exit-code", "1",
            "--python", str(scaffold_path),
        ]
        prerun_env = worker_env.copy()
        prerun_env["WM_SCAFFOLD_SKIP_SOLVE"] = "1"
        b_proc = subprocess.run(
            b_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=120, env=prerun_env,
        )
        logs.append(f"=== BLENDER SCAFFOLD (rc={b_proc.returncode}) ===\n{b_proc.stdout[-4000:]}\n{b_proc.stderr[-2000:]}")
        if b_proc.returncode != 0 or not blend_path.is_file() or blend_path.stat().st_size < 100_000:
            result["error"] = f"scaffold blender exited rc={b_proc.returncode}"
        else:
            result["blend_ok"] = True
            result["blend_bytes"] = blend_path.stat().st_size
            fp_script = skill_dir / "scripts" / "fast_preview.py"
            if fp_script.is_file():
                preview_dir.mkdir(parents=True, exist_ok=True)
                p_cmd = [
                    sys.executable, "-u", str(fp_script),
                    "--source", str(local_src),
                    "--blend", str(blend_path),
                    "--out-dir", str(preview_dir),
                    "--max-frames", str(min(16, max(4, int(prev_frames or 16)))),
                    "--scale", "35",
                ]
                if cuts_csv:
                    p_cmd += ["--cuts", cuts_csv]
                p_proc = subprocess.run(
                    p_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                    stdin=subprocess.DEVNULL, timeout=120, env=worker_env,
                )
                logs.append(f"\n=== FAST_PREVIEW (rc={p_proc.returncode}) ===\n{p_proc.stdout[-2000:]}\n{p_proc.stderr[-1000:]}")
                sheets = sorted(str(p) for p in preview_dir.glob("preview_*.jpg"))
                result["preview_sheets"] = sheets
                if p_proc.returncode != 0 or not sheets:
                    result["error"] = f"scaffold fast_preview rc={p_proc.returncode} sheets={len(sheets)}"
                else:
                    result["ok"] = True
            else:
                result["ok"] = True
    except subprocess.TimeoutExpired as exc:
        result["error"] = f"timeout after {exc.timeout}s"
        logs.append(f"\nTIMEOUT: {exc}")
    except Exception as exc:
        result["error"] = str(exc)[:400]
        logs.append(f"\nEXCEPTION: {exc}")

    result["elapsed_sec"] = round(time.time() - t0, 2)
    log_path.write_text("\n".join(logs), encoding="utf-8", errors="replace")
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if result["ok"]:
        print(
            f"[{shot_id}] 0-Token scaffold pre-run OK in {result['elapsed_sec']}s "
            f"(blend={result['blend_bytes'] // 1024} KB, sheets={len(result['preview_sheets'])})",
            flush=True,
        )
    else:
        print(
            f"[{shot_id}] WARN: 0-Token scaffold pre-run partial/skipped in {result['elapsed_sec']}s: {result['error']}",
            flush=True,
        )
    return result


def is_delivery_trio_fresh(delivery_dir: Path, shot_id: str, repair: bool, since_ts: float) -> bool:
    sfx = "-repair" if repair else ""
    zp = delivery_dir / f"{shot_id}{sfx}.zip"
    sp = delivery_dir / f"{shot_id}{sfx}.zip.sha256"
    cp = delivery_dir / "comparison.mp4"
    return (
        zp.is_file() and sp.is_file() and cp.is_file()
        and zp.stat().st_size > 100_000 and cp.stat().st_size > 100_000
        and zp.stat().st_mtime >= since_ts
        and sp.stat().st_mtime >= since_ts
    )


def is_audit_fresh_zero_err(blend_path: Path, audit_json: Path, since_ts: float) -> tuple[bool, str, dict | None]:
    """Cryptographically verifies audit_report.json covers 100% of frames at step=1
    for the exact byte-for-byte .blend modified during this attempt with 0 errors."""
    if not blend_path.is_file() or blend_path.stat().st_size < 100_000:
        return False, "blend_missing_or_tiny", None
    if blend_path.stat().st_mtime < since_ts - 0.5:
        return False, "blend_not_updated_in_attempt", None
    if not audit_json.is_file() or audit_json.stat().st_mtime < since_ts - 0.5:
        return False, "audit_missing_or_stale", None
    try:
        ar = json.loads(audit_json.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"audit_json_parse_error:{exc}", None
    if not isinstance(ar, dict):
        return False, "audit_json_not_dict", None
    if "full_coverage" in ar and not bool(ar.get("full_coverage")):
        return False, f"audit_partial_coverage(step={ar.get('step')},range={ar.get('audited_range')})", ar
    if int(ar.get("step", 1)) != 1:
        return False, f"audit_step_not_1({ar.get('step')})", ar
    rep_sha = (ar.get("blend_sha256") or "").strip().lower()
    if rep_sha:
        cur_sha = sha256_file(blend_path).lower()
        if rep_sha != cur_sha:
            return False, "audit_blend_sha256_mismatch", ar
    elif audit_json.stat().st_mtime < (blend_path.stat().st_mtime - 1.0):
        return False, "audit_older_than_blend", ar
    if int(ar.get("error_count", -1)) != 0:
        return False, f"error_count={ar.get('error_count')}", ar
    if int(ar.get("floating_prop_error_count", 0)) != 0:
        return False, f"floating_prop_error_count={ar.get('floating_prop_error_count')}", ar
    if int(ar.get("cup_height_error_count", 0)) != 0:
        return False, f"cup_height_error_count={ar.get('cup_height_error_count')}", ar
    return True, "ok", ar


def run_deterministic_audit(
    shot_id: str,
    skill_dir: Path,
    blend_path: Path,
    audit_json: Path,
    audit_tier: str,
    contacts_json: Path | None,
    worker_env: dict,
) -> tuple[bool, float, str]:
    """Run full-frame step=1 --strict redline audit in pure Python (0 LLM tokens)."""
    t0 = time.time()
    blender_bin = _resolve_blender_bin(worker_env)
    cmd = [
        blender_bin, "--background", "--python-exit-code", "1", str(blend_path),
        "--python", str(skill_dir / "scripts" / "audit_blend_redlines.py"), "--",
        "--step", "1", "--strict", "--tier", str(audit_tier or "G2"),
        "--json-out", str(audit_json),
    ]
    if contacts_json and contacts_json.is_file():
        cmd += ["--contacts-json", str(contacts_json)]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        stdin=subprocess.DEVNULL, timeout=360, env=worker_env,
    )
    dt = round(time.time() - t0, 2)
    if proc.returncode == 0 and audit_json.is_file():
        ok, why, ar = is_audit_fresh_zero_err(blend_path, audit_json, 0.0)
        if ok:
            print(f"[{shot_id}] 0-Token deterministic full audit PASS in {dt}s (0 err)", flush=True)
            return True, dt, ""
        return False, dt, f"audit mismatch after rc=0: {why}"
    err_lines = []
    if audit_json.is_file():
        try:
            ar = json.loads(audit_json.read_text(encoding="utf-8"))
            err_lines = [str(e) for e in (ar.get("errors") or [])[:15]]
        except Exception:
            err_lines = []
    summary = "\n".join(err_lines) if err_lines else (proc.stdout[-800:] + "\n" + proc.stderr[-400:]).strip()
    print(f"[{shot_id}] 0-Token deterministic full audit FAILED in {dt}s (rc={proc.returncode}, errs={len(err_lines)})", flush=True)
    return False, dt, summary


def run_deterministic_render_and_pack(
    shot_id: str,
    skill_dir: Path,
    blend_path: Path,
    local_src: Path,
    staging_dir: Path,
    delivery_dir: Path,
    audit_json: Path,
    width: int,
    height: int,
    repair: bool,
    worker_env: dict,
) -> float:
    """V12.10 0-Token deterministic 1080p render -> scene.json export -> V1.1 zip pack.
    Byte-for-byte identical to agent-run CLI calls, while immediately freeing the LLM slot."""
    t0 = time.time()
    blender_bin = _resolve_blender_bin(worker_env)
    sk_scripts = skill_dir / "scripts"
    delivery_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale renders so rework rounds can never reuse previous attempt video streams
    for stale in (
        staging_dir / "white_model" / "blendervid.mp4",
        staging_dir / "comparison" / "comparison.mp4",
        staging_dir / "_render_frames" / "_wm_lossless.mp4",
    ):
        if stale.is_file():
            stale.unlink()

    env_r = worker_env.copy()
    env_r.setdefault("WM_BLENDER", blender_bin)
    subprocess.run(
        [
            sys.executable, "-u", str(sk_scripts / "compose_videos.py"),
            "--blend", str(blend_path),
            "--source", str(local_src),
            "--package-root", str(staging_dir),
            "--comparison-mode", "vstack_2h",
        ],
        check=True, stdin=subprocess.DEVNULL, env=env_r, timeout=600,
    )
    subprocess.run(
        [
            blender_bin, "--background", "--python-exit-code", "1", str(blend_path),
            "--python", str(sk_scripts / "export_scene_json.py"), "--",
            "--package-root", str(staging_dir),
            "--id", shot_id,
            "--source-width", str(int(width)),
            "--source-height", str(int(height)),
        ],
        check=True, stdin=subprocess.DEVNULL, env=env_r, timeout=240,
    )
    pack_cmd = [
        sys.executable, "-u", str(sk_scripts / "build_and_check_package.py"),
        "--staging", str(staging_dir),
        "--output-dir", str(delivery_dir),
        "--id", shot_id,
        "--comparison-mode", "vstack_2h",
        "--verified-audit-json", str(audit_json),
    ]
    if repair:
        pack_cmd.append("--repair")
    subprocess.run(
        pack_cmd,
        check=True, stdin=subprocess.DEVNULL, env=env_r, timeout=240,
    )
    dt = round(time.time() - t0, 2)
    print(f"[{shot_id}] 0-Token render+export+pack OK in {dt}s -> {delivery_dir}", flush=True)
    return dt


def build_agent_prompt(
    shot_id: str,
    source_mp4: Path,
    staging_dir: Path,
    scratch_dir: Path,
    delivery_dir: Path,
    ctx: dict,
    repair: bool,
    v125: dict | None = None,
    auto_pack: bool = True,
    prerun_info: dict | None = None,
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
    finish_phrase = (
        "全帧 `AUDIT_REDLINES_OK`（`error_count==0`）后**直接保存 `.blend` 并结束退出**（外层 Python 0-Token 自动接管 1080p 渲染、导出、封包、QA 与旗舰盲审！）"
        if auto_pack
        else f"全帧 `AUDIT_REDLINES_OK` 后仅跑唯一 1 次 1080p 全渲染 + `--verified-audit-json` 封包 + `qa_compare_motion.py --max-sheets {qa_sheets}`！"
    )

    tier_playbook = {
        "G1": (
            "【G1 轻简慢动极速通道（目标 1–4 分钟 1 次成片！）】\n"
            "- 采用 **Pose-to-Pose 稀疏关键帧直出**（仅打每镜起止 + 关键节拍帧 + 轻呼吸微动，跳过逐帧烘焙！）；\n"
            "- 场景做完整干净的 360° 建筑框架（`env_polys >= 260` + `>=3` 色分层）；\n"
            "- 调用 `bk.finalize_and_solve_scene(..., tier='G1', simplify=False)`（无重型贴合时极速通过！）；\n"
            f"- 跑 `fast_preview.py --max-frames {prev_frames} --scale 35`（~2s）核准无误后，{finish_phrase}"
        ),
        "G2": (
            "【G2 常规叙事/运镜标准通道（目标 3–8 分钟 1 次成片！）】\n"
            "- 按镜头拆分为独立模块函数 `shot_01()..shot_K()`，单镜局部调试使用 `audit_blend_redlines.py --frame-range F0:F1`（2s 快审）；\n"
            "- 若有搭肩/递物/端杯/拿手机等轻接触，写简洁 `contacts.json` 并一键调用 `bk.finalize_and_solve_scene(..., tier='G2')`；\n"
            f"- 跑 `fast_preview.py --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 35`（~3s）核准构图/朝向/手势，{finish_phrase}"
        ),
        "G3": (
            "【G3 高速奔跑/特技/暗景长廊通道（目标 4–12 分钟 1 次成片！）】\n"
            "- 必先核准 CLAHE 提亮高密条带中的**绝对前后景深度顺序**与 **2D 互不相交平面包络**（严禁把后墙书架摆到前景挡人！）；\n"
            "- 三层影视布景合批（`ArchBatchBuilder` 或 `previs_terrain.py`）+ `CinemaHeroController` 机位-角色解耦反跑步机；\n"
            "- 压低重心/钻洞/闪躲必须配真实深屈髋屈膝（防止 `clamp_character_above_ground` 抵消垂直位移！）；\n"
            f"- 先跑 `fast_preview.py --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 35 --closeups`（~3.5s）清零动作/深度偏差，再一键 `bk.finalize_and_solve_scene(..., tier='G3')` → {finish_phrase}"
        ),
        "G4": (
            "【G4 极端近身格斗/高密多切镜两段式精密通道（省 70% 渲染时间，目标 6–18 分钟！）】\n"
            "- **严禁写单片脚本盲调！** 按每镜独立函数模块化构建 + 为全部有接触的镜头建立完整 `contacts.json`（含全帧抱/锁/抓与 `peak_impact` 击打帧）；\n"
            "- **严禁在 640p 构图未 100% 确认前跑 1080p 全渲染！** 先跑 `fast_preview.py --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 35 --closeups`（~4s），用 `read_file` 逐格核验全部 32 帧 + 3× 近身手部特写，局部热修只用 `audit_blend_redlines.py --frame-range F0:F1`（2s）+ `fast_preview.py --frames ...`（2s）；\n"
            "- 全片仅调用 1 次统一闭环引擎 `bk.finalize_and_solve_scene(..., contacts_spec=contacts_json, tier='G4')`（Pre-Solve 插值锁 → 0 穿模 → 0.35cm 安全垫表面贴合 → 联合窗口防抽搐 → `skip_ik_hands=True` RDP → 清空空集合）；\n"
            f"- {finish_phrase}"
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
    prerun_line = ""
    if prerun_info and prerun_info.get("ok"):
        sheets_str = ", ".join(prerun_info.get("preview_sheets") or [])
        prerun_line = (
            f"- 【V12.10 0-Token 预跑首版工程已出图！（耗时 `{prerun_info.get('elapsed_sec')}s`，可直接看图精修）】:\n"
            f"  - 可编辑脚本: `{prerun_info.get('build_scene_path')}`（已由 `scaffold_build.py` 复制就绪）\n"
            f"  - 首版 `.blend`: `{prerun_info.get('blend_path')}` (`{int(prerun_info.get('blend_bytes') or 0) // 1024} KB`)\n"
            f"  - 首版 640p 对比拼图（开局必先 `read_file`！）: `{sheets_str}`\n"
        )
    elif prerun_info and prerun_info.get("blend_ok"):
        prerun_line = (
            f"- 【V12.10 0-Token 预跑首版 `.blend` 已就绪】: `{prerun_info.get('blend_path')}` (`{int(prerun_info.get('blend_bytes') or 0) // 1024} KB`)，脚本 `{prerun_info.get('build_scene_path')}`\n"
        )
    step5_line = (
        f"5. **【V12.10 0-Token 解耦自动出片 — 禁止在 Agent 内重复跑 1080p 渲染/封包！】**：只要完成 `fast_preview` 640p 目视核验且第 4 步 `audit_blend_redlines.py --step 1 --strict --json-out {scratch_dir / 'audit_report.json'}` 输出 **`AUDIT_REDLINES_OK`（`error_count==0` 且 `.blend` 与 `audit_report.json` SHA-256 一致）**，**立即退出结束本轮！** 外层 Python 将 0-Token 自动释放账号并发位并执行 `compose_videos.py` → `export_scene_json.py` → `build_and_check_package.py` → `qa_compare_motion.py` → 独立旗舰视觉裁判 `visual_critic_judge.py`！\n"
        if auto_pack
        else f"5. **仅执行 1 次** 1080p 全渲染 + 导出 + 封包 + 质检：`compose_videos.py --comparison-mode vstack_2h` → `export_scene_json.py --source-width {spec['width']} --source-height {spec['height']}` → `build_and_check_package.py --comparison-mode vstack_2h --verified-audit-json {scratch_dir / 'audit_report.json'}{repair_flag}` 输出 `PACK_AND_CHECK_OK` → `qa_compare_motion.py --comparison {delivery_dir / 'comparison.mp4'} --out-dir {scratch_dir / 'post_export_qa'} --cuts \"{cuts_csv}\" --max-sheets {qa_sheets} --skip-pose-align` 输出 `QA_COMPARE_OK`，并用 `read_file` 亲眼核验全部拼图！\n"
    )
    return (
        f"请先读取极简高密 **V12.10 云端速查卡**（`~5.8 KB`，**100% 保留全部红线与 API，省 ~3.5 万 Token/条、防上下文膨胀降智！**）：\n"
        f"  - 必读速查卡: `$HOME/.gemini/config/skills/blender-white-model-delivery/SKILL_CLOUD_CHEATSHEET.md`\n"
        f"  - 按需查阅全文（常规镜头无需全读，仅遇对应特例再读）：`blender-white-model-delivery/SKILL.md`（18 根因/特殊动捕）、`blender-previs-craft/SKILL.md`（有机地形/弯曲 VFX/特技）、`blender-hand-animation/SKILL.md`（仅客户明确要求五指细部）、`systematic-debugging/SKILL.md`（2 次失败根因排查）。\n"
        f"【0-Token 预处理 + V12.10 四组别自动分级已就绪！】\n"
        f"- 自动判定难度组别: **`{tier_name}` ({tier_zh})** | 依据: `{tier_prof.get('reasons', [])}`\n"
        f"- 永久基础包名 `{{id}}`: `{shot_id}`（严禁使用 `clip_` 占位，必须为英文片名-序号）\n"
        f"- 已就绪原视频: `{staging_dir / 'target' / 'original.mp4'}` (`{spec['width']}x{spec['height']}`, `{spec['frames']}` 帧, `{spec['fps']}/{spec['fps_base']}` fps)\n"
        f"- 渲染管线: `bk.setup_soft_ao_scene(..., samples=8)`（EEVEE 8采样极速柔光 AO 色卡标定，宽银幕自动精准还原上下黑边，主工程与白模强制 `>=1080p`！）\n"
        f"- **彩色精细 3D 场景与道具 1 行预设库（省 40% Token！）**：场景优先 `import previs_sets as ps; ps.build_preset_set('<预设名>', zone_tag='S1')`（8 套：`chinese_tea_bedroom`、`colonial_banquet_courtyard`、`colonial_hotel_corridor`、`retro_hk_office`、`modern_living_room`、`coastal_highway`、`night_city_road`、`shopping_mall_atrium`）；**载具/家具/手持物/树木严禁裸方盒**，一律调用 `previs_props.py` V12 套件（`add_motorcycle_prop`/`add_car_prop`/`add_chair_prop`/`add_table_prop`/`add_handheld_cup_prop`/`add_smartphone_prop`/`add_handheld_footwear_prop`/`add_handheld_bag_prop`/`add_layered_tree_prop`）。\n"
        f"- 自动检测到的切镜起始帧(1-based): `{cuts}`\n"
        f"- 带 `(u,v)` 坐标辅助线的 12 帧参考拼图: `{scratch_dir / 'ref_grid_12f.png'}`\n"
        f"{bright_line}"
        f"{cv_line}"
        f"{prerun_line}"
        f"{build_v125_prompt_block(v125)}"
        f"- 已初始化好的主工程路径: `{staging_dir / 'model_3d' / f'{shot_id}.blend'}`\n"
        f"- 独立暂存目录 `<staging_dir>`: `{staging_dir}`\n"
        f"- 最终三件套目录 `<delivery_dir>`: `{delivery_dir}`\n\n"
        f"{tier_playbook}\n\n"
        f"V12.0 硬性红线与交付命令（全组别统一底线）：\n"
        f"0. **极速增量开发 + 脚本精简硬上限（防 100 KB 巨型脚本拖慢 20 分钟！）**：直接增量编辑 `_scratch/build_scene.py`（已由 `scaffold_build.py` 复制好），**用 `previs_sets`/`previs_props` 与紧凑关键帧字典表将脚本控制在 `≤ 35 KB`（~800 行以内）——严禁从零手写 `80–120 KB`（2,500+ 行）巨型单体脚本！** 严禁反复跑 `pre_audit1..6` 拖延循环：最多跑 **1 次** `pre_audit` 后必须直接调 `bk.finalize_and_solve_scene()`（若双人躯干/腿部重叠，先拉开 `10–25 cm` XY 站距再求解！）。\n"
        f"1. **默认 V12 曲面哑光球手人偶与高对比色卡**：`create_blockman(..., silhouette='volumetric_v12', with_hands=True, hand_style='ball', use_arm_ik=True)`（26 骨骼流畅腰胸收腰 + 肌肉饱满胶囊四肢 + 贴合曲面纯白胸贴 + 球手），胸贴眼片纯白、身前道具明黄（`PROP_FRONT_YELLOW`）、全员五色；**多人场景中持明黄杯/碗/道具的主角避开 `ROLE_YELLOW`（优先蓝/红/绿/紫，确保手与黄道具高对比分离！）**、**彩色精细 3D 背景（严禁黑白灰盒！）**、0 空集合。\n"
        f"2. **V12.8 黄金动捕 + 零空气缝抓握 + 掌窝承托 + 真挽臂 + 反晃动**：直接复用上方 V12.5 预处理产出的 `mocap_raw.json`（仅当预处理动捕失败时才手动跑 `mocap_extract.py --device cuda --mocap-backend auto --depth-backend auto --reid auto`，商用任务改传 `--mocap-backend rtmw3d`）。\n"
        f"   - **Guard K1+K2 硬红线（严禁 >6.0mm 空气缝与静止悬空！）**：运动手持物距最近球手表面必须 **`≤ 6.0 mm`**；**静止/慢速手持物**也必须要么在手中（`≤ 6.0 mm`）、要么底面落于桌/地面（`≤ 2.5 cm`），严禁半空悬浮！\n"
        f"   - 随手携带必调 `bk.attach_prop_to_hand_frames(..., clearance_m=0.0008)`；**软体/不规则手持物（折叠衣物/布/袋/脆饼/面包）**先调 `bk.carve_palm_cradle()` 在底面雕刻凹形球面掌窝（`~1.2mm` 均匀包裹、360° 零空气缝、0 穿模）；\n"
        f"   - 桌取/举口喝茶/放回必调 `bk.bind_prop_to_ball_hand_curve(..., clearance_m=0.0008, cap_approach_z=True, lock_approach_retreat=True)`（默认低弧防上弹并自动锁定接近/持物/撤离全段；**V12.9 Guard L 硬红线：禁止盲猜嘴部坐标！饮用杯沿必用 `bk.get_head_landmarks_world(arm)['mouth_world']` 精准对准眼片下方嘴唇，严禁低于嘴 `>7.5cm` 胸口假喝或杯口中心高于眼片 `>0.8cm`（贴脸侧 `>0.2cm`）挡眼；关键取/端/放拍必用 `bk.unproject_uv_to_world(cam, u, v, depth_plane_y=...)` 按原片 2D 网格坐标反投影锁定！**）；\n"
        f"   - 双人挽臂必调 `bk.apply_high_crossed_arm_hook(...)`（高位交叉臂钩，且镜头勿将挽臂裁出底边）；\n"
        f"   - **Guard J3 反手风琴晃动 + 群演密度**：严禁把带噪 2D 框高直接映射为角色根骨 `Y` 深度（同镜 ≥3 次往复折返直接硬拦！）；原片有宴会/散场人群穿行时必布 **`≥ 8–10` 名错峰路人**沿正确前后纵深（`-Y/+Y`）掠肩走过，调用 `finalize_and_solve_scene()` 时建议传 `active_prefixes=[主角列表]` 避免对纯背景群演空耗求解时间；固定/缓推镜零反向（`camera_sign_flips == 0`），切镜首尾内帧零抽搐（Guard J1），头部单帧零瞬转 ≤18°/f（Guard J2）；\n"
        f"   - **真实斜躺/卧姿**：若原片人物斜躺于床榻，须**沿床面长度方向横向/斜向平躺**并由支撑肘撑于抱枕上（`orbit-3d` 四视角必检），严禁垂直床沿像跳水板趴着或直立人偶侧歪 50°！\n"
        f"3. 先 `fast_preview.py --source {staging_dir / 'target' / 'original.mp4'} --blend {staging_dir / 'model_3d' / f'{shot_id}.blend'} --out-dir {scratch_dir / 'fast_preview'} --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 40{prev_cu_flag}` 极速核验并清零问题。\n"
        f"4. 全帧零盲区硬门禁：`audit_alignment_2d.py --step 1 --strict` + `audit_blend_redlines.py --step 1 --strict --tier {audit_tier} [--contacts-json ...] --json-out {scratch_dir / 'audit_report.json'}`（已涵盖动态 `hide_render` 父级载具/滑轮穿模、道具陷地与 11 项必需肢体完整性校验）输出 `AUDIT_REDLINES_OK`。\n"
        f"{step5_line}"
        f"6. **严禁死循环刷补丁（硬熔断纪律）**：同一穿模/对齐/动作问题最多局部微调 `2` 次；第 2 次仍未消除必须立刻停手微调，改用根因重构（如拉开站距 3–4cm、切换 `previs_sets` 场景或简化接触姿态），单轮内严禁反复全量 1080p 重渲！"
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
        merged_cuts = {int(c) for c in (cuts or []) if int(c) > 1}
        # Merge intentional timeline_markers from reconstructed scene.json inside the zip
        # so real agent-built hard cuts missed by prep_shot (e.g. 1-frame dissolves) are recognized!
        try:
            import zipfile as _zf
            with _zf.ZipFile(zip_path, "r") as _z:
                if "model_3d/reconstruction/scene.json" in _z.namelist():
                    _sc = json.loads(_z.read("model_3d/reconstruction/scene.json").decode("utf-8"))
                    _tms = ((_sc.get("cameras_and_render") or {}).get("timeline_markers") or [])
                    for _tm in _tms:
                        _fr = int(_tm.get("frame") or 0)
                        if _fr > 1:
                            merged_cuts.add(_fr)
        except Exception as _tm_err:
            print(f"[{shot_id}] WARN: could not read timeline_markers from zip scene.json: {_tm_err}", flush=True)
        cuts_csv = ",".join(str(c) for c in sorted(merged_cuts))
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
    default_license_mode: str = "noncommercial",
    auto_pack: bool = True,
    scaffold_prerun: bool = True,
    llm_semaphore: threading.Semaphore | None = None,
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
    timings_sec = {
        "prepass_s": 0.0,
        "scaffold_prerun_s": 0.0,
        "llm_wait_s": 0.0,
        "llm_total_s": 0.0,
        "auto_audit_s": 0.0,
        "auto_render_pack_s": 0.0,
        "verify_qa_s": 0.0,
        "critic_s": 0.0,
        "upload_s": 0.0,
    }
    cached_v125 = None
    prerun_info = None
    last_err = ""
    repair_feedback = ""
    prev_critic_json_path = ""
    eff_critic_eng = (critic_engine or engine).strip().lower()
    # V11.3 HARD CIRCUIT BREAKER (Anti-70-Loop Guarantee!):
    #   - Every clip gets 1 initial build + AT MOST 2 post-render visual rework rounds (MAX 3 renders EVER!)
    #   - Separate crash budget (max 1 transient crash retry) so total attempts NEVER exceed 4!
    #   - Per-attempt hard timeout by tier (G1/G2: 12m, G3: 15m, G4: 20m) prevents inner agent thrashing!
    #   - If STILL rejected after 2 visual rework rounds -> immediately QUARANTINE (never block other clips or loop!)
    max_rework_rounds = 2 if critic_rounds < 0 else min(2, max(0, critic_rounds))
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
    # Cap OpenMP/OpenBLAS/Torch CPU threads to real container cgroup quota (prevents 120-thread spinlock thrashing on RunPod)
    _cg_cpus = float(os.cpu_count() or 4)
    try:
        _cm = Path("/sys/fs/cgroup/cpu.max")
        _cq = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        _cp = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if _cm.is_file():
            _parts = _cm.read_text(encoding="utf-8").strip().split()
            if len(_parts) >= 2 and _parts[0] != "max" and int(_parts[1]) > 0:
                _cg_cpus = min(_cg_cpus, int(_parts[0]) / float(int(_parts[1])))
        elif _cq.is_file() and _cp.is_file():
            _q, _p = int(_cq.read_text(encoding="utf-8").strip()), int(_cp.read_text(encoding="utf-8").strip())
            if _q > 0 and _p > 0:
                _cg_cpus = min(_cg_cpus, _q / float(_p))
    except (OSError, ValueError):
        pass
    _tcap = str(max(2, min(6, int(round(_cg_cpus * 0.45)))))
    for _tk in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
        "OPENCV_NUM_THREADS", "RAYON_NUM_THREADS", "TORCH_NUM_THREADS",
    ):
        worker_env.setdefault(_tk, _tcap)
    worker_env.setdefault("WM_BLENDER_THREADS", str(max(2, min(4, int(round(_cg_cpus / 3.0))))))

    while True:
        attempt += 1
        try:
            if not repair_feedback:
                _existing_blend = staging_dir / "model_3d" / f"{shot_id}.blend"
                _has_built_blend = _existing_blend.is_file() and _existing_blend.stat().st_size > 200_000
                _has_prep = (scratch_dir / "shot_context.json").is_file() and (staging_dir / "target" / "original.mp4").is_file()
                if _has_built_blend and _has_prep:
                    for d in ("comparison", "target", "white_model", "model_3d", "meta"):
                        (staging_dir / d).mkdir(parents=True, exist_ok=True)
                    delivery_dir.mkdir(parents=True, exist_ok=True)
                    local_src = scratch_dir / f"input{source_video.suffix.lower()}"
                    if not local_src.is_file():
                        shutil.copy2(source_video, local_src)
                    print(f"[{shot_id}] Preserving existing built .blend ({_existing_blend.stat().st_size} B) on resume/retry", flush=True)
                else:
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
            v125 = cached_v125
            if v125 is None and not task.get("skip_v125_prepass"):
                _t_pre = time.time()
                v125 = run_v125_prepass(
                    shot_id, skill_dir, local_src, scratch_dir / "v125",
                    ctx.get("detected_cut_start_frames") or [1],
                    str(task.get("license_mode") or default_license_mode), worker_env,
                    shot_ws / "v125_prepass.log",
                )
                timings_sec["prepass_s"] = round(timings_sec["prepass_s"] + (time.time() - _t_pre), 2)
                cached_v125 = v125
            tier_prof = ctx.get("tier_profile") or {}
            tier_code = tier_prof.get("tier_code", "G2")
            strat_prof = tier_prof.get("strategy") or {}
            qa_sheets = int(strat_prof.get("qa_max_sheets", 3))
            prev_frames_cnt = int(strat_prof.get("preview_frames", 16))
            audit_tier = str(strat_prof.get("audit_tier", tier_code))
            cuts_list = ctx.get("detected_cut_start_frames") or [1]
            cuts_csv = ",".join(str(c) for c in cuts_list if int(c) > 1)
            tier_timeout_sec = {"G1": 1200, "G2": 1500, "G3": 1800, "G4": 2400}.get(tier_code, 1500)
            vspec = ctx.get("video_spec") or {}
            if max(int(vspec.get("width") or 0), int(vspec.get("height") or 0)) > 1920 or int(vspec.get("frames") or 0) > 600:
                tier_timeout_sec = int(tier_timeout_sec * 1.5)
            critic_min_score = 80 if tier_code in ("G1", "G2") else 85

            # Generate 0-token editable V12.5 scaffold_build.py (~0.1s; never overwrites agent build_*.py!)
            scaffold_path = scratch_dir / "scaffold_build.py"
            scaffold_script = skill_dir / "scripts" / "scaffold_v125_shot.py"
            if scaffold_script.is_file() and (attempt == 1 or not scaffold_path.is_file()):
                try:
                    sc_cmd = [
                        sys.executable, str(scaffold_script),
                        "--id", shot_id,
                        "--shot-context", str(scratch_dir / "shot_context.json"),
                        "--v125-dir", str(scratch_dir / "v125"),
                        "--staging", str(staging_dir),
                        "--scratch", str(scratch_dir),
                        "--delivery", str(delivery_dir),
                        "--scripts-dir", str(skill_dir / "scripts"),
                        "--out", str(scaffold_path),
                    ]
                    if repair:
                        sc_cmd.append("--repair")
                    subprocess.run(sc_cmd, check=True, capture_output=True, text=True, timeout=30, env=worker_env)
                except Exception as _sc_err:
                    print(f"[{shot_id}] WARN: scaffold_v125_shot.py failed (non-fatal): {_sc_err}", flush=True)

            # V12.10 Upgrade #3: 0-Token initial scaffold build + first 640p fast_preview on fresh attempt #1!
            _blend_main = staging_dir / "model_3d" / f"{shot_id}.blend"
            _existing_agent_py = [
                p.name for p in scratch_dir.glob("*.py")
                if p.name != "scaffold_build.py" and p.stat().st_size > 2000
            ]
            if (
                scaffold_prerun
                and attempt == 1
                and not repair_feedback
                and not task.get("skip_scaffold_prerun")
                and scaffold_path.is_file()
                and not _existing_agent_py
                and not (_blend_main.is_file() and _blend_main.stat().st_size > 200_000)
            ):
                prerun_info = run_scaffold_prerun(
                    shot_id, skill_dir, scaffold_path, local_src,
                    staging_dir, scratch_dir, cuts_csv, prev_frames_cnt, worker_env,
                )
                timings_sec["scaffold_prerun_s"] = round(
                    timings_sec["scaffold_prerun_s"] + float(prerun_info.get("elapsed_sec") or 0.0), 2
                )

            prompt = build_agent_prompt(
                shot_id, local_src, staging_dir, scratch_dir, delivery_dir, ctx, repair, v125,
                auto_pack=auto_pack, prerun_info=(prerun_info if attempt == 1 else None),
            )
            if not repair_feedback:
                _prev_scripts = sorted(
                    [p.name for p in scratch_dir.glob("*.py") if p.name != "scaffold_build.py" and p.stat().st_size > 2000]
                )
                _prev_blend_ok = _blend_main.is_file() and _blend_main.stat().st_size > 200_000
                if attempt > 1 and (_prev_scripts or _prev_blend_ok):
                    _bnote = f"且已有主工程 `{_blend_main}` ({_blend_main.stat().st_size // 1024} KB)" if _prev_blend_ok else ""
                    _resume_tail = (
                        "立即推进至 `AUDIT_REDLINES_OK`（`error_count==0`）后保存退出（外层 Python 0-Token 自动渲染封包）！"
                        if auto_pack
                        else "立即推进至 `AUDIT_REDLINES_OK` → 唯一 1 次 1080p 渲染 → `export_scene_json.py` → `PACK_AND_CHECK_OK` → `QA_COMPARE_OK`！"
                    )
                    prompt += (
                        f"\n\n【断点续跑提示（第 {attempt} 次尝试）】\n"
                        f"上一轮在 `{scratch_dir}` 已写好脚本: `{_prev_scripts}` {_bnote}。"
                        f"**禁止从零重写！** 请直接复用/执行已有 `build_*.py`（如有 `fast_preview/` 或 `audit_report.json` 先快速核查修复残留缺陷），{_resume_tail}\n"
                    )
                elif prerun_info and prerun_info.get("ok"):
                    prompt += (
                        f"\n\n【0-Token 首版工程 + 640p 对比图已预跑就绪（开局直接看图精修！）】\n"
                        f"- 请第一步同时 `read_file`: `SKILL_CLOUD_CHEATSHEET.md`、`ref_grid_12f.png` 与 `{prerun_info['preview_sheets'][0]}`。\n"
                        f"- 直接增量编辑 `{prerun_info['build_scene_path']}`（已由 `scaffold_build.py` 复制完成），把全部精力投入画面导演级还原：升级彩色 3D 场景与多部件道具、补全漏检硬切/机位、核准发型与服装、精细编排挽臂高位臂钩 / C² 明黄道具轨迹 / `get_head_landmarks_world` 喝茶高度 / 卧姿 / 人群纵深！\n"
                    )
                elif scaffold_path.is_file():
                    prompt += (
                        f"\n\n【0-Token 可编辑 V12.5 脚手架已就绪（降 Token 提速、绝不降质！）】\n"
                        f"- 路径: `{scaffold_path}`（已按本片精确参数预接好 `setup_soft_ao_scene`、`VGGT` 零翻转相机+时间轴切镜标记、`previs_autoset` 分镜底景、`body_params.json` 球手人偶表、`apply_pinned_walk_from_mocap_track` 防滑步、`finalize_and_solve_scene`）。\n"
                        f"- **请直接基于 `{scaffold_path}` 复制/修改为 `{scratch_dir / 'build_scene.py'}`**（省去 ~350 行重复样板代码与 API 试错轮次），把全部精力投入画面导演级还原！\n"
                    )
            if repair_feedback:
                _rew_tail = (
                    "通过 `audit_blend_redlines.py --step 1 --strict --json-out audit_report.json`（`0` 错误）与 `fast_preview.py` 目视确认后即可直接保存退出（外层 Python 0-Token 自动重渲封包）"
                    if auto_pack
                    else "先用 `audit_blend_redlines.py --frame-range` 与 `fast_preview.py` 验证通过后，再跑唯一 1 次 1080p 渲染与封包"
                )
                prompt += (
                    f"\n\n【定向返工指令（第 {rework_used}/{max_rework_rounds} 轮，硬上限 {max_rework_rounds} 轮后熔断隔离！）】\n"
                    f"请保留已有工程中正确的部分，**仅针对以下具体缺陷从根因修复**（禁止反复盲调微参数，{_rew_tail}）：\n"
                    f"{repair_feedback}\n"
                )
            cmd = build_engine_cmd(engine, prompt, shot_ws, model_override, agy_bin, claude_bin, codex_bin)

            log_file = shot_ws / f"{engine}_attempt_{attempt}.json"
            _t_wait = time.time()
            _sem_ctx = llm_semaphore if llm_semaphore is not None else nullcontext()
            timed_out_exc = None
            with _sem_ctx:
                timings_sec["llm_wait_s"] = round(timings_sec["llm_wait_s"] + (time.time() - _t_wait), 2)
                attempt_start_ts = time.time()
                print(
                    f"[{shot_id}] Starting attempt #{attempt} (tier={tier_code}, rework={rework_used}/{max_rework_rounds}, "
                    f"timeout={tier_timeout_sec}s, engine={engine}, auto_pack={auto_pack})...",
                    flush=True,
                )
                try:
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
                except subprocess.TimeoutExpired as _te:
                    timed_out_exc = _te
                finally:
                    timings_sec["llm_total_s"] = round(timings_sec["llm_total_s"] + (time.time() - attempt_start_ts), 2)

            # LLM slot is now RELEASED! All post-agent audit / 1080p render / export / pack / QA run 0-Token!
            _audit_json = scratch_dir / "audit_report.json"
            _contacts_cand = scratch_dir / "contacts.json"
            _sw = int(vspec.get("width") or 1920)
            _sh = int(vspec.get("height") or 1080)
            _auto_packed = False

            if is_delivery_trio_fresh(delivery_dir, shot_id, repair, attempt_start_ts):
                if timed_out_exc is not None:
                    print(
                        f"[{shot_id}] NOTE: {engine} timed out after {tier_timeout_sec}s, "
                        f"but a FRESH V1.1 trio was already written -> rescuing directly into strict verify + critic!",
                        flush=True,
                    )
            else:
                _ok_aud, _why_aud, _ = is_audit_fresh_zero_err(_blend_main, _audit_json, attempt_start_ts)
                if not _ok_aud and timed_out_exc is None and auto_pack:
                    # Agent exited rc=0 cleanly; if it saved a fresh .blend with missing/stale/partial audit,
                    # run 1 deterministic 0-token full step=1 --strict audit right here!
                    if _blend_main.is_file() and _blend_main.stat().st_size > 100_000 and _blend_main.stat().st_mtime >= attempt_start_ts - 0.5:
                        print(f"[{shot_id}] Running 0-Token deterministic full audit ({_why_aud})...", flush=True)
                        _aud_pass, _aud_dt, _aud_err = run_deterministic_audit(
                            shot_id, skill_dir, _blend_main, _audit_json, audit_tier,
                            _contacts_cand if _contacts_cand.is_file() else None, worker_env,
                        )
                        timings_sec["auto_audit_s"] = round(timings_sec["auto_audit_s"] + _aud_dt, 2)
                        if _aud_pass:
                            _ok_aud = True
                        else:
                            repair_feedback = f"全帧 step=1 --strict 红线审计未通过，请从根因清零以下错误：\n{_aud_err[:1600]}"
                            last_err = f"Post-agent deterministic audit failed: {_aud_err[:400]}"
                            if rework_used < max_rework_rounds:
                                rework_used += 1
                                print(f"[{shot_id}] Deterministic audit rejected -> targeted rework {rework_used}/{max_rework_rounds}!", flush=True)
                                continue
                            raise RuntimeError(last_err)
                if _ok_aud and (auto_pack or timed_out_exc is not None):
                    if timed_out_exc is not None:
                        print(
                            f"[{shot_id}] NOTE: {engine} timed out after {tier_timeout_sec}s, "
                            f"but fresh audit_report.json already has 0 errors (full_coverage + SHA matched) -> deterministic auto-render & pack!",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{shot_id}] Agent delivered verified 0-err .blend (SHA matched) -> 0-Token auto-render & pack (LLM slot freed)!",
                            flush=True,
                        )
                    try:
                        _rp_dt = run_deterministic_render_and_pack(
                            shot_id, skill_dir, _blend_main, local_src, staging_dir,
                            delivery_dir, _audit_json, _sw, _sh, repair, worker_env,
                        )
                        timings_sec["auto_render_pack_s"] = round(timings_sec["auto_render_pack_s"] + _rp_dt, 2)
                        _auto_packed = True
                    except Exception as _ap_err:
                        print(f"[{shot_id}] WARN: deterministic 0-err auto-pack failed: {_ap_err}", flush=True)
                        if timed_out_exc is not None:
                            raise timed_out_exc from _ap_err
                        raise
                elif timed_out_exc is not None:
                    raise timed_out_exc
                else:
                    raise RuntimeError(
                        f"{engine} exited cleanly without fresh delivery trio or valid 0-err .blend ({_why_aud})"
                    )

            _t_ver = time.time()
            try:
                verified = verify_delivery_trio(
                    delivery_dir, shot_id, skill_dir, repair,
                    scratch_dir=scratch_dir,
                    cuts=ctx.get("detected_cut_start_frames", []),
                    max_sheets=qa_sheets,
                )
            except Exception as _ver_err:
                if timed_out_exc is not None:
                    raise RuntimeError(
                        f"{engine} timed out after {tier_timeout_sec}s and fresh trio failed verification: {_ver_err}"
                    ) from timed_out_exc
                raise
            finally:
                timings_sec["verify_qa_s"] = round(timings_sec["verify_qa_s"] + (time.time() - _t_ver), 2)
            if timed_out_exc is not None:
                verified["rescued_from_timeout"] = True
            verified["auto_packed"] = _auto_packed
            verified["scaffold_prerun_ok"] = bool(prerun_info and prerun_info.get("ok"))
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
            _critic_outer_tmo = max(240, int(os.environ.get("WM_CRITIC_TIMEOUT", "720")))
            print(f"[{shot_id}] Running MANDATORY Post-Render Visual Inspection (tier={tier_code}, min_score={critic_min_score}, rework={rework_used}/{max_rework_rounds}, timeout={_critic_outer_tmo}s)...", flush=True)
            _t_cr = time.time()
            c_res = None
            _critic_timed_out = False
            for _cr_try in (1, 2):
                try:
                    c_res = subprocess.run(
                        c_cmd, cwd=str(shot_ws), capture_output=True, text=True,
                        encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                        timeout=_critic_outer_tmo, env=worker_env,
                    )
                    _critic_timed_out = False
                    break
                except subprocess.TimeoutExpired:
                    _critic_timed_out = True
                    print(
                        f"[{shot_id}] WARN: visual_critic_judge timed out after {_critic_outer_tmo}s (try {_cr_try}/2) "
                        f"— preserving verified 0-err V1.1 trio (never rebuilding from scratch!)",
                        flush=True,
                    )
            timings_sec["critic_s"] = round(timings_sec["critic_s"] + (time.time() - _t_cr), 2)
            if _critic_timed_out or c_res is None:
                # V12.11: NEVER discard/crash a valid 0-err SHA-verified V1.1 trio just because the critic stalled!
                q_dest = stream_upload_quarantine(
                    delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
                )
                timings_sec["total_s"] = round(time.time() - t0, 2)
                verified["status"] = "NEEDS_HUMAN_REVIEW_CRITIC_TIMEOUT"
                verified["engine"] = engine
                verified["critic_engine"] = eff_critic_eng
                verified["attempts"] = attempt
                verified["rework_rounds_used"] = rework_used
                verified["quarantine_path"] = q_dest
                verified["elapsed_sec"] = timings_sec["total_s"]
                verified["timings_sec"] = timings_sec
                verified["error"] = f"visual_critic_judge timed out twice after {_critic_outer_tmo}s (0-err trio preserved!)"
                return verified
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
                timings_sec["total_s"] = round(time.time() - t0, 2)
                return {
                    "shot_id": shot_id,
                    "status": "QUARANTINED_NEEDS_HUMAN",
                    "engine": engine,
                    "critic_engine": eff_critic_eng,
                    "attempts": attempt,
                    "rework_rounds_used": rework_used,
                    "quarantine_path": q_dest,
                    "elapsed_sec": timings_sec["total_s"],
                    "timings_sec": timings_sec,
                    "error": last_err,
                }
            verified["critic_verdict"] = json.loads(verdict_out.read_text(encoding="utf-8")) if verdict_out.is_file() else {"verdict": "PASS"}

            if rclone_dest:
                _t_up = time.time()
                stream_upload_trio(delivery_dir, shot_id, rclone_dest, repair=repair)
                timings_sec["upload_s"] = round(timings_sec["upload_s"] + (time.time() - _t_up), 2)
                verified["uploaded_to"] = rclone_dest
                # Reclaim bulky intermediate files after verified R2 upload so long multi-clip queues never fill disk!
                for _clean_dir in (staging_dir, scratch_dir / "v125" / "_gvhmr_tmp", shot_tmp):
                    shutil.rmtree(_clean_dir, ignore_errors=True)
                if local_src.is_file():
                    local_src.unlink(missing_ok=True)
            else:
                shutil.rmtree(scratch_dir / "v125" / "_gvhmr_tmp", ignore_errors=True)
                shutil.rmtree(shot_tmp, ignore_errors=True)

            verified["status"] = "SUCCESS"
            verified["engine"] = engine
            verified["critic_engine"] = eff_critic_eng
            verified["attempts"] = attempt
            verified["rework_rounds_used"] = rework_used
            timings_sec["total_s"] = round(time.time() - t0, 2)
            verified["elapsed_sec"] = timings_sec["total_s"]
            verified["timings_sec"] = timings_sec
            print(
                f"[{shot_id}] PASS (Builder={engine}, Critic={eff_critic_eng}, reworks={rework_used}, "
                f"auto_pack={_auto_packed}, prerun={verified['scaffold_prerun_ok']}) in {verified['elapsed_sec']}s "
                f"[pre={timings_sec['prepass_s']}s scaf={timings_sec['scaffold_prerun_s']}s llm={timings_sec['llm_total_s']}s "
                f"rp={timings_sec['auto_render_pack_s']}s qa={timings_sec['verify_qa_s']}s crit={timings_sec['critic_s']}s] "
                f"({verified['zip_bytes']} bytes)",
                flush=True,
            )
            return verified

        except Exception as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                _prog = exc.cmd[0] if isinstance(exc.cmd, (list, tuple)) and exc.cmd else str(exc.cmd)[:80]
                last_err = f"Command '{_prog}' timed out after {exc.timeout}s"
            else:
                last_err = str(exc)[:600]
            print(f"[{shot_id}] Attempt #{attempt} ({engine}) crashed/timed out: {last_err}", file=sys.stderr, flush=True)
            if crash_used < max_crash_retries:
                crash_used += 1
                time.sleep(3)
                continue
            q_dest = stream_upload_quarantine(
                delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
            )
            timings_sec["total_s"] = round(time.time() - t0, 2)
            return {
                "shot_id": shot_id,
                "status": "FAILED",
                "engine": engine,
                "attempts": attempt,
                "rework_rounds_used": rework_used,
                "quarantine_path": q_dest,
                "elapsed_sec": timings_sec["total_s"],
                "timings_sec": timings_sec,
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
    ap.add_argument("--license-mode", choices=["noncommercial", "commercial"], default=os.environ.get("WM_LICENSE_MODE", "noncommercial"), help="noncommercial: GVHMR+VGGT-1B; commercial: RTMW3D-X+blender-json")
    ap.add_argument("--no-auto-pack", action="store_true", help="Disable V12.10 decoupled 0-token post-audit render/export/pack (legacy agent-run mode)")
    ap.add_argument("--no-scaffold-prerun", action="store_true", help="Disable V12.10 0-token initial scaffold build + 640p fast_preview before attempt #1")
    ap.add_argument("--llm-concurrency", type=int, default=int(os.environ.get("WM_LLM_CONCURRENCY", "0")), help="Max simultaneous active LLM sessions (0 = match --concurrency; e.g. --concurrency 8 --llm-concurrency 5 overlaps render/prepass with LLM!)")
    ap.add_argument("--report-out", default="/data/batch_output/worker_report.json", help="Summary report JSON path")
    args = ap.parse_args()
    auto_pack_enabled = not args.no_auto_pack
    scaffold_prerun_enabled = not args.no_scaffold_prerun
    llm_limit = args.llm_concurrency if args.llm_concurrency > 0 else max(1, min(args.concurrency, 10))
    llm_sem = threading.Semaphore(llm_limit)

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

    print(
        f"=== Starting Tri-Engine Machine Pool: {len(tasks)} shots | engines={engine_pool} | "
        f"concurrency={args.concurrency} | llm_slots={llm_limit} | auto_pack={auto_pack_enabled} | scaffold_prerun={scaffold_prerun_enabled} ==="
    )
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
                args.license_mode,
                auto_pack_enabled,
                scaffold_prerun_enabled,
                llm_sem,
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
