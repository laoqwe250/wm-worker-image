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


class _CrossProcessSlotLock:
    """V12.16 Linux cross-process flock slot pool so independent 1-shot `run_machine_worker.py`
    invocations (launched by `queue_dispatcher.py` dynamic work-stealing!) share pod-wide CPU
    solve slots and LLM concurrency caps cleanly without thrashing. No-op on Windows."""

    def __init__(self, name: str, slots: int, tag: str = ""):
        self.name = name
        self.slots = max(1, int(slots))
        self.tag = tag or name
        self._fh = None

    def __enter__(self):
        if os.name == "nt":
            return self
        try:
            import fcntl
        except ImportError:
            return self
        lock_dir = Path(os.environ.get("WM_LOCK_DIR", "/tmp"))
        lock_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            for i in range(self.slots):
                fh = open(lock_dir / f"{self.name}_{i}.lock", "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    fh.close()
                    continue
                self._fh = fh
                waited = time.time() - t0
                if waited >= 2.0:
                    print(f"[{self.tag}] Acquired cross-process {self.name} slot {i}/{self.slots} after {waited:.1f}s", flush=True)
                return self
            time.sleep(1.0)

    def __exit__(self, exc_type, exc, tb):
        if self._fh is not None:
            try:
                import fcntl
                fcntl.flock(self._fh, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        return False


_RATE_LIMIT_PATTERNS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "resource_exhausted",
    "resource exhausted",
    "quota exceeded",
    "quota_exceeded",
    "usage limit",
    "hit your limit",
    "rolling quota",
    "capacity exhausted",
)
_HTTP_429_RE = re.compile(
    r"(?:"
    r"http(?:/\d(?:\.\d)?)?\s+(?:error\s+)?429\b"
    r"|(?:status|status_code|statuscode|http_status|error_code|error|err|code)\s*[\"'`=:(\s]{1,4}429\b"
    r"|\b429\s+(?:too\s+many|rate[\s_-]*limit|quota|resource[\s_-]*exhausted|error|status)\b"
    r")",
    re.IGNORECASE,
)


def is_rate_limit_error(text: str) -> bool:
    s = str(text or "")
    low = s.lower()
    return any(tok in low for tok in _RATE_LIMIT_PATTERNS) or bool(_HTTP_429_RE.search(s))


def extract_critic_score(verdict: dict | None) -> float | None:
    if not isinstance(verdict, dict):
        return None
    for k in ("overall_score", "score", "total_score", "final_score"):
        v = verdict.get(k)
        if isinstance(v, (int, float)):
            return round(float(v), 2)
    return None


def run_v125_prepass(shot_id: str, skill_dir: Path, local_src: Path, work_dir: Path, cuts: list,
                     license_mode: str, env: dict, log_path: Path) -> dict:
    """Run scripts/v125_prepass.py once per clip (mocap -> camera v12 -> scene bundle -> body params).
    Never raises: the returned dict (and v125_prepass.json) tells the agent exactly what succeeded."""
    report_path = work_dir / "v125_prepass.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    cmd = [sys.executable, str(skill_dir / "scripts" / "v125_prepass.py"), "--video", str(local_src),
           "--work-dir", str(work_dir), "--device", "cuda", "--license-mode", license_mode,
           "--mocap-lock-slots", str(GPU_PREPASS_SLOTS)]
    cuts_all = ",".join(str(int(c)) for c in (cuts or []) if int(c) >= 1)
    if cuts_all:
        cmd += ["--cuts", cuts_all]
    # V12.13: Fine-grained GPU slot locking happens INSIDE v125_prepass.py so the 2-slot mocap lock
    # is released IMMEDIATELY once mocap_raw.json is written (~45-75s earlier for queued 3rd+ clips!),
    # while VGGT stays serialized via wm_vggt_gpu.lock and MoGe-2 is capped to GPU_PREPASS_SLOTS!
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=V125_PREPASS_TIMEOUT, env=env)
        log_path.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = -9
        log_path.write_text(f"TIMEOUT after {V125_PREPASS_TIMEOUT}s", encoding="utf-8")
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


def export_and_upload_qa_meta(
    scratch_dir: Path,
    qa_meta_dir: Path,
    shot_id: str,
    rclone_dest: str,
    summary_payload: dict,
) -> str:
    """V12.16 Export lightweight QA thumbnails (~250KB JPG sheets) + critic/audit JSON outside
    strict 3-file V1.1 `data/{id}/v1/` so 3,000+ clip HTML QA dashboards load without pulling 130GB ZIPs!"""
    qa_meta_dir.mkdir(parents=True, exist_ok=True)
    qa_src = scratch_dir / "post_export_qa_verify"
    if qa_src.is_dir():
        for jp in sorted(qa_src.glob("*.jpg")):
            shutil.copy2(jp, qa_meta_dir / jp.name)
    for vp in sorted(scratch_dir.glob("critic_verdict_r*.json")):
        shutil.copy2(vp, qa_meta_dir / vp.name)
    aud_src = scratch_dir / "audit_report.json"
    if aud_src.is_file():
        shutil.copy2(aud_src, qa_meta_dir / "audit_report.json")
    (qa_meta_dir / "meta_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if rclone_dest:
        remote_m = f"{rclone_dest.rstrip('/')}/qa_meta/{shot_id}"
        subprocess.run(
            ["rclone", "copy", str(qa_meta_dir), remote_m, "--transfers", "4"],
            check=False,
            env=direct_network_env(),
        )
        return remote_m
    return str(qa_meta_dir)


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
    patch_path = scratch_dir / "director_patch.py"
    orig_copy = scratch_dir / "scaffold_build.orig.py"
    preview_dir = scratch_dir / "scaffold_preview"
    result = {
        "schema": "wm_scaffold_prerun_v2",
        "ok": False,
        "blend_ok": False,
        "blend_path": str(blend_path),
        "scaffold_path": str(scaffold_path),
        "director_patch_path": str(patch_path),
        "build_scene_path": str(patch_path),
        "scaffold_sha256": sha256_file(scaffold_path) if scaffold_path.is_file() else "",
        "blend_bytes": 0,
        "preview_dir": str(preview_dir),
        "preview_sheets": [],
        "elapsed_sec": 0.0,
        "error": "",
    }
    logs = []
    try:
        if scaffold_path.is_file():
            shutil.copy2(scaffold_path, orig_copy)
            try:
                os.chmod(scaffold_path, 0o444)
            except OSError:
                pass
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


def run_zero_token_residual_polish(
    shot_id: str,
    skill_dir: Path,
    blend_path: Path,
    audit_json: Path,
    audit_tier: str,
    contacts_json: Path | None,
    worker_env: dict,
    max_errors_to_try: int = 40,
    mode: str = "full",
    max_floor_pen_cm: float = -1.0,
) -> tuple[bool, float, str]:
    """V12.15 0-Token deterministic post-audit residual polisher.
      - `mode="micro-floor"` (default ON, zero motion tampering): ONLY applies C1 feathered Z-lift
        on foot/ankle meshes (`脚`/`踝球`) dipping `<= 2.0 cm` below `z=0`. Never touches arms,
        hands, head, spine, props, or XY trajectory!
      - `mode="full"` (opt-in `--enable-auto-polish`): full residual mechanical polisher.
    Always snapshots & rolls back BOTH `.blend` and `audit_report.json` if `error_count` does not drop."""
    pol_script = skill_dir / "scripts" / "auto_polish_residuals.py"
    if not pol_script.is_file() or not audit_json.is_file() or not blend_path.is_file():
        return False, 0.0, ""
    is_micro = str(mode or "full").strip().lower() == "micro-floor"
    eff_cm = max_floor_pen_cm if max_floor_pen_cm > 0 else (2.0 if is_micro else 6.5)
    try:
        ar0 = json.loads(audit_json.read_text(encoding="utf-8"))
        err0 = int(ar0.get("error_count", 999))
        errs0 = ar0.get("errors") or []
    except Exception:
        return False, 0.0, ""
    if err0 <= 0:
        return False, 0.0, ""
    if not is_micro and err0 > max_errors_to_try:
        return False, 0.0, ""
    if is_micro:
        # Fast pre-check: only spawn Blender if at least one foot/ankle floor dip <= eff_cm exists!
        _re_fp = re.compile(r"\[红线1-陷地穿模\]\s+'[^']+_(?:脚|踝球)\.[LR]'[^m]*min_z=([\-0-9.]+)m")
        _has_micro = False
        for _el in errs0:
            _m = _re_fp.search(str(_el))
            if _m and -eff_cm * 0.01 <= float(_m.group(1)) < 0.0:
                _has_micro = True
                break
        if not _has_micro:
            return False, 0.0, ""

    # Run 1 pass for micro-floor, up to 2 passes for full mode while error count strictly decreases
    t0 = time.time()
    cur_err = err0
    last_summ = ""
    blender_bin = _resolve_blender_bin(worker_env)
    pass_seq = (1,) if is_micro else (1, 2)
    tag = f"micro_floor_pin(<={eff_cm:.1f}cm)" if is_micro else "auto_polish_residuals"
    for _p_idx in pass_seq:
        bak = blend_path.with_suffix(".blend.pre_polish_bak")
        aud_bak = audit_json.with_suffix(".json.pre_polish_bak")
        shutil.copy2(blend_path, bak)
        if audit_json.is_file():
            shutil.copy2(audit_json, aud_bak)
        cmd = [
            blender_bin, "--background", "--factory-startup", "-y", "--python-exit-code", "1",
            str(blend_path), "--python", str(pol_script), "--",
            "--audit-json", str(audit_json),
            "--mode", "micro-floor" if is_micro else "full",
            "--max-floor-pen-cm", f"{eff_cm:.2f}",
        ]
        if contacts_json and contacts_json.is_file():
            cmd += ["--contacts-json", str(contacts_json)]
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                stdin=subprocess.DEVNULL, timeout=120, env=worker_env,
            )
            if proc.returncode != 0 or "AUTO_POLISH_APPLIED" not in (proc.stdout or ""):
                shutil.copy2(bak, blend_path)
                bak.unlink(missing_ok=True)
                aud_bak.unlink(missing_ok=True)
                break
            ok, _adt, summ = run_deterministic_audit(
                shot_id, skill_dir, blend_path, audit_json, audit_tier, contacts_json, worker_env
            )
            if ok:
                dt = round(time.time() - t0, 2)
                print(f"[{shot_id}] 0-Token {tag} CLEARED {err0} -> 0 err (pass {_p_idx}) in {dt}s!", flush=True)
                bak.unlink(missing_ok=True)
                aud_bak.unlink(missing_ok=True)
                return True, dt, ""
            try:
                err1 = int(json.loads(audit_json.read_text(encoding="utf-8")).get("error_count", 999))
            except Exception:
                err1 = 999
            if err1 < cur_err:
                print(f"[{shot_id}] 0-Token {tag} pass {_p_idx} reduced errors {cur_err} -> {err1} (kept)", flush=True)
                cur_err = err1
                last_summ = summ
                bak.unlink(missing_ok=True)
                aud_bak.unlink(missing_ok=True)
                continue
            # Roll back BOTH .blend AND audit_report.json so report never shows reverted worse counts!
            shutil.copy2(bak, blend_path)
            if aud_bak.is_file():
                shutil.copy2(aud_bak, audit_json)
            bak.unlink(missing_ok=True)
            aud_bak.unlink(missing_ok=True)
            break
        except Exception as _pe:
            print(f"[{shot_id}] WARN: {tag} pass {_p_idx} error (rolled back): {_pe}", flush=True)
            if bak.is_file():
                shutil.copy2(bak, blend_path)
                bak.unlink(missing_ok=True)
            if aud_bak.is_file():
                shutil.copy2(aud_bak, audit_json)
                aud_bak.unlink(missing_ok=True)
            break
    return False, round(time.time() - t0, 2), last_summ


def format_surgical_audit_feedback(audit_json: Path, fallback_text: str, cuts: list[int], total_frames: int) -> tuple[str, list[int]]:
    """V12.15 Group audit_report.json errors concisely with actionable root-cause hints & representative sample frames."""
    if not audit_json.is_file():
        return fallback_text[:1800], []
    try:
        ar = json.loads(audit_json.read_text(encoding="utf-8"))
        errs = [str(e) for e in (ar.get("errors") or [])]
        err_cnt = int(ar.get("error_count", len(errs)))
    except Exception:
        return fallback_text[:1800], []
    if not errs:
        return fallback_text[:1800], []

    sorted_cuts = sorted({1} | {int(c) for c in (cuts or [1]) if 1 <= int(c) <= max(1, total_frames)})

    def _shot_tag(fr: int) -> str:
        s_idx = 1
        for i, c in enumerate(sorted_cuts):
            if c <= fr:
                s_idx = i + 1
        return f"S{s_idx}"

    sample_fs: list[int] = []
    re_range = re.compile(r":\s*([0-9,\-\s]+)")
    lines_out = [f"共 **{err_cnt}** 项严格红线错误（仅需修复下列条目，勿改动已通过的镜头！）："]
    for idx, e in enumerate(errs[:18], 1):
        hint = ""
        if "前臂." in e and "上臂." in e:
            hint = " → 【根因】肘部折叠过锐，在 `post_motion` 中保持 `|wrist - shoulder| >= 0.40 * scale` 并把 `CTRL_肘_Pole` 微微外展"
        elif "陷地穿模" in e:
            hint = " → 【根因】脚底/小腿低过 `z=0`，在对应镜头抬高 `arm.location.z` 或 `CTRL_脚_IK.z`（保留 +3~5mm 余量）"
        elif "上臂." in e and "躯干" in e:
            hint = " → 【根因】上臂内夹进躯干，把 `CTRL_肘_Pole` 向体侧/前方外推"
        elif "道具非切镜瞬移" in e:
            hint = " → 【根因】非切镜帧单帧跳变 >35cm（且非连续 3 帧刚性同手弧线挥动），改用单条连续曲线或 `bk.attach_prop_to_hand_frames()`"
        elif "道具浮空" in e or "道具静止悬空" in e:
            hint = " → 【根因】手持物与球手缝 >6mm 或静止悬空，用 `bk.attach_prop_to_hand_frames(..., clearance_m=0.0008)` 或落桌"
        elif "head_boundary_snap" in e:
            hint = " → 【根因】切镜边界外或空翻头部相对位移突变，对根/脊柱/头欧拉角做 `make_compatible` + 平滑过渡"
        elif "网格穿模" in e and ("ENV_" in e or "ZB_" in e):
            hint = " → 【根因】人物与布景/道具相交，微调该镜头道具位置或人物路径留出 >=2cm 间隙"
        elif "网格穿模" in e:
            hint = " → 【根因】角色间/自穿模，在对应帧段微调根骨 XY（拉开 3–5cm）或手腕/肘 Pole"
        elif "动作僵死" in e:
            hint = " → 【根因】连续静止超限，加入 C1 轻微呼吸/转头/重心起伏"
        elif "防抽搐" in e:
            hint = " → 【根因】手腕/肘/根骨单帧速度尖峰，平滑该帧与前后 2 帧控制点"
        mr = re_range.search(e)
        stag = ""
        if mr:
            toks = [t.strip() for t in mr.group(1).split(",") if t.strip()]
            first_fs = []
            for tk in toks[:3]:
                if "-" in tk:
                    a, b = tk.split("-", 1)
                    if a.strip().isdigit() and b.strip().isdigit():
                        fa, fb = int(a), int(b)
                        first_fs.append((fa + fb) // 2)
                elif tk.isdigit():
                    first_fs.append(int(tk))
            if first_fs:
                stag = f"[{','.join(sorted({_shot_tag(x) for x in first_fs}))}] "
                for xf in first_fs:
                    if xf not in sample_fs and len(sample_fs) < 12:
                        sample_fs.append(xf)
        lines_out.append(f"{idx}. {stag}{e.strip()}{hint}")
    if len(errs) > 18:
        lines_out.append(f"…（另有 {len(errs) - 18} 项，完整列表见 `{audit_json}`）")
    return "\n".join(lines_out), sorted(sample_fs)


def build_surgical_rework_prompt(
    shot_id: str,
    local_src: Path,
    staging_dir: Path,
    scratch_dir: Path,
    scaffold_path: Path,
    patch_path: Path,
    tier_code: str,
    rework_used: int,
    max_rework_rounds: int,
    repair_feedback: str,
    focus_frames: list[int],
    is_critic_rework: bool,
) -> str:
    """V12.15 Ultra-compact surgical rework prompt (~70% smaller than full initial prompt!).
    Stops the LLM from re-reading docs/rewriting clean shots so rework rounds finish in 2-4 min."""
    cap_kb = 32 if tier_code in ("G3", "G4") else 16
    blend_p = staging_dir / "model_3d" / f"{shot_id}.blend"
    frames_csv = ",".join(str(f) for f in focus_frames[:10])
    prev_cmd = (
        f"python3 $HOME/.gemini/config/skills/blender-white-model-delivery/scripts/fast_preview.py "
        f"--source {local_src} --blend {blend_p} --out-dir {scratch_dir / 'fast_preview_fix'} "
        + (f"--frames \"{frames_csv}\" --scale 40" if frames_csv else "--max-frames 12 --scale 35")
    )
    kind_label = "视觉裁判打回 — 定点画质/构图精修" if is_critic_rework else "严格红线审计未过 — 定点清零快修"
    return (
        f"【V12.15 极速定点返工（第 {rework_used}/{max_rework_rounds} 轮｜{kind_label}｜硬上限 {max_rework_rounds} 轮）】\n"
        f"- **目标：2–4 分钟内精准清零下方缺陷，严禁重读全套参考文档、严禁重写已通过的镜头！**\n"
        f"- 唯一可编辑文件: `{patch_path}`（上限 ≤ `{cap_kb} KB`；**严禁修改只读 `{scaffold_path}` 或新建 `build_*.py`**）\n"
        f"- 完整审计 JSON: `{scratch_dir / 'audit_report.json'}` | 当前 `.blend`: `{blend_p}`\n"
        f"- 环境已自动预设 **`WM_SCAFFOLD_SKIP_SOLVE=1`**（跑一次重建仅 `~8s`；**禁止改设为 `0`，也禁止跑 1080p 渲染/封包！**）\n\n"
        f"### 待修复具体缺陷\n"
        f"{repair_feedback}\n\n"
        f"### 极速 3 步执行（做完立刻退出！）\n"
        f"1. `read_file` `{patch_path}`，**只针对上方列出的具体角色/关节/帧段**做根因 surgical `edit_file`（保留所有已正常部分！）。\n"
        f"2. 运行 `blender -b --factory-startup -y --python-exit-code 1 -P {scaffold_path}`（`~8s` 验证语法与无崩溃）。\n"
        f"3. 运行 `{prev_cmd}`（`~2s`），`read_file` 抽看受影响帧确认没改坏后 **立即退出结束本轮**！\n"
        f"   （退出后外层 Python 会 0-Token 自动跑唯一 1 次完整 `finalize_and_solve_scene()` → 全帧 `step=1 --strict` 审计 → 1080p 渲染封包 → 视觉裁判！）\n"
    )


def _estimate_clip_weight(task: dict) -> tuple[float, str]:
    """Quick (<0.2s) complexity weight for fast-first ordering (G1/G2 short clips finish & stream out first!)."""
    sid = str(task.get("shot_id") or "")
    src = str(task.get("source_video") or "")
    tier_hint = str(task.get("tier") or "").upper()
    tier_bias = {"G1": 0.0, "G2": 1000.0, "G3": 2000.0, "G4": 3000.0}.get(tier_hint[:2], 1500.0)
    p = Path(src) if src else None
    if p is not None and p.is_file():
        try:
            pr = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=nb_frames,duration,width,height",
                    "-of", "json", str(p),
                ],
                capture_output=True, text=True, timeout=5,
            )
            if pr.returncode == 0:
                st = (json.loads(pr.stdout).get("streams") or [{}])[0]
                dur = float(st.get("duration") or 0.0)
                nf = float(st.get("nb_frames") or 0.0) if str(st.get("nb_frames", "")).isdigit() else dur * 24.0
                if nf > 0:
                    return (tier_bias + nf, sid)
        except Exception:
            pass
        return (tier_bias + p.stat().st_size / 1e5, sid)
    return (tier_bias + 500.0, sid)


def run_deterministic_outer_solve(
    shot_id: str,
    scaffold_path: Path,
    scratch_dir: Path,
    blend_path: Path,
    worker_env: dict,
    timeout_s: int = 540,
) -> tuple[bool, float, str]:
    """V12.14 0-Token decoupled full `finalize_and_solve_scene()` outside the LLM agent loop!
    Executes exact read-only `scaffold_build.py` ONCE with WM_SCAFFOLD_SKIP_SOLVE=0 after the agent
    locks framing/acting using fast ~8s SKIP_SOLVE previews (saves 5-10 min of CPU stall inside LLM!)."""
    patch_path = scratch_dir / "director_patch.py"
    marker = scratch_dir / ".blend_solved_patch_sha"
    cur_psha = sha256_file(patch_path) if patch_path.is_file() else "none"
    if (
        marker.is_file()
        and blend_path.is_file()
        and blend_path.stat().st_size > 100_000
        and marker.read_text(encoding="utf-8", errors="ignore").strip() == cur_psha
    ):
        return True, 0.0, ""
    t0 = time.time()
    solve_env = worker_env.copy()
    solve_env["WM_SCAFFOLD_SKIP_SOLVE"] = "0"
    blender_bin = _resolve_blender_bin(solve_env)
    print(f"[{shot_id}] V12.14 0-Token decoupled outer solve starting (timeout={timeout_s}s, LLM slot freed)...", flush=True)
    try:
        proc = subprocess.run(
            [blender_bin, "--background", "--factory-startup", "-y", "--python-exit-code", "1",
             "--python", str(scaffold_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=max(90, int(timeout_s)), env=solve_env,
        )
        dt = round(time.time() - t0, 2)
        if proc.returncode == 0 and blend_path.is_file() and blend_path.stat().st_size > 100_000:
            print(f"[{shot_id}] V12.14 0-Token decoupled outer solve OK in {dt}s ({blend_path.stat().st_size // 1024} KB)", flush=True)
            return True, dt, ""
        err_msg = ((proc.stderr or "")[-1000:] + "\n" + (proc.stdout or "")[-600:]).strip()
        print(f"[{shot_id}] V12.14 0-Token decoupled outer solve FAILED rc={proc.returncode} in {dt}s", flush=True)
        return False, dt, err_msg
    except subprocess.TimeoutExpired:
        dt = round(time.time() - t0, 2)
        msg = f"0-Token outer finalize_and_solve_scene timed out after {timeout_s}s"
        print(f"[{shot_id}] {msg}", flush=True)
        return False, dt, msg


def verify_and_restore_scaffold_readonly(
    shot_id: str,
    scaffold_path: Path,
    orig_copy: Path,
    expected_sha: str,
) -> bool:
    """Returns True if scaffold_build.py remained untouched; restores from orig_copy if tampered."""
    if not expected_sha or not orig_copy.is_file():
        return True
    if scaffold_path.is_file() and sha256_file(scaffold_path) == expected_sha:
        return True
    print(f"[{shot_id}] WARN: READ-ONLY scaffold_build.py was modified/deleted by agent -> auto-restoring original!", flush=True)
    try:
        if scaffold_path.is_file():
            os.chmod(scaffold_path, 0o644)
        shutil.copy2(orig_copy, scaffold_path)
        os.chmod(scaffold_path, 0o444)
    except OSError:
        shutil.copy2(orig_copy, scaffold_path)
    return False


def enforce_patch_mode_integrity(
    shot_id: str,
    scratch_dir: Path,
    scaffold_path: Path,
    orig_copy: Path,
    expected_sha: str,
    tier_code: str,
    worker_env: dict,
    timeout_s: int = 180,
) -> tuple[bool, str]:
    """Enforces V12.12 Read-Only Mocap Base + compact director_patch.py size cap."""
    untouched = verify_and_restore_scaffold_readonly(shot_id, scaffold_path, orig_copy, expected_sha)
    patch_path = scratch_dir / "director_patch.py"
    max_b = 32768 if str(tier_code).upper()[:2] in ("G3", "G4") else 16384
    if patch_path.is_file() and patch_path.stat().st_size > max_b:
        return False, (
            f"director_patch.py 体积 {patch_path.stat().st_size} B 超过 V12.14 硬上限 {max_b} B ({max_b // 1024} KB)！"
            "请精简代码：保留 scaffold_build.py 真动捕 track_spans，用 previs_sets/previs_props 与紧凑关键帧表。"
        )
    rogue_big = [
        p for p in scratch_dir.glob("*.py")
        if p.name not in ("scaffold_build.py", "scaffold_build.orig.py", "director_patch.py")
        and p.stat().st_size > max_b
    ]
    if rogue_big or not untouched:
        # Rebuild deterministically through the verified read-only scaffold + director_patch!
        blender_bin = _resolve_blender_bin(worker_env)
        print(f"[{shot_id}] V12.12 integrity rebuild via READ-ONLY scaffold_build.py (untouched={untouched}, rogue={[p.name for p in rogue_big]})...", flush=True)
        for rp in rogue_big:
            try:
                rp.rename(rp.with_suffix(".py.blocked"))
            except OSError:
                pass
        proc = subprocess.run(
            [blender_bin, "--background", "--factory-startup", "-y", "--python-exit-code", "1", "--python", str(scaffold_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, timeout=max(60, min(timeout_s, 240)), env=worker_env,
        )
        if proc.returncode != 0:
            return False, f"禁止篡改 scaffold_build.py 或绕开底座新建大脚本；通过只读底座重建失败：\n{(proc.stderr or proc.stdout)[-800:]}"
    return True, ""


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
        "640p `fast_preview` 构图/全员入画/手势/朝向目视确认无误后**直接保存 `director_patch.py` + 快速 `.blend` 并退出**（外层 Python 0-Token 自动接管唯一 1 次完整求解、全帧严格审计、1080p 渲染封包与独立视觉裁判！）"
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
            f"- 【V12.12 0-Token 全身真动捕首版工程已出图！（耗时 `{prerun_info.get('elapsed_sec')}s`，可直接看图写精简补丁）】:\n"
            f"  - **只读真动捕底座（SHA-256 锁定，严禁编辑！）**: `{prerun_info.get('scaffold_path')}`\n"
            f"  - **唯一可编辑补丁文件**: `{prerun_info.get('director_patch_path')}`（硬上限 `G1/G2 ≤ 16 KB`，`G3/G4 ≤ 32 KB`）\n"
            f"  - 首版 `.blend`: `{prerun_info.get('blend_path')}` (`{int(prerun_info.get('blend_bytes') or 0) // 1024} KB`)\n"
            f"  - 首版 640p 对比拼图（开局必先 `read_file`！）: `{sheets_str}`\n"
        )
    elif prerun_info and prerun_info.get("blend_ok"):
        prerun_line = (
            f"- 【V12.12 0-Token 真动捕首版 `.blend` 已就绪】: `{prerun_info.get('blend_path')}` (`{int(prerun_info.get('blend_bytes') or 0) // 1024} KB`)，只编辑 `{prerun_info.get('director_patch_path')}`\n"
        )
    step5_line = (
        f"5. **【V12.14 0-Token 解耦求解 + 自动出片 — 禁止在 Agent 内跑重型求解或 1080p 渲染！】**：环境已自动设 `WM_SCAFFOLD_SKIP_SOLVE=1`（`scaffold_build.py` 仅 `~8s`）。只要保存好 `director_patch.py`（≤{'32 KB' if tier_code in ('G3','G4') else '16 KB'}）、跑 `scaffold_build.py`（~8s）与 `fast_preview.py`（~3s）并用 `read_file` 目视确认 640p 构图/全员入画/场景/手势/朝向准确、脚底 `z>=0`，**即可立即退出结束本轮！** 外层 Python 将 0-Token 自动释放并发位并唯一执行 1 次完整 `finalize_and_solve_scene()` → 严格全帧 `step=1 --strict` 审计 → `compose_videos.py` → `export_scene_json.py` → `build_and_check_package.py` → `qa_compare_motion.py` → 独立视觉裁判 `visual_critic_judge.py`！\n"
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
        f"0. **【V12.14 零降质极速架构：只读真动捕底座 + `director_patch.py` + 外层 0-Token 解耦求解！】**：\n"
        f"   - `{scratch_dir / 'scaffold_build.py'}` **已 SHA-256 只读锁定**（驱动 GVHMR 钉地步态 + SMPL-24/RTMW3D-X 全身 3D 脊柱/头/双臂 IK + VGGT 相机 + MoGe-2 彩色场景），**严禁修改它或绕开它新建 `build_scene.py` 大脚本**。\n"
        f"   - **只编辑 `{scratch_dir / 'director_patch.py'}`**（硬上限 **`{'32 KB (~750 行)' if tier_code in ('G3','G4') else '16 KB (~380 行)'}`**），把精力 100% 放在导演级画面还原（场景细节/道具/全员入画绝不丢人/精准手势交互/朝向眼神/`contacts.json`）。\n"
        f"   - **【极速解耦求解 — 禁止在 Agent 内空等 5 分钟重求解！】**：你的环境已自动预设 **`WM_SCAFFOLD_SKIP_SOLVE=1`**，运行 `blender -b --factory-startup -y --python-exit-code 1 -P {scratch_dir / 'scaffold_build.py'}` 仅需 **`~8 秒`**！请用 `8s` 重建 + `fast_preview.py`（`3s`）目视调准构图、站位、入画、动作与 `contacts.json`（**务必保证角色脚底 `z>=0`、双人躯干不严重重叠、勿覆写 `WM_SCAFFOLD_SKIP_SOLVE=0`**），**确认 640p 预览满意后直接退出本轮！** 外层 Python 将 0-Token 自动释放并发位并唯一执行 1 次完整 `finalize_and_solve_scene()` → 严格全帧 `step=1 --strict` 审计 → 1080p 渲染封包 → 独立视觉裁判！（无任何自动篡改动作的脚本！）\n"
        f"1. **默认 V12 曲面哑光球手人偶与高对比色卡**：`create_blockman(..., silhouette='volumetric_v12', with_hands=True, hand_style='ball', use_arm_ik=True)`（26 骨骼流畅腰胸收腰 + 肌肉饱满胶囊四肢 + 贴合曲面纯白胸贴 + 球手），胸贴眼片纯白、身前道具明黄（`PROP_FRONT_YELLOW`）、全员五色；**多人场景中持明黄杯/碗/道具的主角避开 `ROLE_YELLOW`（优先蓝/红/绿/紫，确保手与黄道具高对比分离！）**、**彩色精细 3D 背景（严禁黑白灰盒！）**、0 空集合。\n"
        f"2. **V12.8 黄金动捕 + 零空气缝抓握 + 掌窝承托 + 真挽臂 + 反晃动**：直接复用上方 V12.5 预处理产出的 `mocap_raw.json`（仅当预处理动捕失败时才手动跑 `mocap_extract.py --device cuda --mocap-backend auto --depth-backend auto --reid auto`，商用任务改传 `--mocap-backend rtmw3d`）。\n"
        f"   - **Guard K1+K2 硬红线（严禁 >6.0mm 空气缝与静止悬空！）**：运动手持物距最近球手表面必须 **`≤ 6.0 mm`**；**静止/慢速手持物**也必须要么在手中（`≤ 6.0 mm`）、要么底面落于桌/地面（`≤ 2.5 cm`），严禁半空悬浮！\n"
        f"   - 随手携带必调 `bk.attach_prop_to_hand_frames(..., clearance_m=0.0008)`；**软体/不规则手持物（折叠衣物/布/袋/脆饼/面包）**先调 `bk.carve_palm_cradle()` 在底面雕刻凹形球面掌窝（`~1.2mm` 均匀包裹、360° 零空气缝、0 穿模）；\n"
        f"   - 桌取/举口喝茶/放回必调 `bk.bind_prop_to_ball_hand_curve(..., clearance_m=0.0008, cap_approach_z=True, lock_approach_retreat=True)`（默认低弧防上弹并自动锁定接近/持物/撤离全段；**V12.9 Guard L 硬红线：禁止盲猜嘴部坐标！饮用杯沿必用 `bk.get_head_landmarks_world(arm)['mouth_world']` 精准对准眼片下方嘴唇，严禁低于嘴 `>7.5cm` 胸口假喝或杯口中心高于眼片 `>0.8cm`（贴脸侧 `>0.2cm`）挡眼；关键取/端/放拍必用 `bk.unproject_uv_to_world(cam, u, v, depth_plane_y=...)` 按原片 2D 网格坐标反投影锁定！**）；\n"
        f"   - 双人挽臂必调 `bk.apply_high_crossed_arm_hook(...)`（高位交叉臂钩，且镜头勿将挽臂裁出底边）；\n"
        f"   - **Guard J3 反手风琴晃动 + 群演密度**：严禁把带噪 2D 框高直接映射为角色根骨 `Y` 深度（同镜 ≥3 次往复折返直接硬拦！）；原片有宴会/散场人群穿行时必布 **`≥ 8–10` 名错峰路人**沿正确前后纵深（`-Y/+Y`）掠肩走过，调用 `finalize_and_solve_scene()` 时建议传 `active_prefixes=[主角列表]` 避免对纯背景群演空耗求解时间；固定/缓推镜零反向（`camera_sign_flips == 0`），切镜首尾内帧零抽搐（Guard J1），头部单帧零瞬转 ≤18°/f（Guard J2）；\n"
        f"   - **真实斜躺/卧姿**：若原片人物斜躺于床榻，须**沿床面长度方向横向/斜向平躺**并由支撑肘撑于抱枕上（`orbit-3d` 四视角必检），严禁垂直床沿像跳水板趴着或直立人偶侧歪 50°！\n"
        f"3. 先 `fast_preview.py --source {staging_dir / 'target' / 'original.mp4'} --blend {staging_dir / 'model_3d' / f'{shot_id}.blend'} --out-dir {scratch_dir / 'fast_preview'} --cuts \"{cuts_csv}\" --max-frames {prev_frames} --scale 40{prev_cu_flag}` 极速核验并清零问题。\n"
        f"4. **外层严格硬门禁（Agent 内默认跳过重求解）**：退出后外层 Python 会 0-Token 跑唯一 1 次完整 `finalize_and_solve_scene()` + `audit_blend_redlines.py --step 1 --strict --tier {audit_tier} [--contacts-json ...]`（全红线 `0` 放宽，**无任何自动改动作脚本**）；仅当 `--no-auto-pack` 手动模式时才在 Agent 内跑全帧审计。\n"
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
    batch_deadline_ts: float = 0.0,
    enable_auto_polish: bool = False,
    solve_semaphore: threading.Semaphore | None = None,
    enable_micro_floor_pin: bool = True,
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
        "solve_wait_s": 0.0,
        "auto_solve_s": 0.0,
        "auto_audit_s": 0.0,
        "micro_floor_pin_s": 0.0,
        "auto_polish_s": 0.0,
        "auto_render_pack_s": 0.0,
        "verify_qa_s": 0.0,
        "critic_s": 0.0,
        "upload_s": 0.0,
    }
    cached_v125 = None
    prerun_info = None
    scaffold_expected_sha = ""
    last_err = ""
    repair_feedback = ""
    repair_focus_frames: list[int] = []
    repair_is_critic = False
    prev_critic_json_path = ""
    eff_critic_eng = (critic_engine or engine).strip().lower()
    # V12.13 HARD CIRCUIT BREAKER (Single Coherent Session — NO 600s mid-work kill + amnesia restart!):
    #   - Default 1 initial build + AT MOST 1 post-render visual rework round (MAX 2 renders!)
    #   - Coherent per-attempt timeout (G1: 8m, G2: 11m, G3: 15m, G4: 18m; NO 1.5x bloat!)
    #   - `max_crash_retries = 0` on timeout (never wastes a fresh zero-memory 10m restart after timeout!)
    #   - Global --max-batch-minutes deadline enforces immediate stop + full timing telemetry!
    max_rework_rounds = 1 if critic_rounds < 0 else min(2, max(0, critic_rounds))
    max_crash_retries = 0 if max_retries <= 0 else min(1, max_retries)
    rework_used = 0
    crash_used = 0
    attempt = 0

    def _rem_sec(default_s: int, reserve_s: int = 30) -> int:
        if batch_deadline_ts <= 0:
            return default_s
        return int(batch_deadline_ts - time.time() - reserve_s)

    def _deadline_stop(phase: str) -> dict:
        timings_sec["total_s"] = round(time.time() - t0, 2)
        q_dest = ""
        try:
            q_dest = stream_upload_quarantine(
                delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
            )
        except Exception:
            pass
        msg = f"BATCH_DEADLINE_STOPPED during phase={phase} (elapsed={timings_sec['total_s']}s)"
        print(f"[{shot_id}] {msg}", flush=True)
        return {
            "shot_id": shot_id,
            "status": "BATCH_DEADLINE_STOPPED",
            "stopped_phase": phase,
            "engine": engine,
            "attempts": attempt,
            "rework_rounds_used": rework_used,
            "quarantine_path": q_dest,
            "elapsed_sec": timings_sec["total_s"],
            "timings_sec": timings_sec,
            "error": msg,
        }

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
        if batch_deadline_ts > 0 and _rem_sec(60, reserve_s=45) < 45:
            return _deadline_stop(f"before_attempt_{attempt}")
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
            tier_timeout_sec = {"G1": 480, "G2": 660, "G3": 900, "G4": 1080}.get(tier_code, 660)
            vspec = ctx.get("video_spec") or {}
            if batch_deadline_ts > 0:
                _left = _rem_sec(tier_timeout_sec, reserve_s=90)
                if _left < 60:
                    return _deadline_stop(f"before_llm_attempt_{attempt}")
                tier_timeout_sec = min(tier_timeout_sec, _left)
            critic_min_score = 80 if tier_code in ("G1", "G2") else 85

            # Generate 0-token READ-ONLY V12.12 scaffold_build.py + compact director_patch.py template
            scaffold_path = scratch_dir / "scaffold_build.py"
            scaffold_orig = scratch_dir / "scaffold_build.orig.py"
            patch_path = scratch_dir / "director_patch.py"
            scaffold_script = skill_dir / "scripts" / "scaffold_v125_shot.py"
            if scaffold_script.is_file() and (attempt == 1 or not scaffold_path.is_file()):
                try:
                    if scaffold_path.is_file():
                        try:
                            os.chmod(scaffold_path, 0o644)
                        except OSError:
                            pass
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
                    if scaffold_path.is_file():
                        shutil.copy2(scaffold_path, scaffold_orig)
                        scaffold_expected_sha = sha256_file(scaffold_path)
                        try:
                            os.chmod(scaffold_path, 0o444)
                        except OSError:
                            pass
                except Exception as _sc_err:
                    print(f"[{shot_id}] WARN: scaffold_v125_shot.py failed (non-fatal): {_sc_err}", flush=True)

            # V12.12 0-Token initial full-body mocap scaffold build + first 640p fast_preview on fresh attempt #1!
            _blend_main = staging_dir / "model_3d" / f"{shot_id}.blend"
            _existing_agent_py = [
                p.name for p in scratch_dir.glob("*.py")
                if p.name not in ("scaffold_build.py", "scaffold_build.orig.py", "director_patch.py") and p.stat().st_size > 2000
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

            _use_surgical = bool(repair_feedback and auto_pack and patch_path.is_file() and scaffold_path.is_file())
            if _use_surgical:
                tier_timeout_sec = min(tier_timeout_sec, 600 if repair_is_critic else 420)
                prompt = build_surgical_rework_prompt(
                    shot_id, local_src, staging_dir, scratch_dir, scaffold_path, patch_path,
                    tier_code, rework_used, max_rework_rounds, repair_feedback,
                    repair_focus_frames, repair_is_critic,
                )
            else:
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
                        f"\n\n【V12.12 0-Token 真动捕首版 + 640p 对比图已预跑就绪（开局直接看图写精简补丁！）】\n"
                        f"- 请第一步同时 `read_file`: `SKILL_CLOUD_CHEATSHEET.md`、`ref_grid_12f.png`、`{prerun_info['preview_sheets'][0]}` 与 `{patch_path}`。\n"
                        f"- **只编辑 `{patch_path}`（严禁修改只读底座 `scaffold_build.py` 或新建 `build_scene.py`！）**，改完执行 `blender -b --factory-startup -y --python-exit-code 1 -P {scaffold_path}`！\n"
                    )
                elif scaffold_path.is_file():
                    prompt += (
                        f"\n\n【V12.12 只读真动捕底座 + `director_patch.py` 已就绪】\n"
                        f"- 只读底座: `{scaffold_path}`（已预接 GVHMR/RTMW3D-X 全身 3D 动捕、VGGT 相机、MoGe-2 彩色底景、求解前 XY 防重叠推开）。\n"
                        f"- **只编辑 `{patch_path}`** 并执行 `blender -b --factory-startup -y --python-exit-code 1 -P {scaffold_path}`！\n"
                    )
            elif not _use_surgical:
                _rew_tail = (
                    "修改 `director_patch.py` 后跑 `~8s` `scaffold_build.py`（保持 `WM_SCAFFOLD_SKIP_SOLVE=1`）与 `fast_preview.py` 目视确认后立即退出（外层 Python 0-Token 自动跑唯一 1 次完整求解 + 全帧严格审计 + 1080p 重渲封包）"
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
            _xp_llm = (
                _CrossProcessSlotLock("wm_llm_slot", int(os.environ.get("WM_POD_LLM_SLOTS", "0")), shot_id)
                if int(os.environ.get("WM_POD_LLM_SLOTS", "0") or "0") > 0
                else nullcontext()
            )
            timed_out_exc = None
            with _sem_ctx, _xp_llm:
                timings_sec["llm_wait_s"] = round(timings_sec["llm_wait_s"] + (time.time() - _t_wait), 2)
                attempt_start_ts = time.time()
                print(
                    f"[{shot_id}] Starting attempt #{attempt} (tier={tier_code}, rework={rework_used}/{max_rework_rounds}, "
                    f"timeout={tier_timeout_sec}s, engine={engine}, auto_pack={auto_pack})...",
                    flush=True,
                )
                agent_env = worker_env.copy()
                if auto_pack and scaffold_path.is_file():
                    # V12.14: Agent iterates in ~8s SKIP_SOLVE preview mode; outer Python runs full
                    # finalize_and_solve_scene() EXACTLY ONCE with 0 LLM tokens after agent exits!
                    agent_env["WM_SCAFFOLD_SKIP_SOLVE"] = "1"
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(shot_ws),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=tier_timeout_sec,
                        env=agent_env,
                    )
                    log_file.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
                    if proc.returncode != 0:
                        raise RuntimeError(f"{engine} exited with code {proc.returncode}: {proc.stderr[-600:]}")
                except subprocess.TimeoutExpired as _te:
                    timed_out_exc = _te
                    try:
                        _to_out = _te.stdout if isinstance(_te.stdout, str) else ((_te.stdout or b"").decode("utf-8", errors="replace"))
                        _to_err = _te.stderr if isinstance(_te.stderr, str) else ((_te.stderr or b"").decode("utf-8", errors="replace"))
                        log_file.write_text(_to_out + f"\n--- TIMEOUT AFTER {tier_timeout_sec}s STDERR ---\n" + _to_err, encoding="utf-8")
                    except OSError:
                        pass
                finally:
                    timings_sec["llm_total_s"] = round(timings_sec["llm_total_s"] + (time.time() - attempt_start_ts), 2)

            # LLM slot is now RELEASED! Enforce V12.12 read-only scaffold + compact director_patch.py!
            if scaffold_expected_sha and scaffold_orig.is_file():
                _int_ok, _int_msg = enforce_patch_mode_integrity(
                    shot_id, scratch_dir, scaffold_path, scaffold_orig,
                    scaffold_expected_sha, tier_code, worker_env,
                    timeout_s=max(90, _rem_sec(180, reserve_s=40)),
                )
                if not _int_ok:
                    repair_feedback = _int_msg
                    last_err = _int_msg
                    if rework_used < max_rework_rounds and (batch_deadline_ts <= 0 or _rem_sec(120, reserve_s=60) >= 90):
                        rework_used += 1
                        print(f"[{shot_id}] V12.12 patch-mode gate rejected -> rework {rework_used}/{max_rework_rounds}: {_int_msg[:180]}", flush=True)
                        continue
                    raise RuntimeError(_int_msg)

            # V12.14 / V12.15: 0-Token decoupled outer solve (LLM slot freed + solve_semaphore prevents CPU thrashing!).
            _patch_fresh = patch_path.is_file() and patch_path.stat().st_mtime >= attempt_start_ts - 0.5
            _blend_fresh = _blend_main.is_file() and _blend_main.stat().st_size > 100_000 and _blend_main.stat().st_mtime >= attempt_start_ts - 0.5
            if auto_pack and scaffold_path.is_file() and (_patch_fresh or _blend_fresh):
                _t_sw = time.time()
                _ssem_ctx = solve_semaphore if solve_semaphore is not None else nullcontext()
                _xp_slv_n = int(os.environ.get("WM_POD_SOLVE_SLOTS", os.environ.get("WM_SOLVE_CONCURRENCY", "2")) or "2")
                _xp_slv = _CrossProcessSlotLock("wm_outer_solve", _xp_slv_n, shot_id)
                with _ssem_ctx, _xp_slv:
                    timings_sec["solve_wait_s"] = round(timings_sec["solve_wait_s"] + (time.time() - _t_sw), 2)
                    _solve_tmo = min(540, max(120, _rem_sec(540, reserve_s=90))) if batch_deadline_ts > 0 else 540
                    if batch_deadline_ts > 0 and _rem_sec(180, reserve_s=75) < 90:
                        return _deadline_stop(f"before_outer_solve_attempt_{attempt}")
                    _slv_ok, _slv_dt, _slv_err = run_deterministic_outer_solve(
                        shot_id, scaffold_path, scratch_dir, _blend_main, worker_env, timeout_s=_solve_tmo,
                    )
                timings_sec["auto_solve_s"] = round(timings_sec["auto_solve_s"] + _slv_dt, 2)
                if not _slv_ok:
                    if timed_out_exc is None and rework_used < max_rework_rounds and (batch_deadline_ts <= 0 or _rem_sec(180, reserve_s=90) >= 120):
                        rework_used += 1
                        repair_feedback = f"外层完整求解 `scaffold_build.py` 执行失败，请修复 `director_patch.py`：\n{_slv_err[:1500]}"
                        repair_focus_frames = []
                        repair_is_critic = False
                        print(f"[{shot_id}] Outer solve failed -> rework {rework_used}/{max_rework_rounds}", flush=True)
                        continue
                    if batch_deadline_ts > 0 and _rem_sec(120, reserve_s=60) < 90:
                        return _deadline_stop(f"outer_solve_attempt_{attempt}")
                    raise RuntimeError(f"Decoupled outer solve failed: {_slv_err[:400]}")

            # All post-agent audit / 1080p render / export / pack / QA run 0-Token!
            # (V12.14: auto_polish_residuals is OFF by default — zero automatic motion tampering!)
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
                # Rescue fresh .blend even on timeout if agent saved/updated it during this attempt!
                if not _ok_aud and auto_pack and _blend_main.is_file() and _blend_main.stat().st_size > 100_000 and _blend_main.stat().st_mtime >= attempt_start_ts - 0.5:
                    print(f"[{shot_id}] Running 0-Token deterministic full audit ({_why_aud})...", flush=True)
                    _aud_pass, _aud_dt, _aud_err = run_deterministic_audit(
                        shot_id, skill_dir, _blend_main, _audit_json, audit_tier,
                        _contacts_cand if _contacts_cand.is_file() else None, worker_env,
                    )
                    timings_sec["auto_audit_s"] = round(timings_sec["auto_audit_s"] + _aud_dt, 2)
                    if _aud_pass:
                        _ok_aud = True
                    else:
                        _pol_ok, _pol_err = False, ""
                        if enable_micro_floor_pin and not enable_auto_polish:
                            _mf_ok, _mf_dt, _mf_err = run_zero_token_residual_polish(
                                shot_id, skill_dir, _blend_main, _audit_json, audit_tier,
                                _contacts_cand if _contacts_cand.is_file() else None, worker_env,
                                mode="micro-floor", max_floor_pen_cm=2.0,
                            )
                            timings_sec["micro_floor_pin_s"] = round(timings_sec["micro_floor_pin_s"] + _mf_dt, 2)
                            if _mf_ok:
                                _pol_ok = True
                            elif _mf_err:
                                _pol_err = _mf_err
                        if not _pol_ok and enable_auto_polish:
                            _pol_ok, _pol_dt, _pol_err = run_zero_token_residual_polish(
                                shot_id, skill_dir, _blend_main, _audit_json, audit_tier,
                                _contacts_cand if _contacts_cand.is_file() else None, worker_env,
                                mode="full",
                            )
                            timings_sec["auto_polish_s"] = round(timings_sec["auto_polish_s"] + _pol_dt, 2)
                        if _pol_ok:
                            _ok_aud = True
                        elif timed_out_exc is None:
                            _final_err = _pol_err or _aud_err
                            _surg_txt, _surg_fs = format_surgical_audit_feedback(
                                _audit_json, _final_err, cuts_list, int(vspec.get("frames") or 400),
                            )
                            repair_feedback = _surg_txt
                            repair_focus_frames = _surg_fs
                            repair_is_critic = False
                            last_err = f"Post-agent deterministic audit failed: {_final_err[:400]}"
                            if rework_used < max_rework_rounds and (batch_deadline_ts <= 0 or _rem_sec(180, reserve_s=90) >= 120):
                                rework_used += 1
                                print(f"[{shot_id}] Deterministic audit rejected -> surgical rework {rework_used}/{max_rework_rounds} (focus_frames={_surg_fs[:8]})!", flush=True)
                                continue
                            if batch_deadline_ts > 0 and _rem_sec(120, reserve_s=60) < 90:
                                return _deadline_stop(f"after_audit_attempt_{attempt}")
                            raise RuntimeError(last_err)
                if not _ok_aud and timed_out_exc is not None and batch_deadline_ts > 0 and _rem_sec(60, reserve_s=60) < 60:
                    return _deadline_stop(f"llm_timeout_attempt_{attempt}")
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
            _def_cr_tmo = "720" if "xhigh" in str(critic_model or model_override or "").lower() else "300"
            _critic_outer_tmo = max(150, int(os.environ.get("WM_CRITIC_TIMEOUT", _def_cr_tmo)))
            if batch_deadline_ts > 0:
                _left_c = _rem_sec(_critic_outer_tmo, reserve_s=30)
                if _left_c < 90:
                    # Preserve verified 0-err V1.1 trio instead of losing work at batch cutoff!
                    q_dest = stream_upload_quarantine(
                        delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
                    )
                    timings_sec["total_s"] = round(time.time() - t0, 2)
                    verified["status"] = "NEEDS_HUMAN_REVIEW_BATCH_DEADLINE"
                    verified["quarantine_path"] = q_dest
                    verified["elapsed_sec"] = timings_sec["total_s"]
                    verified["timings_sec"] = timings_sec
                    verified["error"] = "Batch deadline reached after 0-err V1.1 trio packed (skipped critic)"
                    return verified
                _critic_outer_tmo = min(_critic_outer_tmo, _left_c)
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
                repair_focus_frames = []
                repair_is_critic = True
                last_err = f"Post-Render Visual Check REJECTED (rework {rework_used}/{max_rework_rounds}): {v_txt[:400]}"
                if rework_used < max_rework_rounds and (batch_deadline_ts <= 0 or _rem_sec(180, reserve_s=90) >= 120):
                    rework_used += 1
                    print(f"[{shot_id}] Post-Render Check FOUND ISSUES -> triggering targeted rework {rework_used}/{max_rework_rounds}!", flush=True)
                    continue
                # HARD CIRCUIT BREAKER HIT: Quarantine cleanly instead of looping forever!
                q_dest = stream_upload_quarantine(
                    delivery_dir, scratch_dir, batch_out_root / "quarantine" / shot_id, shot_id, rclone_dest
                )
                print(f"[{shot_id}] CIRCUIT BREAKER TRIPPED after {max_rework_rounds} rework rounds -> QUARANTINED to {q_dest} (batch continues uninterrupted!)", flush=True)
                timings_sec["total_s"] = round(time.time() - t0, 2)
                _q_verd = json.loads(verdict_out.read_text(encoding="utf-8")) if verdict_out.is_file() else {}
                _fps_v = float(vspec.get("fps") or 24.0) / max(1.0, float(vspec.get("fps_base") or 1.0))
                _dur_v = round(float(vspec.get("frames") or 0) / max(1.0, _fps_v), 2)
                return {
                    "shot_id": shot_id,
                    "status": "QUARANTINED_NEEDS_HUMAN",
                    "engine": engine,
                    "critic_engine": eff_critic_eng,
                    "tier": tier_prof.get("tier", tier_code),
                    "video_duration_sec": _dur_v,
                    "video_frames": int(vspec.get("frames") or 0),
                    "critic_score": extract_critic_score(_q_verd),
                    "critic_verdict": _q_verd,
                    "attempts": attempt,
                    "rework_rounds_used": rework_used,
                    "quarantine_path": q_dest,
                    "elapsed_sec": timings_sec["total_s"],
                    "timings_sec": timings_sec,
                    "rate_limited": is_rate_limit_error(last_err),
                    "error": last_err,
                }
            verified["critic_verdict"] = json.loads(verdict_out.read_text(encoding="utf-8")) if verdict_out.is_file() else {"verdict": "PASS"}
            verified["critic_score"] = extract_critic_score(verified["critic_verdict"])
            _fps_v = float(vspec.get("fps") or 24.0) / max(1.0, float(vspec.get("fps_base") or 1.0))
            verified["video_duration_sec"] = round(float(vspec.get("frames") or 0) / max(1.0, _fps_v), 2)
            verified["video_frames"] = int(vspec.get("frames") or 0)

            timings_sec["total_s"] = round(time.time() - t0, 2)
            verified["qa_meta_path"] = export_and_upload_qa_meta(
                scratch_dir,
                batch_out_root / "qa_meta" / shot_id,
                shot_id,
                rclone_dest,
                {
                    "shot_id": shot_id,
                    "movie_title": task.get("movie_title", shot_id.rsplit("-", 1)[0]),
                    "status": "SUCCESS",
                    "tier": verified.get("tier", tier_code),
                    "engine": engine,
                    "model": model_override,
                    "critic_score": verified["critic_score"],
                    "critic_verdict": verified["critic_verdict"],
                    "video_duration_sec": verified["video_duration_sec"],
                    "video_frames": verified["video_frames"],
                    "width": int(vspec.get("width") or 0),
                    "height": int(vspec.get("height") or 0),
                    "rework_rounds_used": rework_used,
                    "timings_sec": timings_sec,
                    "zip_name": verified.get("zip_name", f"{shot_id}.zip"),
                    "zip_bytes": verified.get("zip_bytes", 0),
                    "zip_sha256": verified.get("zip_sha256", ""),
                },
            )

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
            verified["rate_limited"] = False
            print(
                f"[{shot_id}] PASS (Builder={engine}, Critic={eff_critic_eng}, reworks={rework_used}, "
                f"auto_pack={_auto_packed}, prerun={verified['scaffold_prerun_ok']}) in {verified['elapsed_sec']}s "
                f"[pre={timings_sec['prepass_s']}s scaf={timings_sec['scaffold_prerun_s']}s llm={timings_sec['llm_total_s']}s "
                f"slv={timings_sec['auto_solve_s']}s aud={timings_sec['auto_audit_s']}s rp={timings_sec['auto_render_pack_s']}s "
                f"qa={timings_sec['verify_qa_s']}s crit={timings_sec['critic_s']}s] "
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
            # V12.13: NEVER launch an amnesiac second full session after a subprocess TimeoutExpired!
            # Only allow 1 fast crash retry for genuine early crashes (e.g. transient proxy drop < 60s).
            _is_timeout = isinstance(exc, subprocess.TimeoutExpired)
            if (not _is_timeout) and crash_used < max_crash_retries and (batch_deadline_ts <= 0 or _rem_sec(180, reserve_s=90) >= 120):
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
                "rate_limited": is_rate_limit_error(last_err),
                "error": last_err,
            }


def main():
    ap = argparse.ArgumentParser(description="Run concurrent Tri-Engine (agy/claude/codex) white-model pool on cloud GPU")
    ap.add_argument("--manifest-json", required=True, help="JSON list of {shot_id, source_video, movie_title?, repair?}")
    ap.add_argument("--workspace-root", default="/data/workspaces", help="Per-shot isolated scratch root")
    ap.add_argument("--batch-out-root", default="/data/batch_output", help="Output batch root containing data/{id}/v1/")
    ap.add_argument("--concurrency", type=int, default=6, help="Max concurrent subagents on this machine (recommended: 6)")
    ap.add_argument("--max-retries", type=int, default=0, help="V12.13: non-timeout transient crash retries (default 0; timeouts NEVER trigger zero-memory restarts!)")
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
    ap.add_argument("--critic-rounds", type=int, default=-1, help="V12.12 MANDATORY Post-Render Visual Inspection + hard-capped rework rounds (-1 = default 1 rework / max 2 renders total, then auto-quarantine)")
    ap.add_argument("--max-batch-minutes", type=float, default=0.0, help="Hard wall-clock batch deadline in minutes (0 = unlimited). Cleanly stops remaining work, preserves finished trios, and emits exact phase timings!")
    ap.add_argument("--critic-engine", default="", choices=["", "agy", "claude", "codex"], help="Optional cross-engine visual critic (e.g. Builder=agy, Critic=claude!)")
    ap.add_argument("--critic-model", default="", help="Optional critic model override")
    ap.add_argument("--license-mode", choices=["noncommercial", "commercial"], default=os.environ.get("WM_LICENSE_MODE", "noncommercial"), help="noncommercial: GVHMR+VGGT-1B; commercial: RTMW3D-X+blender-json")
    ap.add_argument("--no-auto-pack", action="store_true", help="Disable V12.10 decoupled 0-token post-audit render/export/pack (legacy agent-run mode)")
    ap.add_argument("--no-scaffold-prerun", action="store_true", help="Disable 0-token initial scaffold build + 640p fast_preview before attempt #1")
    ap.add_argument("--no-micro-floor-pin", action="store_true", help="Disable V12.15 safe <=2.0cm foot/ankle C1 floor lift (ON by default; zero arm/pose tampering)")
    ap.add_argument("--enable-auto-polish", action="store_true", help="Opt-in full 0-token post-audit residual polisher (OFF by default; only safe <=2cm micro-floor-pin runs by default)")
    ap.add_argument("--llm-concurrency", type=int, default=int(os.environ.get("WM_LLM_CONCURRENCY", "0")), help="Max simultaneous active LLM sessions (0 = match --concurrency; e.g. --concurrency 8 --llm-concurrency 5 overlaps render/prepass with LLM!)")
    ap.add_argument("--solve-concurrency", type=int, default=int(os.environ.get("WM_SOLVE_CONCURRENCY", "2")), help="V12.15 max simultaneous CPU outer finalize_and_solve_scene() jobs (default 2, prevents vCPU thrashing!)")
    ap.add_argument("--no-sort-fast-first", action="store_true", help="Keep original manifest order instead of dispatching short/fast clips first")
    ap.add_argument("--progress-jsonl", default="", help="Optional JSONL file updated immediately as each shot completes (default: <batch-out-root>/worker_progress.jsonl)")
    ap.add_argument("--report-out", default="/data/batch_output/worker_report.json", help="Summary report JSON path")
    args = ap.parse_args()
    auto_pack_enabled = not args.no_auto_pack
    scaffold_prerun_enabled = not args.no_scaffold_prerun
    micro_floor_pin_enabled = not args.no_micro_floor_pin
    llm_limit = args.llm_concurrency if args.llm_concurrency > 0 else max(1, min(args.concurrency, 10))
    llm_sem = threading.Semaphore(llm_limit)
    solve_limit = args.solve_concurrency if args.solve_concurrency > 0 else max(1, min(2, (os.cpu_count() or 8) // 4))
    solve_sem = threading.Semaphore(solve_limit)

    tasks = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
    if not args.no_sort_fast_first and len(tasks) > 1:
        tasks = sorted(tasks, key=_estimate_clip_weight)
        print(f"=== Fast-first dispatch order: {[t['shot_id'] for t in tasks]} ===", flush=True)
    ws_root = Path(args.workspace_root).resolve()
    out_root = Path(args.batch_out_root).resolve()
    ws_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    prog_path = Path(args.progress_jsonl).resolve() if args.progress_jsonl.strip() else (out_root / "worker_progress.jsonl")
    prog_path.parent.mkdir(parents=True, exist_ok=True)
    prog_path.write_text("", encoding="utf-8")
    prog_lock = threading.Lock()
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
        f"concurrency={args.concurrency} | llm_slots={llm_limit} | solve_slots={solve_limit} | "
        f"auto_pack={auto_pack_enabled} | micro_floor_pin={micro_floor_pin_enabled} | scaffold_prerun={scaffold_prerun_enabled} ===",
        flush=True,
    )
    t_start = time.time()
    batch_deadline_ts = (t_start + float(args.max_batch_minutes) * 60.0) if float(args.max_batch_minutes or 0) > 0 else 0.0
    if batch_deadline_ts > 0:
        print(f"=== HARD BATCH DEADLINE ARMED: {args.max_batch_minutes:.1f} min ===", flush=True)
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
                batch_deadline_ts,
                bool(args.enable_auto_polish),
                solve_sem,
                micro_floor_pin_enabled,
            )
            fut_map[fut] = task["shot_id"]

        for fut in as_completed(fut_map):
            res = fut.result()
            results.append(res)
            with prog_lock:
                with prog_path.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps(res, ensure_ascii=False) + "\n")
                    pf.flush()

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
