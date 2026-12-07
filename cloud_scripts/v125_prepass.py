#!/usr/bin/env python3
"""
v125_prepass.py -- V12.5 deterministic 0-token perception pre-pass (RTX 4090 or any machine).

Runs the whole V12.5 perception stack once per clip, BEFORE any agent writes build code, so the agent
starts from measured data instead of guessing:

  1. mocap_extract.py        -> mocap_raw.json + person_boxes.json
                                (BoT-SORT/OSNet Re-ID + GVHMR world mocap (foot contacts, betas) / RTMW3D-X
                                 + MoGe-2 metric lens / ground plane)
  2. blender_camera_track.py -> camera_track.json        (Blender feature-point solve; also the VGGT fallback)
  3. camera_solver_v12.py    -> camera_track_v12.json    (VGGT on CUDA, else blender-json; 3-tier STATIC /
                                PAN_TILT / DOLLY_HANDHELD filter, camera_sign_flips == 0, hard cuts kept)
  4. scene_extract_v12.py    -> scene_v12/scene_bundle_v12.json (natural palette, MoGe-2 ground/wall/slope
                                planes + horizon, low-poly terrain grid, sun/colour-temperature estimate,
                                YOLO-World auto-layout of cars/trees/furniture/lamps/pillars...)
  5. body_mapping_v12        -> body_params.json         (create_blockman scale/proportion/garment/sleeve/hair
                                per track from SMPL betas + 2D proportions)

Writes <work-dir>/v125_prepass.json: per step {status, rc, sec, outputs, log_tail} + a compact summary.
Zero silent fallbacks: every step's backend choice / failure is in the JSON and printed.
Exit code 0 = all steps OK, 2 = at least one step FAILED (the JSON names it; the build must handle it).

Usage:
  python v125_prepass.py --video clip.mp4 --work-dir <dir> [--cuts 1,121,240] [--device cuda]
         [--license-mode noncommercial|commercial] [--blender blender] [--context motorcycle] [--force]
  --license-mode commercial => mocap rtmw3d (no GVHMR/SMPL) + camera backend blender-json (no VGGT-1B NC weights).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "wm_v125_prepass_v1"


def _tail(text: str, n: int = 25) -> list[str]:
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return lines[-n:]


def _run(name: str, cmd: list[str], outputs: list[Path], timeout: int, env: dict, log_dir: Path) -> dict:
    t0 = time.time()
    print(f"[v125_prepass] >>> {name}: {' '.join(str(c) for c in cmd)}", flush=True)
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, env=env)
        rc, out = p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc, out = -9, f"TIMEOUT after {timeout}s\n{(e.stdout or '')}\n{(e.stderr or '')}"
    (log_dir / f"{name}.log").write_text(out, encoding="utf-8")
    missing = [str(o) for o in outputs if not o.exists()]
    ok = rc == 0 and not missing
    rec = {"status": "OK" if ok else "FAILED", "rc": rc, "sec": round(time.time() - t0, 1),
           "outputs": [str(o) for o in outputs], "missing_outputs": missing, "log": str(log_dir / f"{name}.log"),
           "log_tail": _tail(out, 12 if ok else 30)}
    print(f"[v125_prepass] <<< {name}: {rec['status']} rc={rc} {rec['sec']}s" + (f" missing={missing}" if missing else ""),
          flush=True)
    if not ok:
        print("\n".join("    | " + ln for ln in rec["log_tail"]), flush=True)
    return rec


def _skip(name: str, outputs: list[Path]) -> dict:
    print(f"[v125_prepass] === {name}: REUSED existing outputs {[str(o) for o in outputs]}", flush=True)
    return {"status": "REUSED", "rc": 0, "sec": 0.0, "outputs": [str(o) for o in outputs], "missing_outputs": []}


def _summarize(work: Path, steps: dict) -> dict:
    s: dict = {}
    mp = work / "mocap_raw.json"
    if mp.is_file():
        doc = json.loads(mp.read_text(encoding="utf-8"))
        trs = doc.get("tracks", [])
        b_info = doc.get("backends") or doc.get("backend") or {}
        if not b_info and any(k in doc for k in ("mocap_backend_used", "depth_backend_used", "reid_backend_used")):
            b_info = {
                "mocap": doc.get("mocap_backend_used"),
                "depth": doc.get("depth_backend_used"),
                "reid": doc.get("reid_backend_used"),
                "reid_dormant_merges": doc.get("reid_dormant_merges", 0),
            }
        s["mocap"] = {"tracks": len(trs), "cuts": doc.get("cuts"), "meta": doc.get("meta"),
                      "backend": b_info,
                      "gvhmr_tracks": [t.get("track_id") for t in trs if t.get("has_gvhmr")],
                      "lens_mm_36": (doc.get("scene_geometry") or {}).get("estimated_lens_mm_36"),
                      "ground_plane": (doc.get("scene_geometry") or {}).get("ground_plane")}
    cp = work / "camera_track_v12.json"
    if cp.is_file():
        doc = json.loads(cp.read_text(encoding="utf-8"))
        s["camera"] = [{"frames": [sh.get("frame_start"), sh.get("frame_end")], "class": sh.get("motion_class"),
                        "backend": sh.get("backend"), "solve_method": sh.get("solve_method"),
                        "sign_flips": [sh.get("camera_sign_flips_before"), sh.get("camera_sign_flips_after")]}
                       for sh in doc.get("shots", [])]
    bp = work / "scene_v12" / "scene_bundle_v12.json"
    if bp.is_file():
        doc = json.loads(bp.read_text(encoding="utf-8"))
        s["scene"] = []
        for sh in doc.get("shots", []):
            pl = sh.get("env_planes") or {}
            le = sh.get("light_estimate") or {}
            s["scene"].append({"shot_key": sh.get("shot_key"), "frame_range": sh.get("frame_range"),
                               "planes_source": pl.get("source"), "walls": len(pl.get("walls") or []),
                               "slopes": len(pl.get("slopes") or []),
                               "terrain_uneven": bool((sh.get("terrain_grid") or {}).get("is_uneven")),
                               "layout_items": [it.get("cls") or it.get("class") for it in
                                                ((sh.get("auto_layout") or {}).get("items") or [])],
                               "light": {k: le.get(k) for k in ("scene_type", "sun_azimuth_deg", "sun_elevation_deg",
                                                                 "key_kelvin", "confidence")}})
    bpj = work / "body_params.json"
    if bpj.is_file():
        s["body_params"] = json.loads(bpj.read_text(encoding="utf-8"))
    warnings = []
    for c in s.get("camera", []):
        if str(c.get("solve_method") or "").startswith("fallback"):
            warnings.append(f"CAMERA NOT MEASURED for frames {c['frames']}: Blender tracker fell back to a canonical "
                            f"static camera ({c['solve_method']}) and VGGT did not run (backend={c['backend']}). "
                            "Do NOT trust it: re-run camera_solver_v12 --backend vggt on a CUDA node, or solve the "
                            "camera from the actors' 2D head/shoulder tracks (fit_shot_camera_and_heroes_v7).")
    for sc in s.get("scene", []):
        if str(sc.get("planes_source") or "").startswith("default_assumed"):
            warnings.append(f"SCENE GEOMETRY ASSUMED for {sc['shot_key']}: {sc['planes_source']} -- MoGe-2 did not run.")
    if "mocap" in s and not s["mocap"].get("gvhmr_tracks"):
        warnings.append("NO GVHMR TRACKS: world-space foot contacts / betas unavailable -> foot pinning uses the "
                        "velocity estimator and body mapping uses 2D proportions only.")
    s["warnings"] = warnings
    for w in warnings:
        print(f"[v125_prepass] WARNING {w}", flush=True)
    s["failed_steps"] = [k for k, v in steps.items() if v.get("status") == "FAILED"]
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description="V12.5 deterministic perception pre-pass (mocap -> camera -> scene -> body)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--cuts", default="", help="1-based shot start frames, e.g. 1,121,240 (default: mocap cuts)")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--license-mode", default="noncommercial", choices=("noncommercial", "commercial"))
    ap.add_argument("--mocap-backend", default="", choices=("", "auto", "gvhmr", "rtmw3d"),
                    help="override (default: auto, or rtmw3d in commercial mode)")
    ap.add_argument("--depth-domain", default="indoor", choices=("indoor", "outdoor", "none"),
                    help="only used by the DAv2 fallback; MoGe-2 is domain-free")
    ap.add_argument("--static-cam", action="store_true", help="GVHMR static camera (skip DPVO)")
    ap.add_argument("--blender", default=os.environ.get("WM_BLENDER", "blender"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--context", default="", help="body-mapping scene hint, e.g. motorcycle / formal / beach")
    ap.add_argument("--skip-scene", action="store_true")
    ap.add_argument("--with-hand-refine", action="store_true", help="Enable CPU MediaPipe 5-finger hand refinement (~40s/clip; V12 defaults to ball hands + RTMW3D 21-pt hands)")
    ap.add_argument("--force", action="store_true", help="re-run steps even when their outputs exist")
    ap.add_argument("--timeout-mocap", type=int, default=1800)
    ap.add_argument("--timeout-step", type=int, default=900)
    ap.add_argument("--mocap-lock-slots", type=int, default=0,
                    help="V12.13: if >0 on POSIX, hold a N-slot flock ONLY around GPU mocap step (and MoGe-2) and release immediately when mocap finishes!")
    a = ap.parse_args()

    video = Path(a.video).resolve()
    if not video.is_file():
        raise SystemExit(f"v125_prepass: video not found: {video}")
    work = Path(a.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    logs = work / "_logs"
    logs.mkdir(exist_ok=True)
    blender = shutil.which(a.blender) or a.blender
    if not Path(blender).exists() and shutil.which(blender) is None:
        raise SystemExit(f"v125_prepass: Blender not found ({a.blender}); pass --blender or set WM_BLENDER")
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # Prevent 120-thread OpenMP/OpenBLAS futex spinlock storms inside cgroup-throttled cloud containers
    # (e.g. RunPod 120-thread host with 12-vCPU cgroup quota -> 10x slowdown on VGGT/SVD/GVHMR!).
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
    _tcap = str(max(2, min(6, int(round(_cg_cpus * 0.5)))))
    for _tk in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
        "OPENCV_NUM_THREADS", "RAYON_NUM_THREADS", "TORCH_NUM_THREADS",
    ):
        env.setdefault(_tk, _tcap)
    # Never route multi-GB model downloads (VGGT/MoGe-2/OSNet/GVHMR) through metered Static ISP proxies
    # when invoked manually inside agy-worker/claude-worker (opt out via WM_KEEP_PROXY=1).
    if env.get("WM_KEEP_PROXY") != "1":
        for _pk in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(_pk, None)
    commercial = a.license_mode == "commercial"
    mocap_backend = a.mocap_backend or ("rtmw3d" if commercial else "auto")
    py = a.python
    steps: dict = {}
    t_all = time.time()

    def _acquire_slot(prefix: str, slots: int):
        if slots <= 0 or os.name != "posix":
            return None
        import fcntl as _fcntl
        lk_dir = Path(env.get("WM_LOCK_DIR", "/tmp"))
        tw = time.time()
        while True:
            for i in range(slots):
                fh = open(lk_dir / f"{prefix}_{i}.lock", "w")
                try:
                    _fcntl.flock(fh, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    print(f"[v125_prepass] acquired {prefix} slot {i}/{slots} after {time.time() - tw:.0f}s", flush=True)
                    return fh
                except BlockingIOError:
                    fh.close()
            time.sleep(1.5)

    # 1. mocap (GPU slot released IMMEDIATELY once mocap_raw.json is written!) ------------------
    mocap = work / "mocap_raw.json"
    boxes = work / "person_boxes.json"
    if mocap.is_file() and boxes.is_file() and not a.force:
        steps["mocap"] = _skip("mocap", [mocap, boxes])
    else:
        cmd = [py, HERE / "mocap_extract.py", "--video", video, "--out-dir", work, "--mocap-backend", mocap_backend,
               "--depth-backend", "auto", "--reid", "auto", "--device", a.device, "--depth-domain", a.depth_domain]
        if a.cuts:
            cmd += ["--cuts", a.cuts]
        if a.static_cam:
            cmd.append("--static-cam")
        if not a.with_hand_refine and os.environ.get("WM_WITH_FIVE_FINGER_HANDS") != "1":
            cmd.append("--no-hand-refine")
        _mc_fh = _acquire_slot("wm_mocap_gpu", int(a.mocap_lock_slots or 0))
        try:
            steps["mocap"] = _run("mocap", cmd, [mocap, boxes], a.timeout_mocap, env, logs)
        finally:
            if _mc_fh is not None:
                _mc_fh.close()
                print("[v125_prepass] released wm_mocap_gpu slot immediately after mocap", flush=True)
    cuts = a.cuts
    if not cuts and mocap.is_file():
        mc = json.loads(mocap.read_text(encoding="utf-8")).get("cuts") or []
        cuts = ",".join(str(int(c)) for c in mc)

    # 2. Blender camera track (always: it is also the VGGT fallback) ------------------------------
    cam_bl = work / "camera_track.json"
    if cam_bl.is_file() and not a.force:
        steps["camera_track"] = _skip("camera_track", [cam_bl])
    else:
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", HERE / "blender_camera_track.py",
               "--", "--video", video, "--out", cam_bl]
        if boxes.is_file():
            cmd += ["--person-boxes", boxes]
        if cuts:
            cmd += ["--cuts", cuts]
        steps["camera_track"] = _run("camera_track", cmd, [cam_bl], a.timeout_step, env, logs)

    # 3. camera solver (VGGT / blender-json + 3-tier filter) -------------------------------------
    # Serialize VGGT-1B GPU step across concurrent pre-pass slots (WM_GPU_PREPASS_SLOTS>=2) to guarantee 0 VRAM OOM!
    cam_v12 = work / "camera_track_v12.json"
    if cam_v12.is_file() and not a.force:
        steps["camera_v12"] = _skip("camera_v12", [cam_v12])
    elif mocap.is_file() and (cam_bl.is_file() or not commercial):
        _vggt_kf = str(max(12, int(env.get("WM_VGGT_MAX_KEYFRAMES", "24"))))
        cmd = [py, HERE / "camera_solver_v12.py", "--video", video, "--mocap", mocap, "--out", cam_v12,
               "--backend", "blender-json" if commercial else "auto", "--license-mode", a.license_mode,
               "--max-keyframes", _vggt_kf]
        if cam_bl.is_file():
            cmd += ["--camera-track", cam_bl]
        if cuts:
            cmd += ["--cuts", cuts]
        _vggt_fh = None
        if not commercial and os.name == "posix":
            try:
                import fcntl as _fcntl
                _lk_path = Path(os.environ.get("WM_LOCK_DIR", "/tmp")) / "wm_vggt_gpu.lock"
                _vggt_fh = open(_lk_path, "w")
                _fcntl.flock(_vggt_fh, _fcntl.LOCK_EX)
            except OSError:
                _vggt_fh = None
        try:
            steps["camera_v12"] = _run("camera_v12", cmd, [cam_v12], a.timeout_step, env, logs)
        finally:
            if _vggt_fh is not None:
                _vggt_fh.close()
    elif cam_bl.is_file():
        cmd = [py, HERE / "camera_solver_v12.py", "--from-camera-track", cam_bl, "--out", cam_v12]
        if cuts:
            cmd += ["--cuts", cuts]
        steps["camera_v12"] = _run("camera_v12", cmd, [cam_v12], a.timeout_step, env, logs)
    else:
        steps["camera_v12"] = {"status": "FAILED", "rc": None, "sec": 0.0, "outputs": [str(cam_v12)],
                               "log_tail": ["no mocap_raw.json and no camera_track.json -> cannot solve camera"]}

    # 4. scene extraction ------------------------------------------------------------------------
    scene_dir = work / "scene_v12"
    bundle = scene_dir / "scene_bundle_v12.json"
    if a.skip_scene:
        steps["scene"] = {"status": "SKIPPED", "rc": None, "sec": 0.0, "outputs": []}
    elif bundle.is_file() and not a.force:
        steps["scene"] = _skip("scene", [bundle])
    elif mocap.is_file():
        _max_moge = str(max(0, int(env.get("WM_MOGE_MAX_SHOTS", "6"))))
        cmd = [py, HERE / "scene_extract_v12.py", "--video", video, "--mocap", mocap, "--out-dir", scene_dir,
               "--moge", "auto", "--layout", "auto", "--device", a.device, "--max-moge-shots", _max_moge]
        if boxes.is_file():
            cmd += ["--person-boxes", boxes]
        _mg_fh = _acquire_slot("wm_moge_gpu", int(a.mocap_lock_slots or 0))
        try:
            steps["scene"] = _run("scene", cmd, [bundle], a.timeout_step, env, logs)
        finally:
            if _mg_fh is not None:
                _mg_fh.close()
    else:
        steps["scene"] = {"status": "FAILED", "rc": None, "sec": 0.0, "outputs": [str(bundle)],
                          "log_tail": ["mocap_raw.json missing -> scene_extract_v12 needs it (meta, cuts, person boxes)"]}

    # 5. body mapping ------------------------------------------------------------------------------
    body = work / "body_params.json"
    if mocap.is_file():
        t0 = time.time()
        try:
            sys.path.insert(0, str(HERE))
            import body_mapping_v12 as bm  # noqa: E402
            params = bm.infer_all_tracks(mocap, top_k=8, context=a.context)
            for p in params:
                p["create_blockman_kwargs"] = bm.blockman_kwargs(p)
            body.write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
            steps["body_mapping"] = {"status": "OK", "rc": 0, "sec": round(time.time() - t0, 2), "outputs": [str(body)]}
            print(f"[v125_prepass] body_mapping: {len(params)} track(s) -> {body}", flush=True)
        except Exception as e:  # recorded + printed, never silent
            steps["body_mapping"] = {"status": "FAILED", "rc": None, "sec": round(time.time() - t0, 2),
                                     "outputs": [str(body)], "log_tail": [f"{type(e).__name__}: {e}"]}
            print(f"[v125_prepass] body_mapping FAILED: {type(e).__name__}: {e}", flush=True)
    else:
        steps["body_mapping"] = {"status": "FAILED", "rc": None, "sec": 0.0, "outputs": [str(body)],
                                 "log_tail": ["mocap_raw.json missing"]}

    report = {"schema": SCHEMA, "video": str(video), "work_dir": str(work), "cuts": cuts,
              "license_mode": a.license_mode, "mocap_backend_requested": mocap_backend,
              "elapsed_sec": round(time.time() - t_all, 1), "steps": steps, "summary": _summarize(work, steps)}
    out = work / "v125_prepass.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    failed = report["summary"]["failed_steps"]
    if failed:
        print(f"V125_PREPASS_PARTIAL failed={failed} -> {out}", flush=True)
        return 2
    print(f"V125_PREPASS_OK ({report['elapsed_sec']}s) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
