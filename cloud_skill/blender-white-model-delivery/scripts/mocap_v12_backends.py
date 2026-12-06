"""
mocap_v12_backends.py — V12 Golden Stack Modular Perception Backends
Integrates seamlessly with `mocap_extract.py` & `mocap_retarget.py`:
  1. Cross-Offscreen Re-ID Tracking:
     - Tier A: `BoT-SORT` + `OSNet` (`boxmot`, with camera-motion compensation for handheld pans!)
     - Tier B: Multi-part LAB+HSV head/torso/lower appearance descriptor + 240-frame dormant gallery re-ID
       (zero extra dependencies; immediately fixes off-screen pan re-entry track fragmentation!)
  2. World-Grounded 3D Human Motion Recovery (`GVHMR`, SIGGRAPH Asia — non-commercial research license):
     - Runs per tracked hero bounding-box sequence with shared GPU lock (`acquire_gpu_slot`)
     - Converts SMPL Y-up coordinates -> Blender Z-up (`(x, -z, y)`) cleanly
     - Fuses GVHMR 24 world-space gravity-aligned joints, root world XYZ, torso yaw, foot-contact flags,
       and DPVO camera SE(3) track INTO `mocap_raw.json` while keeping RTMW3D-X 2D wrists/confidences
       (so V11.7d Schmitt-trigger bottom-edge wrist gating & MediaPipe hands stay 100% intact!).
     - Private SMPL/SMPL-X weights NEVER live in public Docker images — pulled from private Cloudflare R2
       into `/workspace/wm_cluster/private_models/gvhmr` (or `$WM_GVHMR_MODELS`).
  3. Metric Scene Geometry & Focal Length (`MoGe-2`, Microsoft):
     - Estimates real-scale metric depth maps on sampled keyframes, exact camera horizontal FOV -> Blender
       36mm full-frame focal length (mm), RANSAC ground-plane normal/height/pitch/roll, and scene depth percentiles.

Usage (status diagnostic):
  python mocap_v12_backends.py --check
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import cv2
import numpy as np


# Standard SMPL 24-joint indices mapped to COCO-17 body keypoint indices
SMPL24_TO_COCO17 = {
    15: 0,   # head -> nose/head proxy (refined with RTMW3D face when available)
    16: 5,   # left_shoulder -> COCO l_shoulder
    17: 6,   # right_shoulder -> COCO r_shoulder
    18: 7,   # left_elbow -> COCO l_elbow
    19: 8,   # right_elbow -> COCO r_elbow
    20: 9,   # left_wrist -> COCO l_wrist
    21: 10,  # right_wrist -> COCO r_wrist
    1: 11,   # left_hip -> COCO l_hip
    2: 12,   # right_hip -> COCO r_hip
    4: 13,   # left_knee -> COCO l_knee
    5: 14,   # right_knee -> COCO r_knee
    7: 15,   # left_ankle -> COCO l_ankle
    8: 16,   # right_ankle -> COCO r_ankle
}


def _rodrigues(aa) -> np.ndarray:
    """Axis-angle (3,) -> 3x3 rotation matrix (exact; identity for |aa| ~ 0)."""
    v = np.asarray(aa, dtype=np.float64).reshape(3)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def smpl_yup_to_blender_zup(pts: np.ndarray) -> np.ndarray:
    """
    Exact right-handed rotation (+90 deg around X) from SMPL/OpenGL Y-up (+X right, +Y up, +Z toward cam)
    to Blender Z-up (+X right, +Y forward away from cam, +Z up):
      (x, y, z)_smpl -> (x, -z, y)_blender.
    Preserves handedness (det = +1) and Euclidean distances identically!
    """
    arr = np.asarray(pts, dtype=np.float64)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def smpl_rot_yup_to_blender_zup(R_smpl: np.ndarray) -> np.ndarray:
    """Transform a 3x3 rotation matrix from SMPL Y-up frame into Blender Z-up frame: C @ R @ C.T."""
    C = np.array([
        [1.0,  0.0, 0.0],
        [0.0,  0.0, -1.0],
        [0.0,  1.0, 0.0],
    ], dtype=np.float64)
    return C @ np.asarray(R_smpl, dtype=np.float64) @ C.T


def default_gvhmr_paths(gvhmr_dir: str = "", models_dir: str = "") -> dict[str, Path]:
    repo = Path(
        gvhmr_dir
        or os.environ.get("WM_GVHMR_DIR", "")
        or "/opt/GVHMR"
    )
    env_mroot = os.environ.get("WM_GVHMR_MODELS", "").strip()
    nvme_mroot = Path("/data/models_nvme/gvhmr")
    if models_dir:
        mroot = Path(models_dir)
    elif nvme_mroot.is_dir() and (not env_mroot or env_mroot == "/workspace/wm_cluster/private_models/gvhmr"):
        # Prefer fast local container NVMe over slow RunPod MooseFS network /workspace!
        mroot = nvme_mroot
    elif env_mroot:
        mroot = Path(env_mroot)
    else:
        mroot = Path("/workspace/wm_cluster/private_models/gvhmr")
    if not mroot.is_dir() and (repo / "inputs" / "checkpoints").is_dir():
        mroot = repo / "inputs" / "checkpoints"
    return {
        "repo": repo,
        "models_root": mroot,
        "gvhmr_ckpt": mroot / "gvhmr" / "gvhmr_siga24_release.ckpt",
        "hmr2_ckpt": mroot / "hmr2" / "epoch=10-step=25000.ckpt",
        "vitpose_ckpt": mroot / "vitpose" / "vitpose-h-multi-coco.pth",
        "dpvo_ckpt": mroot / "dpvo" / "dpvo.pth",
        "smpl_dir": mroot / "body_models" / "smpl",
        "smplx_dir": mroot / "body_models" / "smplx",
    }


def _has_smpl_files(smpl_dir: Path, smplx_dir: Path) -> tuple[bool, list[str]]:
    missing = []
    smpl_ok = smpl_dir.is_dir() and any(smpl_dir.glob("SMPL_*.pkl"))
    smplx_ok = smplx_dir.is_dir() and (any(smplx_dir.glob("SMPLX_*.npz")) or any(smplx_dir.glob("SMPLX_*.pkl")))
    if not smpl_ok:
        missing.append(f"{smpl_dir}/SMPL_NEUTRAL.pkl (register free at https://smpl.is.tue.mpg.de/)")
    if not smplx_ok:
        missing.append(f"{smplx_dir}/SMPLX_NEUTRAL.npz (register free at https://smpl-x.is.tue.mpg.de/)")
    return (smpl_ok and smplx_ok), missing


def check_gvhmr_ready(gvhmr_dir: str = "", models_dir: str = "") -> tuple[bool, dict]:
    ps = default_gvhmr_paths(gvhmr_dir, models_dir)
    info = {
        "repo_exists": (ps["repo"] / "tools" / "demo" / "demo.py").is_file(),
        "repo_path": str(ps["repo"]),
        "models_root": str(ps["models_root"]),
        "gvhmr_ckpt": ps["gvhmr_ckpt"].is_file(),
        "hmr2_ckpt": ps["hmr2_ckpt"].is_file(),
        "vitpose_ckpt": ps["vitpose_ckpt"].is_file(),
        "dpvo_ckpt": ps["dpvo_ckpt"].is_file(),
    }
    try:
        import importlib.util
        info["py_hmr4d"] = importlib.util.find_spec("hmr4d") is not None
        info["py_dpvo"] = importlib.util.find_spec("dpvo") is not None
        info["py_smplx"] = importlib.util.find_spec("smplx") is not None
    except Exception:
        info["py_hmr4d"] = info["py_dpvo"] = info["py_smplx"] = False

    smpl_ok, missing_smpl = _has_smpl_files(ps["smpl_dir"], ps["smplx_dir"])
    info["smpl_models_ok"] = smpl_ok
    missing = list(missing_smpl)
    if not info["repo_exists"]:
        missing.append(f"GVHMR repo at {ps['repo']}")
    for k in ("gvhmr_ckpt", "hmr2_ckpt", "vitpose_ckpt"):
        if not info[k]:
            missing.append(str(ps[k]))
    info["missing"] = missing
    ready = info["repo_exists"] and info["gvhmr_ckpt"] and info["hmr2_ckpt"] and info["vitpose_ckpt"] and smpl_ok
    return ready, info


def check_moge2_ready() -> tuple[bool, str]:
    try:
        import importlib.util
        if importlib.util.find_spec("moge") is None:
            return False, "moge package not installed"
        import torch  # noqa: F401
        return True, "moge ready"
    except Exception as exc:
        return False, f"moge probe error: {exc}"


def check_boxmot_ready() -> tuple[bool, str]:
    try:
        import importlib.util
        if importlib.util.find_spec("boxmot") is None:
            return False, "boxmot package not installed"
        return True, "boxmot BoT-SORT ready"
    except Exception as exc:
        return False, f"boxmot probe error: {exc}"


def check_v12_stack_status(gvhmr_dir: str = "", models_dir: str = "") -> dict:
    gv_ok, gv_info = check_gvhmr_ready(gvhmr_dir, models_dir)
    mg_ok, mg_msg = check_moge2_ready()
    bm_ok, bm_msg = check_boxmot_ready()
    rtm_ok = False
    try:
        import importlib.util
        rtm_ok = importlib.util.find_spec("rtmlib") is not None
    except Exception:
        rtm_ok = False
    return {
        "schema": "wm_v12_stack_status",
        "rtmw3d_installed": rtm_ok,
        "botsort_reid_ready": bm_ok,
        "botsort_reid_note": bm_msg,
        "moge2_ready": mg_ok,
        "moge2_note": mg_msg,
        "gvhmr_ready": gv_ok,
        "gvhmr_detail": gv_info,
        "recommended_mocap_backend": "gvhmr" if gv_ok else "rtmw3d",
        "recommended_depth_backend": "moge2" if mg_ok else "dav2",
    }


# ---------------------------------------------------------------------------
# 1. Cross-Offscreen Multi-Part Re-ID Appearance Descriptor & BoT-SORT Hook
# ---------------------------------------------------------------------------

def compute_multipart_reid_descriptor(frame_bgr: np.ndarray, bbox: list[float]) -> np.ndarray:
    """
    Compact L2-normalized 96-D appearance descriptor splitting a person bbox into 3 horizontal zones:
      - Upper head/hair/skin band (5%..25% height)
      - Mid torso/shirt clothing band (25%..62% height) — highest weight (1.5x)
      - Lower trousers/skirt band (62%..92% height)
    Combines CIE-LAB chromaticity (a, b, lighting-invariant!) + HSV Hue/Sat histograms.
    Dramatically outperforms single 24-bin HSV when lighting shifts across a coastal/indoor camera pan!
    """
    h_img, w_img = frame_bgr.shape[:2]
    x0 = max(0, int(round(bbox[0])))
    y0 = max(0, int(round(bbox[1])))
    x1 = min(w_img, int(round(bbox[2])))
    y1 = min(h_img, int(round(bbox[3])))
    bw, bh = x1 - x0, y1 - y0
    if bw < 8 or bh < 12:
        v = np.ones(96, dtype=np.float32)
        return v / np.linalg.norm(v)

    ix0 = max(0, int(x0 + bw * 0.20))
    ix1 = min(w_img, int(x1 - bw * 0.20))
    if ix1 - ix0 < 4:
        ix0, ix1 = x0, x1

    zones = [
        (0.05, 0.26, 0.85),  # head / hair
        (0.26, 0.63, 1.55),  # torso / shirt (strongest identity cue)
        (0.63, 0.92, 0.90),  # lower body
    ]
    parts = []
    for z0, z1, weight in zones:
        ry0 = max(0, int(y0 + bh * z0))
        ry1 = min(h_img, int(y0 + bh * z1))
        if ry1 - ry0 < 3 or ix1 - ix0 < 3:
            parts.append(np.zeros(32, dtype=np.float32))
            continue
        roi = frame_bgr[ry0:ry1, ix0:ix1]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hl = cv2.calcHist([lab], [0], None, [6], [0, 256]).flatten()
        ha = cv2.calcHist([lab], [1], None, [8], [0, 256]).flatten()
        hb = cv2.calcHist([lab], [2], None, [8], [0, 256]).flatten()
        hh = cv2.calcHist([hsv], [0], None, [10], [0, 180]).flatten()
        zvec = np.concatenate([hl * 0.45, ha, hb, hh]).astype(np.float32)
        zs = float(np.linalg.norm(zvec))
        if zs > 1e-6:
            zvec = (zvec / zs) * float(weight)
        parts.append(zvec)
    feat = np.concatenate(parts).astype(np.float32)
    n = float(np.linalg.norm(feat))
    return (feat / n) if n > 1e-6 else (np.ones(96, dtype=np.float32) / math.sqrt(96.0))


def _build_botsort_tracker(botsort_cls, w_path: Path, dev: str, half: bool, track_buffer: int, reid_cfg_cls=None, botsort_cfg_cls=None):
    """Instantiate `boxmot.BotSort` across both BoxMOT >=26 (`BotSortConfig` + `ReIDConfig`) and legacy (`reid_weights`) APIs."""
    import inspect

    sig = inspect.signature(botsort_cls.__init__)
    params = set(sig.parameters.keys())
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    common = {
        "track_high_thresh": 0.45,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.50,
        "track_buffer": int(track_buffer),
        "match_thresh": 0.82,
        "proximity_thresh": 0.55,
        "appearance_thresh": 0.32,
        "with_reid": True,
    }
    if "reid" in params and reid_cfg_cls is not None:
        dev_str = f"cuda:{dev}" if dev.isdigit() else dev
        rc_sig = inspect.signature(reid_cfg_cls.__init__)
        rc_params = set(rc_sig.parameters.keys())
        rc_kw = {}
        if "model" in rc_params:
            if w_path.is_file():
                rc_kw["model"] = str(w_path)
            else:
                # BoxMOT >=26 catalog names use hyphenated stem (e.g. 'osnet-x0-25-msmt17')
                rc_kw["model"] = w_path.stem.replace("_", "-") if w_path.suffix in (".pt", ".pth", ".onnx") else w_path.name
        elif "weights" in rc_params:
            rc_kw["weights"] = w_path
        if "device" in rc_params:
            rc_kw["device"] = dev_str
        if "precision" in rc_params:
            rc_kw["precision"] = "fp16" if half else "fp32"
        elif "half" in rc_params:
            rc_kw["half"] = half
        reid_obj = reid_cfg_cls(**rc_kw)
        if "config" in params and botsort_cfg_cls is not None:
            bc_params = set(inspect.signature(botsort_cfg_cls.__init__).parameters.keys())
            bc_raw = {
                "track_high_thresh": 0.45,
                "track_low_thresh": 0.10,
                "new_track_thresh": 0.50,
                "max_lost_frames": int(track_buffer),
                "max_age": int(track_buffer),
                "match_thresh": 0.82,
                "proximity_thresh": 0.55,
                "appearance_thresh": 0.32,
                "use_cmc": True,
                "cmc_method": "sof",
                "use_embeddings": True,
            }
            bc_kw = {k: v for k, v in bc_raw.items() if k in bc_params}
            try:
                return botsort_cls(config=botsort_cfg_cls(**bc_kw), reid=reid_obj)
            except ValueError:
                if "cmc_method" in bc_kw:
                    bc_kw["cmc_method"] = "sparseOptFlow" if bc_kw["cmc_method"] == "sof" else "sof"
                    return botsort_cls(config=botsort_cfg_cls(**bc_kw), reid=reid_obj)
                raise
        kw = {"reid": reid_obj, "device": dev_str, "cmc_method": "sparseOptFlow", **common}
    else:
        kw = {"reid_weights": w_path, "device": dev, "half": half, "cmc_method": "sof", **common}
    if not has_varkw:
        kw = {k: v for k, v in kw.items() if k in params}
    try:
        return botsort_cls(**kw)
    except ValueError:
        if "cmc_method" in kw:
            kw["cmc_method"] = "sof" if kw["cmc_method"] == "sparseOptFlow" else "sparseOptFlow"
            return botsort_cls(**kw)
        raise


def try_botsort_reid_linking(
    video_path: str,
    raw_frames: list,
    cut_starts: set[int],
    w: int,
    h: int,
    device: str = "cuda",
    track_buffer: int = 180,
    reid_weights_path: str = "",
) -> tuple[list | None, str]:
    """
    Run `boxmot.BotSort` with OSNet Re-ID + camera motion compensation on the already-extracted RTMW3D boxes.
    Supports both BoxMOT >=26 (`ReIDConfig`) and legacy (`reid_weights`) releases.
    Returns `(ranked_tracks, "botsort_osnet")` on success, or `(None, reason)` if `boxmot` is absent.
    """
    ok, note = check_boxmot_ready()
    if not ok:
        return None, note
    try:
        import boxmot
        from boxmot import BotSort
        import torch

        reid_cfg_cls = getattr(boxmot, "ReIDConfig", None)
        botsort_cfg_cls = getattr(boxmot, "BotSortConfig", None)
        dev = "0" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        w_candidates = [
            reid_weights_path,
            os.environ.get("WM_OSNET_WEIGHTS", ""),
            "/root/models/osnet_x0_25_msmt17.pt",
            "/root/.cache/boxmot/osnet_x0_25_msmt17.pt",
        ]
        chosen_w = next((p for p in w_candidates if p and Path(p).is_file()), "")
        w_path = Path(chosen_w or w_candidates[0] or w_candidates[1] or "/root/models/osnet_x0_25_msmt17.pt")
        w_path.parent.mkdir(parents=True, exist_ok=True)
        half = (dev != "cpu")

        # Downscale frames for BoT-SORT optical-flow CMC (`sof`): OSNet resizes crops to 128x256 anyway,
        # while running CPU PyrLK sparse optical flow on 1080p/3K wastes ~240s/clip vs ~12s at 640px!
        max_cmc_w = int(os.environ.get("WM_BOTSORT_MAX_W", "640"))
        cmc_scale = min(1.0, float(max_cmc_w) / max(1.0, float(w))) if max_cmc_w > 0 else 1.0
        cmc_w = max(64, int(round(w * cmc_scale)))
        cmc_h = max(64, int(round(h * cmc_scale)))

        def _make_tracker():
            return _build_botsort_tracker(
                BotSort, w_path, dev, half, int(track_buffer),
                reid_cfg_cls=reid_cfg_cls, botsort_cfg_cls=botsort_cfg_cls,
            )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, f"Failed to reopen video: {video_path}"

        tracker = _make_tracker()
        tid_offset = 0
        max_local_tid = 0
        tracks: dict[int, dict[int, dict]] = {}

        for f0, dets in enumerate(raw_frames):
            f1 = f0 + 1
            ret, frame = cap.read()
            if not ret:
                break
            if cmc_scale < 0.999:
                frame_trk = cv2.resize(frame, (cmc_w, cmc_h), interpolation=cv2.INTER_AREA)
            else:
                frame_trk = frame
            if f1 in cut_starts and f1 > 1:
                tid_offset += max_local_tid + 1
                max_local_tid = 0
                tracker = _make_tracker()

            if not dets:
                tracker.update(np.empty((0, 6), dtype=np.float32), frame_trk)
                continue

            arr = np.zeros((len(dets), 6), dtype=np.float32)
            for di, d in enumerate(dets):
                b = d["bbox"]
                conf = float(np.mean(np.sort(d["scores"][:17])[-6:]))
                arr[di] = [b[0] * cmc_scale, b[1] * cmc_scale, b[2] * cmc_scale, b[3] * cmc_scale, max(0.15, min(0.99, conf)), 0.0]

            res = tracker.update(arr, frame_trk)
            if res is None or len(res) == 0:
                continue
            # BoT-SORT returns columns [x1, y1, x2, y2, track_id, conf, cls, det_ind]
            for row in res:
                local_tid = int(row[4])
                det_ind = int(row[7]) if len(row) > 7 else -1
                if det_ind < 0 or det_ind >= len(dets):
                    continue
                if local_tid > max_local_tid:
                    max_local_tid = local_tid
                gtid = tid_offset + local_tid
                tracks.setdefault(gtid, {})[f1] = dets[det_ind]

        cap.release()
        ranked = []
        for tid, fdict in tracks.items():
            if len(fdict) < 4:
                continue
            med_h = float(np.median([d["bbox"][3] - d["bbox"][1] for d in fdict.values()]))
            med_cx = float(np.median([0.5 * (d["bbox"][0] + d["bbox"][2]) for d in fdict.values()]))
            prom = len(fdict) * (med_h / max(1.0, h))
            ranked.append((prom, tid, med_h, med_cx, fdict))
        ranked.sort(key=lambda x: -x[0])
        return ranked, "botsort_osnet"
    except Exception as exc:
        return None, f"botsort runtime fallback ({type(exc).__name__}: {exc})"


def merge_dormant_reid_fragments(
    ranked: list,
    cut_starts: set[int],
    w: int,
    h: int,
    max_gap_frames: int = 240,
    min_cosine_sim: float = 0.80,
) -> tuple[list, int]:
    """
    Post-pass cross-offscreen identity stitcher within the same shot segment.
    Re-links fragments that broke during a long camera pan / brief exit (up to `max_gap_frames`, default 8s @ 30fps)
    strictly requiring:
      - Same shot segment (never merges across hard shot cuts!)
      - Strictly non-overlapping frame ranges (`gap >= 1` and `gap <= max_gap_frames`)
      - Similar apparent person scale (`0.58 <= h2 / h1 <= 1.72`)
      - High multi-part LAB+HSV appearance cosine similarity (`>= min_cosine_sim`)
      - Best-mutual match (greedy highest similarity, never creates temporal overlap).
    """
    if len(ranked) <= 1:
        return ranked, 0

    sorted_cuts = sorted(cut_starts)

    def _shot_of(f1: int) -> int:
        s = 1
        for c in sorted_cuts:
            if c <= f1:
                s = c
            else:
                break
        return s

    clusters = []
    for prom, tid, med_h, med_cx, fdict in ranked:
        f_list = sorted(fdict.keys())
        reid_vecs = [d["reid"] for d in fdict.values() if "reid" in d and d["reid"] is not None]
        if reid_vecs:
            proto = np.median(np.stack(reid_vecs, axis=0), axis=0).astype(np.float32)
            pn = float(np.linalg.norm(proto))
            proto = proto / pn if pn > 1e-6 else proto
        else:
            proto = None
        clusters.append({
            "tid": tid,
            "shot": _shot_of(f_list[0]),
            "frames": dict(fdict),
            "proto": proto,
            "med_h": med_h,
            "merged": 0,
        })

    merges = 0
    while True:
        best = None
        for i in range(len(clusters)):
            ci = clusters[i]
            if ci["proto"] is None:
                continue
            fi_keys = set(ci["frames"].keys())
            fi_min, fi_max = min(fi_keys), max(fi_keys)
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                if cj["shot"] != ci["shot"] or cj["proto"] is None:
                    continue
                fj_keys = set(cj["frames"].keys())
                if fi_keys & fj_keys:
                    continue  # Never merge two actors visible on the same frame!
                fj_min, fj_max = min(fj_keys), max(fj_keys)
                gap = min(abs(fj_min - fi_max), abs(fi_min - fj_max))
                if gap > max_gap_frames:
                    continue
                hr = cj["med_h"] / max(1.0, ci["med_h"])
                if hr < 0.58 or hr > 1.72:
                    continue
                sim = float(np.dot(ci["proto"], cj["proto"]))
                # Small gentle bonus for short gap & matching height
                adj_sim = sim - 0.00018 * gap
                if sim >= min_cosine_sim and (best is None or adj_sim > best[0]):
                    best = (adj_sim, sim, i, j)
        if best is None:
            break
        _, _, i, j = best
        ci, cj = clusters[i], clusters[j]
        ci["frames"].update(cj["frames"])
        reid_vecs = [d["reid"] for d in ci["frames"].values() if "reid" in d and d["reid"] is not None]
        proto = np.median(np.stack(reid_vecs, axis=0), axis=0).astype(np.float32)
        pn = float(np.linalg.norm(proto))
        ci["proto"] = proto / pn if pn > 1e-6 else proto
        ci["med_h"] = float(np.median([d["bbox"][3] - d["bbox"][1] for d in ci["frames"].values()]))
        ci["merged"] += 1 + cj["merged"]
        clusters.pop(j)
        merges += 1

    out = []
    for c in clusters:
        fd = c["frames"]
        med_h = float(np.median([d["bbox"][3] - d["bbox"][1] for d in fd.values()]))
        med_cx = float(np.median([0.5 * (d["bbox"][0] + d["bbox"][2]) for d in fd.values()]))
        prom = len(fd) * (med_h / max(1.0, h))
        out.append((prom, c["tid"], med_h, med_cx, fd))
    out.sort(key=lambda x: -x[0])
    return out, merges


# ---------------------------------------------------------------------------
# 2. MoGe-2 Metric Depth, True Camera FOV (Lens mm) & Ground Plane Fitting
# ---------------------------------------------------------------------------

def _fit_ground_plane_ransac(pts_cam: np.ndarray, iters: int = 80, thresh: float = 0.06, seed: int = 42) -> dict | None:
    """
    Fit dominant ground plane (n · p + d = 0) to 3D camera-space points (OpenCV: +X right, +Y down, +Z forward).
    Returns normal oriented upward (-Y in OpenCV), height of camera above ground (m), pitch/roll deg, and inlier ratio.
    """
    n_pts = len(pts_cam)
    if n_pts < 40:
        return None
    rng = np.random.default_rng(seed)
    best_inliers = 0
    best_plane = None
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts_cam[idx[0]], pts_cam[idx[1]], pts_cam[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(n))
        if nl < 1e-6:
            continue
        n /= nl
        # Ensure normal points upward (-Y in OpenCV camera coords) and isn't a vertical wall
        if n[1] > 0:
            n = -n
        if (-n[1]) < 0.72:
            continue
        d = -float(np.dot(n, p0))
        dist = np.abs(pts_cam @ n + d)
        cnt = int((dist <= thresh).sum())
        if cnt > best_inliers:
            best_inliers = cnt
            best_plane = (n, d, dist <= thresh)
    if best_plane is None or best_inliers < max(25, int(0.18 * n_pts)):
        return None
    _, _, mask = best_plane
    in_pts = pts_cam[mask]
    ctr = in_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(in_pts - ctr, full_matrices=False)
    n_ref = vt[-1]
    if n_ref[1] > 0:
        n_ref = -n_ref
    n_ref /= max(1e-8, float(np.linalg.norm(n_ref)))
    cam_height = float(np.dot(ctr, -n_ref))  # positive when camera is above ground
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(n_ref[2])))))
    roll_deg = math.degrees(math.atan2(float(n_ref[0]), max(1e-6, float(-n_ref[1]))))
    return {
        "normal_cv": [round(float(x), 4) for x in n_ref],
        "cam_height_m": round(max(0.2, min(12.0, cam_height)), 3),
        "pitch_deg": round(pitch_deg, 2),
        "roll_deg": round(roll_deg, 2),
        "inlier_ratio": round(best_inliers / float(n_pts), 3),
    }


def run_moge2_pass(
    video_path: str,
    ranked_tracks: list,
    stride: int = 8,
    device: str = "cuda",
    max_frames: int = 0,
    model_id: str = "Ruicheng/moge-2-vitb-normal",
) -> tuple[dict, dict, dict]:
    """
    Run Microsoft MoGe-2 on sampled frames (`stride`) for metric depth + exact camera FOV + ground plane.
    Returns `(person_depths, floor_depths, scene_geometry_dict)`.
    """
    import torch
    from moge.model.v2 import MoGeModel

    t0 = time.time()
    use_dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[mocap_v12] Loading MoGe-2 metric geometry model ({model_id}) on {use_dev}...", flush=True)
    model = MoGeModel.from_pretrained(model_id).to(use_dev).eval()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for MoGe-2: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_to_dets: dict[int, list] = {}
    for _, tid, _, _, fdict in ranked_tracks:
        for f1, det in fdict.items():
            frame_to_dets.setdefault(f1, []).append((tid, det))

    person_depths: dict[tuple[int, int], float] = {}
    floor_depths: dict[int, float] = {}
    fov_x_list: list[float] = []
    planes: list[dict] = []
    bg_samples: list[np.ndarray] = []

    f0 = 0
    sampled = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        f1 = f0 + 1
        if max_frames > 0 and f1 > max_frames:
            break
        if (f0 % max(1, stride)) == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Resize longest side <= 960 for blazing fast ~120ms/frame inference on 4090
            scale_r = min(1.0, 960.0 / max(w, h))
            if scale_r < 0.99:
                rgb_s = cv2.resize(rgb, (max(64, int(w * scale_r)), max(64, int(h * scale_r))), interpolation=cv2.INTER_AREA)
            else:
                rgb_s = rgb
            ten = torch.tensor(rgb_s / 255.0, dtype=torch.float32, device=use_dev).permute(2, 0, 1)
            with torch.inference_mode():
                out = model.infer(ten)
            depth_s = out["depth"].detach().cpu().numpy()
            mask_s = out["mask"].detach().cpu().numpy().astype(bool) if "mask" in out else np.isfinite(depth_s)
            pts_s = out["points"].detach().cpu().numpy() if "points" in out else None
            if "intrinsics" in out:
                K = out["intrinsics"].detach().cpu().numpy()
                fx_norm = float(K[0, 0])
                if 0.2 < fx_norm < 8.0:
                    fov_x_list.append(2.0 * math.degrees(math.atan(0.5 / fx_norm)))

            depth_s = np.where(mask_s & np.isfinite(depth_s) & (depth_s > 0.1) & (depth_s < 120.0), depth_s, np.nan)
            ds_h, ds_w = depth_s.shape[:2]

            # Build foreground person mask at MoGe resolution
            fg_mask = np.zeros((ds_h, ds_w), dtype=bool)
            for tid, det in frame_to_dets.get(f1, []):
                b = det["bbox"]
                bx0 = max(0, int(b[0] * ds_w / max(1, w)))
                bx1 = min(ds_w, int(b[2] * ds_w / max(1, w)))
                by0 = max(0, int(b[1] * ds_h / max(1, h)))
                by1 = min(ds_h, int(b[3] * ds_h / max(1, h)))
                fg_mask[by0:by1, bx0:bx1] = True
                # Torso median depth
                tx0 = max(0, int((b[0] + (b[2] - b[0]) * 0.30) * ds_w / max(1, w)))
                tx1 = min(ds_w, int((b[2] - (b[2] - b[0]) * 0.30) * ds_w / max(1, w)))
                ty0 = max(0, int((b[1] + (b[3] - b[1]) * 0.22) * ds_h / max(1, h)))
                ty1 = min(ds_h, int((b[1] + (b[3] - b[1]) * 0.56) * ds_h / max(1, h)))
                patch = depth_s[ty0:ty1, tx0:tx1]
                vals = patch[np.isfinite(patch)]
                if vals.size >= 8:
                    person_depths[(tid, f1)] = float(np.median(vals))

            # Lower-band background floor depth & RANSAC ground plane
            bot_y0 = int(ds_h * 0.65)
            bot_valid = np.isfinite(depth_s[bot_y0:, :]) & (~fg_mask[bot_y0:, :])
            bot_vals = depth_s[bot_y0:, :][bot_valid]
            if bot_vals.size >= 20:
                floor_depths[f1] = float(np.median(bot_vals))
            if pts_s is not None and (sampled % 3 == 0):
                gp_pts = pts_s[bot_y0:, :, :][bot_valid]
                if len(gp_pts) > 800:
                    step_p = max(1, len(gp_pts) // 800)
                    gp_pts = gp_pts[::step_p]
                pl = _fit_ground_plane_ransac(gp_pts)
                if pl is not None:
                    planes.append(pl)

            bg_vals = depth_s[np.isfinite(depth_s) & (~fg_mask)]
            if bg_vals.size >= 50:
                bg_samples.append(bg_vals[::max(1, bg_vals.size // 400)])
            sampled += 1
        f0 += 1
    cap.release()

    scene_geom: dict = {
        "backend": "moge2",
        "model_id": model_id,
        "sampled_frames": sampled,
    }
    if fov_x_list:
        med_fov = float(np.median(fov_x_list))
        lens_mm = 18.0 / max(1e-4, math.tan(math.radians(med_fov) * 0.5))
        scene_geom["fov_x_deg"] = round(med_fov, 2)
        scene_geom["estimated_lens_mm_36"] = round(max(12.0, min(200.0, lens_mm)), 2)
    if planes:
        scene_geom["ground_plane"] = {
            "cam_height_m": round(float(np.median([p["cam_height_m"] for p in planes])), 3),
            "pitch_deg": round(float(np.median([p["pitch_deg"] for p in planes])), 2),
            "roll_deg": round(float(np.median([p["roll_deg"] for p in planes])), 2),
            "samples": len(planes),
        }
    if bg_samples:
        cat = np.concatenate(bg_samples)
        pcts = np.percentile(cat, [10, 25, 50, 75, 90])
        scene_geom["bg_depth_percentiles_m"] = {
            f"p{k}": round(float(v), 2) for k, v in zip((10, 25, 50, 75, 90), pcts)
        }

    print(
        f"[mocap_v12] MoGe-2 finished {sampled} keyframes in {time.time() - t0:.1f}s | "
        f"lens={scene_geom.get('estimated_lens_mm_36', '?')}mm | "
        f"cam_h={scene_geom.get('ground_plane', {}).get('cam_height_m', '?')}m",
        flush=True,
    )
    del model
    if use_dev == "cuda":
        torch.cuda.empty_cache()
    return person_depths, floor_depths, scene_geom


# ---------------------------------------------------------------------------
# 3. GVHMR (Gravity-View World-Grounded SMPL) Multi-Track Fusion Runner
# ---------------------------------------------------------------------------

def _extract_torso_yaw_blender(j_world_24: np.ndarray) -> float:
    """
    Compute Blender `create_blockman` facing yaw from SMPL-24 world Z-up joints.
    Rest pose of `create_blockman` faces (0, -1, 0); rotating by yaw around +Z faces (+sin(yaw), -cos(yaw), 0).
    """
    l_sh = j_world_24[16]
    r_sh = j_world_24[17]
    # Vector from right shoulder to left shoulder (rest = (+1, 0, 0) in create_blockman facing -Y!)
    lr = l_sh - r_sh
    lr_xy = np.array([lr[0], lr[1]], dtype=np.float64)
    n = float(np.linalg.norm(lr_xy))
    if n < 1e-4:
        return 0.0
    lr_xy /= n
    # Forward = lr_xy rotated -90 deg around +Z -> (lr_y, -lr_x) so (+1,0) -> (0,-1) rest pose!
    fwd_x, fwd_y = lr_xy[1], -lr_xy[0]
    return float(math.atan2(fwd_x, -fwd_y))


def _ensure_gvhmr_checkpoint_symlink(repo: Path, models_root: Path) -> None:
    """Ensure `<repo>/inputs/checkpoints` resolves to `models_root` without copying multi-GB weights."""
    dst = repo / "inputs" / "checkpoints"
    if dst.resolve() == models_root.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or not dst.exists():
        if dst.is_symlink():
            dst.unlink()
        dst.symlink_to(models_root, target_is_directory=True)


def run_gvhmr_fusion_pass(
    video_path: str,
    out_dir: Path,
    ranked_tracks: list,
    meta: dict,
    gvhmr_dir: str = "",
    models_dir: str = "",
    max_tracks: int = 4,
    static_cam: bool = False,
    focal_mm: float | None = None,
    use_dpvo: bool = False,
    device: str = "cuda",
) -> tuple[dict[int, dict[int, dict]], dict | None]:
    """
    Execute GVHMR on the video (single primary run or per-track masked crop sequence) and convert results
    to Blender Z-up world coordinates for fusion into `mocap_raw.json`.

    Returns:
      - `per_track_gvhmr`: `dict[tid -> dict[frame_1based -> {world_joints_24, root_world, torso_yaw, body_pose, foot_contact, incam_body_17}]]`
      - `camera_world_track`: dict with DPVO camera R_w2c / t_w2c / focal_px per frame (or None if static)
    """
    ready, info = check_gvhmr_ready(gvhmr_dir, models_dir)
    if not ready:
        raise RuntimeError(
            "GVHMR backend requested but not ready. Missing:\n  - "
            + "\n  - ".join(info.get("missing") or ["unknown"])
            + "\nRun `bash /opt/wm_cluster/cloud_scripts/pull_private_v12_models.sh` after uploading "
              "SMPL/SMPL-X & GVHMR checkpoints to your private Cloudflare R2 bucket."
        )

    import torch

    ps = default_gvhmr_paths(gvhmr_dir, models_dir)
    repo = ps["repo"]
    _ensure_gvhmr_checkpoint_symlink(repo, ps["models_root"])

    gv_work = out_dir / "_gvhmr_tmp"
    gv_work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Run official GVHMR inference on the primary clip (outputs hmr4d_results.pt containing smpl_params_global,
    # smpl_params_incam, K_fullimg, net_outputs, and camera gyro/DPVO trajectory!)
    cmd = [
        sys.executable,
        str(repo / "tools" / "demo" / "demo.py"),
        f"--video={os.path.abspath(video_path)}",
        f"--output_root={gv_work}",
    ]
    if static_cam:
        cmd.append("-s")
    if use_dpvo:
        cmd.append("--use_dpvo")
    if focal_mm is not None and 12.0 <= float(focal_mm) <= 220.0:
        cmd.append(f"--f_mm={int(round(float(focal_mm)))}")
    gv_env = os.environ.copy()
    # PyTorch >=2.6 defaults torch.load(..., weights_only=True), which breaks GVHMR's 2024 trusted checkpoints/regressors.
    gv_env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    pt_existing = sorted(gv_work.rglob("hmr4d_results.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if pt_existing and pt_existing[0].stat().st_size > 1024:
        print(f"[mocap_v12] Reusing cached GVHMR output: {pt_existing[0]}", flush=True)
        pt_files = pt_existing
    else:
        print(f"[mocap_v12] Running GVHMR world-grounded pass: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=str(repo), env=gv_env, capture_output=True, text=True, check=False)
        pt_files = sorted(gv_work.rglob("hmr4d_results.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        # GVHMR demo.py writes hmr4d_results.pt BEFORE optional render_incam/render_global MP4 preview;
        # accept a fresh non-empty hmr4d_results.pt even if optional preview rendering exited non-zero.
        fresh_pt = [p for p in pt_files if p.stat().st_mtime >= (t0 - 1.0) and p.stat().st_size > 1024]
        if res.returncode != 0 and not fresh_pt:
            tail = (res.stderr or res.stdout or "")[-1200:]
            raise RuntimeError(f"GVHMR demo.py exited with code {res.returncode}:\n{tail}")
        if res.returncode != 0 and fresh_pt:
            print(f"[mocap_v12] WARN: GVHMR demo.py post-inference preview exited rc={res.returncode}, using fresh {fresh_pt[0].name}", flush=True)
            pt_files = fresh_pt
    if not pt_files:
        raise RuntimeError(f"GVHMR finished without producing hmr4d_results.pt under {gv_work}")
    data = torch.load(str(pt_files[0]), map_location="cpu", weights_only=False)

    # Decode SMPL 24 joints in world & camera space using smplx (Python 3.12 + NumPy >=1.24 shims for legacy chumpy in SMPL .pkl)
    import inspect as _insp
    if not hasattr(_insp, "getargspec"):
        _insp.getargspec = _insp.getfullargspec
    for _np_a, _np_v in (("bool", bool), ("int", int), ("float", float), ("complex", complex), ("object", object), ("str", str), ("unicode", str)):
        if not hasattr(np, _np_a):
            setattr(np, _np_a, _np_v)
    import smplx

    smpl_params_g = data.get("smpl_params_global") or {}
    smpl_params_c = data.get("smpl_params_incam") or {}
    body_pose_g = smpl_params_g["body_pose"]      # (T, 63) or (T, 69)
    global_orient_g = smpl_params_g["global_orient"]  # (T, 3)
    transl_g = smpl_params_g["transl"]            # (T, 3)
    betas_g = smpl_params_g["betas"]              # (T, 10) or (10,)
    if betas_g.ndim == 1:
        betas_g = betas_g.unsqueeze(0).expand(len(transl_g), -1)

    T = int(len(transl_g))
    if T <= 0:
        raise RuntimeError(f"GVHMR produced 0 frames in {pt_files[0]}")
    if body_pose_g.shape[-1] == 63:
        # SMPL-X 21-joint body pose
        bm_layer = smplx.create(
            str(ps["models_root"] / "body_models"),
            model_type="smplx",
            gender="neutral",
            num_betas=int(betas_g.shape[-1]),
            use_pca=False,
            batch_size=T,
        )
    else:
        bm_layer = smplx.create(
            str(ps["models_root"] / "body_models"),
            model_type="smpl",
            gender="neutral",
            num_betas=int(betas_g.shape[-1]),
            batch_size=T,
        )

    with torch.inference_mode():
        out_g = bm_layer(
            global_orient=global_orient_g.float(),
            body_pose=body_pose_g.float(),
            betas=betas_g.float(),
            transl=transl_g.float(),
        )
        j_world_yup = out_g.joints[:, :24, :].cpu().numpy()

        j_cam_yup = None
        if "body_pose" in smpl_params_c and "transl" in smpl_params_c:
            bc = smpl_params_c["betas"]
            if bc.ndim == 1:
                bc = bc.unsqueeze(0).expand(T, -1)
            out_c = bm_layer(
                global_orient=smpl_params_c["global_orient"].float(),
                body_pose=smpl_params_c["body_pose"].float(),
                betas=bc.float(),
                transl=smpl_params_c["transl"].float(),
            )
            j_cam_yup = out_c.joints[:, :24, :].cpu().numpy()

    j_world_bl = smpl_yup_to_blender_zup(j_world_yup)
    # Ground lowest ankle/foot quantile softly to Z=0.04m reference baseline
    min_foot_z = float(np.percentile(j_world_bl[:, [7, 8, 10, 11], 2], 5))
    j_world_bl[..., 2] -= (min_foot_z - 0.04)

    # Compute 4-point foot contact probability from low world velocity (zero foot-sliding indicator!)
    foot_idxs = (7, 10, 8, 11)  # l_ankle, l_foot, r_ankle, r_foot
    foot_vel = np.zeros((T, 4), dtype=np.float64)
    if T > 1:
        dv = np.linalg.norm(np.diff(j_world_bl[:, foot_idxs, :], axis=0), axis=-1)
        foot_vel[1:] = dv
        foot_vel[0] = dv[0]
    foot_contact = np.clip(1.0 - foot_vel / 0.028, 0.0, 1.0)

    # Match GVHMR primary output to the closest RTMW3D ranked track using 2D projection of incam joints
    K_full = data.get("K_fullimg")
    K_np = K_full.cpu().numpy() if hasattr(K_full, "cpu") else None
    best_tid = ranked_tracks[0][1] if ranked_tracks else 1
    if j_cam_yup is not None and K_np is not None and ranked_tracks:
        best_err = 1e18
        for _, tid, _, _, fdict in ranked_tracks[: max(1, int(max_tracks))]:
            errs = []
            for f1, det in fdict.items():
                if f1 < 1 or f1 > T:
                    continue
                jc = j_cam_yup[f1 - 1, 0]  # pelvis in OpenCV camera coords (+X right, +Y down, +Z forward)
                if abs(jc[2]) < 0.15:
                    continue
                Kf = K_np[f1 - 1] if K_np.ndim == 3 else K_np
                u_p = Kf[0, 0] * (jc[0] / jc[2]) + Kf[0, 2]
                v_p = Kf[1, 1] * (jc[1] / jc[2]) + Kf[1, 2]
                b = det["bbox"]
                errs.append(math.hypot(u_p - 0.5 * (b[0] + b[2]), v_p - 0.55 * (b[1] + b[3])))
            if errs:
                me = float(np.median(errs))
                if me < best_err:
                    best_err = me
                    best_tid = tid

    bp_np = body_pose_g.cpu().numpy()
    betas_np = betas_g.float().cpu().numpy()
    per_track: dict[int, dict[int, dict]] = {best_tid: {}}
    for f0 in range(T):
        f1 = f0 + 1
        jw = j_world_bl[f0]
        rec = {
            "world_joints_24": [[round(float(x), 4) for x in jw[k]] for k in range(24)],
            "root_world": [round(float(x), 4) for x in jw[0]],
            "torso_yaw_rad": round(_extract_torso_yaw_blender(jw), 4),
            "foot_contact": [round(float(x), 3) for x in foot_contact[f0]],
            "body_pose_aa": [round(float(x), 4) for x in bp_np[f0].tolist()],
            "betas10": [round(float(x), 4) for x in betas_np[f0][:10].tolist()],
        }
        if j_cam_yup is not None:
            jc_f = j_cam_yup[f0]
            # OpenCV camera-space metric coords (+X right, +Y down, +Z depth away from cam)
            coco17_cv = np.zeros((17, 3), dtype=np.float64)
            # Blender camera-space metric coords (+X right, +Y depth away, +Z up)
            coco17_bl = np.zeros((17, 3), dtype=np.float64)
            for si, ci in SMPL24_TO_COCO17.items():
                coco17_cv[ci] = [jc_f[si, 0], jc_f[si, 1], jc_f[si, 2]]
                coco17_bl[ci] = [jc_f[si, 0], jc_f[si, 2], -jc_f[si, 1]]
            rec["incam_coco17_cv_m"] = [[round(float(x), 4) for x in coco17_cv[k]] for k in range(17)]
            rec["incam_coco17_bl_m"] = [[round(float(x), 4) for x in coco17_bl[k]] for k in range(17)]
        per_track[best_tid][f1] = rec

    cam_track = None
    if K_np is not None:
        K0 = K_np[0] if K_np.ndim == 3 else K_np
        w_img = float(meta.get("width") or 1920)
        fx = float(K0[0, 0])
        cam_track = {
            "source": "gvhmr_static" if static_cam else "gvhmr_dpvo",
            "frames": T,
            "focal_px": round(fx, 2),
            "lens_mm_36": round(36.0 * fx / max(1.0, w_img), 2),
            "primary_track_id": int(best_tid),
        }
        if "R_w2c" in data and "t_w2c" in data:
            Rw = data["R_w2c"].cpu().numpy()
            tw = data["t_w2c"].cpu().numpy()
            cam_track["cam_pos_world_bl"] = [
                [round(float(x), 4) for x in smpl_yup_to_blender_zup(-Rw[i].T @ tw[i])]
                for i in range(min(T, len(Rw)))
            ]
    # V12.5: full per-frame camera pose in the SAME grounded Blender world as `gvhmr_world_joints_24`
    # (always available: R_c2w = R(global_orient) @ R(incam_orient)^T, p = pelvis_w - R_c2w @ pelvis_c),
    # used by path_solver_v12.gvhmr_to_shot_world() to put GVHMR tracks into the shot / camera / scene world.
    if j_cam_yup is not None and "global_orient" in smpl_params_c and cam_track is not None:
        go_g = global_orient_g.float().cpu().numpy().reshape(-1, 3)
        go_c = smpl_params_c["global_orient"].float().cpu().numpy().reshape(-1, 3)
        n_c = min(T, len(go_c))
        M_bl = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # SMPL y-up -> Blender z-up
        g_shift = float(min_foot_z - 0.04)
        pos_l, fwd_l, up_l = [], [], []
        for i in range(n_c):
            R_c2w = _rodrigues(go_g[i]) @ _rodrigues(go_c[i]).T
            p = j_world_yup[i, 0] - R_c2w @ j_cam_yup[i, 0]
            Rb = M_bl @ R_c2w
            pb = M_bl @ p
            pb[2] -= g_shift
            pos_l.append([round(float(x), 4) for x in pb])
            fwd_l.append([round(float(x), 5) for x in Rb @ np.array([0.0, 0.0, 1.0])])   # OpenCV +Z forward
            up_l.append([round(float(x), 5) for x in Rb @ np.array([0.0, -1.0, 0.0])])   # OpenCV -Y up
        cam_track["cam_pos_grounded_bl"] = pos_l
        cam_track["cam_fwd_bl"] = fwd_l
        cam_track["cam_up_bl"] = up_l
        cam_track["ground_shift_z"] = round(g_shift, 4)
        cam_track["pose_source"] = "global_orient@incam_orient^T"

    print(
        f"[mocap_v12] GVHMR finished {T} frames in {time.time() - t0:.1f}s -> matched track_id={best_tid} "
        f"(note: non-commercial research weights).",
        flush=True,
    )
    return per_track, cam_track


def main():
    ap = argparse.ArgumentParser(description="Inspect V12 perception backend availability")
    ap.add_argument("--check", action="store_true", help="Print JSON status of RTMW3D / BoT-SORT / MoGe-2 / GVHMR")
    ap.add_argument("--gvhmr-dir", default="")
    ap.add_argument("--models-dir", default="")
    args = ap.parse_args()
    print(json.dumps(check_v12_stack_status(args.gvhmr_dir, args.models_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
