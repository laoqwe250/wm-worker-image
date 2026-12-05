"""
mocap_extract.py (V6.0 Cinema Video 3D Body + 3D Hand + Metric Depth Extractor)
100% Open-License GPU Motion Capture Stack (Zero Gated SMPL/MANO Registration Walls!):
  1. Multi-Person 3D Whole-Body Pose (`rtmlib.Wholebody3d` / RTMW3D-X via CUDA ONNXRuntime):
     Extracts 133 3D metric keypoints + 2D pixels + confidences per person per frame
     (17 body + 6 feet + 68 face + 21 left hand + 21 right hand).
  2. Dedicated High-Resolution 3D Hand Pose Model (`MediaPipe HandLandmarker` Tasks API):
     Runs on zoomed 256x256 wrist/hand crops for top hero tracks and fuses 21 3D world hand
     landmarks with RTMW3D hand keypoints into crisp biomechanical finger curl/splay/thumb-oppose
     and 3D palm orientation vectors!
  3. Monocular Metric Depth (`Depth-Anything-V2-Metric-Indoor/Outdoor-Large-hf` on CUDA):
     Predicts per-frame absolute metric depth maps (meters) to accurately anchor multi-person
     depth separation and world-space grounding alongside Blender 3D camera tracking.
  4. Persistent Multi-Person Tracking + Shot-Aware Savitzky-Golay / One-Euro Temporal Smoothing:
     Exports:
       - `mocap_raw.json`: complete smoothed per-track 3D body, 3D head, 3D 5-finger hands & metric depth
       - `person_boxes.json`: per-frame person bounding boxes (consumed by `blender_camera_track.py`
         to mask moving people out of Blender's static background feature tracker!)

Usage:
  python mocap_extract.py --video <input.mp4> --out-dir <work_dir> [--cuts 1,120,240]
      [--depth-domain indoor|outdoor] [--max-hand-tracks 4] [--device cuda|cpu]
"""

import argparse
import json
import math
import os
from pathlib import Path
import time
import urllib.request

from contextlib import nullcontext
import cv2
import numpy as np

try:
    from compose_videos import acquire_gpu_slot
except Exception:
    import sys as _sys
    _sdir = str(Path(__file__).resolve().parent)
    if _sdir not in _sys.path:
        _sys.path.insert(0, _sdir)
    try:
        from compose_videos import acquire_gpu_slot
    except Exception:
        def acquire_gpu_slot(*_a, **_kw):
            return nullcontext(0)


MEDIAPIPE_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def parse_args():
    ap = argparse.ArgumentParser(description="V6.0 GPU 3D Body + 3D Hand + Metric Depth Mocap Extractor")
    ap.add_argument("--video", required=True, help="Input source video (.mp4)")
    ap.add_argument("--out-dir", required=True, help="Output directory for mocap_raw.json and person_boxes.json")
    ap.add_argument("--cuts", default="", help="Comma-separated 1-based shot start frames (e.g. '1,125,250')")
    ap.add_argument("--depth-domain", choices=("indoor", "outdoor", "none"), default="indoor",
                    help="Depth-Anything-V2 metric checkpoint domain (default: indoor)")
    ap.add_argument("--depth-size", choices=("Small", "Base", "Large"), default="Small",
                    help="Depth-Anything-V2 model size (Small is pre-baked in V11.4 Docker, 4x faster & <400MB VRAM!)")
    ap.add_argument("--depth-stride", type=int, default=2,
                    help="Compute metric depth every N frames and linearly interpolate between (default 2 -> ~10s on 4090)")
    ap.add_argument("--max-hand-tracks", type=int, default=4,
                    help="Run high-res dedicated MediaPipe 3D HandLandmarker on top K hero tracks")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="Inference device")
    ap.add_argument("--model-cache", default="", help="Optional cache dir for ONNX/MediaPipe models")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional cap for quick tests (0 = full video)")
    ap.add_argument("--no-hand-refine", action="store_true", help="Skip secondary MediaPipe 3D hand crop pass")
    return ap.parse_args()


def _ensure_mediapipe_hand_model(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    mp_path = cache_dir / "hand_landmarker.task"
    if mp_path.is_file() and mp_path.stat().st_size > 1_000_000:
        return mp_path
    print(f"[mocap_extract] Downloading official MediaPipe HandLandmarker model -> {mp_path}", flush=True)
    urllib.request.urlretrieve(MEDIAPIPE_HAND_MODEL_URL, str(mp_path))
    return mp_path


def _bbox_from_kpts(k2d: np.ndarray, sc: np.ndarray, w: int, h: int, thr: float = 0.25):
    body_idx = np.arange(0, 17)
    valid = sc[body_idx] >= thr
    if valid.sum() < 3:
        valid = sc >= thr
    if valid.sum() < 2:
        return None
    pts = k2d[body_idx][valid] if sc[body_idx].max() >= thr and (sc[body_idx] >= thr).sum() >= 3 else k2d[valid]
    x0 = float(np.clip(pts[:, 0].min(), 0, w - 1))
    y0 = float(np.clip(pts[:, 1].min(), 0, h - 1))
    x1 = float(np.clip(pts[:, 0].max(), 0, w - 1))
    y1 = float(np.clip(pts[:, 1].max(), 0, h - 1))
    bw, bh = max(8.0, x1 - x0), max(12.0, y1 - y0)
    # Expand bbox slightly to include head crown & arms
    x0 = max(0.0, x0 - bw * 0.18)
    x1 = min(float(w - 1), x1 + bw * 0.18)
    y0 = max(0.0, y0 - bh * 0.16)
    y1 = min(float(h - 1), y1 + bh * 0.08)
    return [x0, y0, x1, y1]


def _color_hist(frame_bgr: np.ndarray, bbox):
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    h_img, w_img = frame_bgr.shape[:2]
    # Sample inner torso band (middle 50% width, 22%-65% height) for clothing identity
    tx0 = max(0, int(x0 + (x1 - x0) * 0.25))
    tx1 = min(w_img, int(x1 - (x1 - x0) * 0.25))
    ty0 = max(0, int(y0 + (y1 - y0) * 0.22))
    ty1 = min(h_img, int(y0 + (y1 - y0) * 0.65))
    if tx1 - tx0 < 4 or ty1 - ty0 < 4:
        return np.ones(24, dtype=np.float32) / 24.0
    roi = frame_bgr[ty0:ty1, tx0:tx1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    hist = np.concatenate([hist_h, hist_s]).astype(np.float32)
    s = float(hist.sum())
    return hist / s if s > 1e-5 else np.ones(24, dtype=np.float32) / 24.0


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, area_a + area_b - inter)


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.zeros_like(v)


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    un, vn = _norm(u), _norm(v)
    if np.linalg.norm(un) < 0.5 or np.linalg.norm(vn) < 0.5:
        return 0.0
    c = float(np.clip(np.dot(un, vn), -1.0, 1.0))
    return math.acos(c)


def extract_hand_kinematics_from_21(pts3d: np.ndarray, is_left: bool) -> dict:
    """
    Convert 21 3D hand landmarks (COCO-WholeBody / MediaPipe standard ordering:
      0=wrist, 1-4=thumb, 5-8=index, 9-12=middle, 13-16=ring, 17-20=pinky)
    into anatomical curl (radians), splay, thumb opposition & 3D palm orientation vectors!
    """
    w = pts3d[0]
    m_mcp = pts3d[9]
    i_mcp = pts3d[5]
    p_mcp = pts3d[17]

    palm_distal = _norm(m_mcp - w)
    # Across-palm vector from index to pinky
    across = _norm(p_mcp - i_mcp)
    # Palm inward normal (pointing out of the palm face)
    if is_left:
        palm_inward = _norm(np.cross(across, palm_distal))
    else:
        palm_inward = _norm(np.cross(palm_distal, across))

    def _finger_curls(mcp, pip, dip, tip):
        v0 = pts3d[mcp] - w
        v1 = pts3d[pip] - pts3d[mcp]
        v2 = pts3d[dip] - pts3d[pip]
        v3 = pts3d[tip] - pts3d[dip]
        c_mcp = _angle_between(v0, v1)
        c_pip = _angle_between(v1, v2)
        c_dip = _angle_between(v2, v3)
        # Map 3 anatomical joints onto our 2-segment mannequin fingers smoothly
        seg1 = float(np.clip(c_mcp * 0.85 + c_pip * 0.25, -0.15, 1.55))
        seg2 = float(np.clip(c_pip * 0.80 + c_dip * 0.50, -0.10, 1.60))
        return seg1, seg2

    idx1, idx2 = _finger_curls(5, 6, 7, 8)
    mid1, mid2 = _finger_curls(9, 10, 11, 12)
    rng1, rng2 = _finger_curls(13, 14, 15, 16)
    pnk1, pnk2 = _finger_curls(17, 18, 19, 20)

    # Thumb opposition & flexion
    t_cmc = pts3d[2] - pts3d[1]
    t_mcp = pts3d[3] - pts3d[2]
    t_ip = pts3d[4] - pts3d[3]
    thumb1_curl = float(np.clip(_angle_between(t_cmc, t_mcp) * 1.15, -0.10, 1.25))
    thumb2_curl = float(np.clip(_angle_between(t_mcp, t_ip) * 1.15, -0.10, 1.35))
    # Opposition: how much thumb points across the palm toward pinky/inward
    t_dir = _norm(pts3d[4] - pts3d[1])
    oppose_raw = float(np.dot(t_dir, palm_inward) * 0.65 + np.dot(t_dir, across) * 0.55)
    thumb_oppose = float(np.clip((oppose_raw + 0.35) / 1.05, 0.0, 1.0))

    # Average finger splay angle between adjacent proximal phalanges
    d_idx = _norm(pts3d[6] - pts3d[5])
    d_mid = _norm(pts3d[10] - pts3d[9])
    d_rng = _norm(pts3d[14] - pts3d[13])
    d_pnk = _norm(pts3d[18] - pts3d[17])
    splay_rad = float(np.mean([
        _angle_between(d_idx, d_mid),
        _angle_between(d_mid, d_rng),
        _angle_between(d_rng, d_pnk),
    ]))
    splay = float(np.clip((splay_rad - 0.08) / 0.32, -0.15, 0.55))

    return {
        "palm_distal": [round(float(x), 5) for x in palm_distal],
        "palm_inward": [round(float(x), 5) for x in palm_inward],
        "thumb1_curl": round(thumb1_curl, 4),
        "thumb2_curl": round(thumb2_curl, 4),
        "thumb_oppose": round(thumb_oppose, 4),
        "splay": round(splay, 4),
        "fingers": {
            "食指": [round(idx1, 4), round(idx2, 4)],
            "中指": [round(mid1, 4), round(mid2, 4)],
            "无名指": [round(rng1, 4), round(rng2, 4)],
            "小指": [round(pnk1, 4), round(pnk2, 4)],
        },
    }


def _smooth_series_1d(arr: np.ndarray, valid_mask: np.ndarray, win: int = 7) -> np.ndarray:
    """Gap-filling linear interpolation + zero-phase triangular/Savitzky-style smoothing."""
    n = len(arr)
    out = arr.copy()
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return out
    if len(valid_idx) == 1:
        out[:] = arr[valid_idx[0]]
        return out
    # Interpolate missing frames smoothly inside observed range, clamp outside
    out = np.interp(np.arange(n), valid_idx, arr[valid_idx])
    if n < 5 or win < 3:
        return out
    w = min(win, n if n % 2 == 1 else n - 1)
    if w < 3:
        return out
    # Gaussian-like kernel preserves crisp motion arcs without ringing overshoot
    r = w // 2
    xs = np.arange(-r, r + 1, dtype=np.float64)
    ker = np.exp(-0.5 * (xs / max(1.0, r * 0.55)) ** 2)
    ker /= ker.sum()
    padded = np.pad(out, (r, r), mode="edge")
    return np.convolve(padded, ker, mode="valid")


def _smooth_nd(arr: np.ndarray, valid_mask: np.ndarray, win: int = 7) -> np.ndarray:
    flat = arr.reshape(arr.shape[0], -1)
    res = np.zeros_like(flat)
    for c in range(flat.shape[1]):
        res[:, c] = _smooth_series_1d(flat[:, c], valid_mask, win=win)
    return res.reshape(arr.shape)


def run_rtmw3d_pass(video_path: str, device: str, max_frames: int = 0):
    from rtmlib import Wholebody3d

    print(f"[mocap_extract] Loading rtmlib Wholebody3d (RTMW3D-X) on device={device}...", flush=True)
    t0 = time.time()
    wholebody3d = Wholebody3d(backend="onnxruntime", device=device)
    print(f"[mocap_extract] Wholebody3d loaded in {time.time() - t0:.1f}s", flush=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    raw_frames = []
    frame_idx = 0
    row_max = np.zeros(h, dtype=np.float32)
    col_max = np.zeros(w, dtype=np.float32)
    t_loop = time.time()
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_idx += 1
        if max_frames > 0 and frame_idx > max_frames:
            break
        if frame_idx % 12 == 1:
            gray_f = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            row_max = np.maximum(row_max, gray_f.mean(axis=1))
            col_max = np.maximum(col_max, gray_f.mean(axis=0))

        k3d, scores, _simcc, k2d = wholebody3d(frame_bgr)
        dets = []
        if k3d is not None and len(k3d) > 0:
            for pi in range(len(k3d)):
                sc = np.asarray(scores[pi], dtype=np.float32)
                p2 = np.asarray(k2d[pi], dtype=np.float32)
                p3 = np.asarray(k3d[pi], dtype=np.float32)
                # Require reasonable body confidence so false background boxes are ignored
                body_conf = float(np.mean(sc[:17]))
                if body_conf < 0.28:
                    continue
                bbox = _bbox_from_kpts(p2, sc, w, h, thr=0.25)
                if bbox is None:
                    continue
                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                if bw < 16 or bh < 32:
                    continue
                hist = _color_hist(frame_bgr, bbox)
                dets.append({
                    "bbox": bbox,
                    "hist": hist,
                    "body_conf": body_conf,
                    "k2d": p2,
                    "k3d": p3,
                    "scores": sc,
                })
        raw_frames.append(dets)
        if frame_idx % 50 == 0 or frame_idx == 1:
            dt = max(1e-3, time.time() - t_loop)
            print(f"  [RTMW3D] frame {frame_idx}/{total_est or '?'} ({frame_idx/dt:.1f} fps) | dets={len(dets)}", flush=True)
    cap.release()
    # Compute exact CinemaScope / letterbox active region (even pixel aligned!)
    ys_act = np.where(row_max > 6.5)[0]
    xs_act = np.where(col_max > 6.5)[0]
    if len(ys_act) > 32 and len(xs_act) > 32:
        ay0 = int(ys_act[0]) & ~1
        ay1 = min(h - 1, int(ys_act[-1]))
        ax0 = int(xs_act[0]) & ~1
        ax1 = min(w - 1, int(xs_act[-1]))
        aw = ((ax1 - ax0 + 1) // 2) * 2
        ah = ((ay1 - ay0 + 1) // 2) * 2
        has_lb = ((w - aw) >= 16) or ((h - ah) >= 16)
        active_box = {"x": ax0 if has_lb else 0, "y": ay0 if has_lb else 0, "w": aw if has_lb else w, "h": ah if has_lb else h, "has_letterbox": has_lb}
    else:
        active_box = {"x": 0, "y": 0, "w": w, "h": h, "has_letterbox": False}
    print(f"[mocap_extract] RTMW3D pass finished: {len(raw_frames)} frames in {time.time() - t_loop:.1f}s | active_box={active_box}", flush=True)
    return raw_frames, {"width": w, "height": h, "fps": fps, "frames": len(raw_frames), "active_box": active_box}


def link_tracks_across_video(raw_frames: list, cut_starts: set, w: int, h: int):
    """
    Persistent multi-person tracker across each shot segment using IoU + torso distance + clothing color histogram.
    Returns dict[track_id -> list of (frame_1based, det_dict)].
    """
    diag = math.hypot(w, h)
    next_tid = 1
    active = {}  # tid -> {bbox, hist, last_f, vel_xy}
    tracks = {}  # tid -> {f1: det}

    for f0, dets in enumerate(raw_frames):
        f1 = f0 + 1
        if f1 in cut_starts and f1 > 1:
            active.clear()

        # Drop stale tracks older than 18 frames
        for tid in list(active.keys()):
            if f1 - active[tid]["last_f"] > 18:
                del active[tid]

        tids = list(active.keys())
        used_t = set()
        used_d = set()
        if tids and dets:
            pairs = []
            for ti, tid in enumerate(tids):
                tr = active[tid]
                dt = f1 - tr["last_f"]
                pb = tr["bbox"]
                vx, vy = tr["vel_xy"]
                pred_b = [pb[0] + vx * dt, pb[1] + vy * dt, pb[2] + vx * dt, pb[3] + vy * dt]
                pcx, pcy = 0.5 * (pred_b[0] + pred_b[2]), 0.5 * (pred_b[1] + pred_b[3])
                for di, det in enumerate(dets):
                    db = det["bbox"]
                    dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
                    iou_val = _iou(pred_b, db)
                    dist_norm = math.hypot(dcx - pcx, dcy - pcy) / max(1.0, diag)
                    hist_sim = float(cv2.compareHist(tr["hist"], det["hist"], cv2.HISTCMP_CORREL))
                    hist_sim = max(0.0, hist_sim)
                    # Reject impossible jumps
                    if iou_val < 0.04 and dist_norm > 0.14:
                        continue
                    score = iou_val * 2.2 + (1.0 - min(1.0, dist_norm * 5.0)) * 1.1 + hist_sim * 0.7
                    pairs.append((score, ti, di))
            pairs.sort(key=lambda x: -x[0])
            for score, ti, di in pairs:
                if ti in used_t or di in used_d or score < 0.55:
                    continue
                used_t.add(ti)
                used_d.add(di)
                tid = tids[ti]
                det = dets[di]
                prev_b = active[tid]["bbox"]
                dt = max(1, f1 - active[tid]["last_f"])
                vx = ((det["bbox"][0] + det["bbox"][2]) - (prev_b[0] + prev_b[2])) * 0.5 / dt
                vy = ((det["bbox"][1] + det["bbox"][3]) - (prev_b[1] + prev_b[3])) * 0.5 / dt
                active[tid] = {
                    "bbox": det["bbox"],
                    "hist": active[tid]["hist"] * 0.80 + det["hist"] * 0.20,
                    "last_f": f1,
                    "vel_xy": (vx * 0.6 + active[tid]["vel_xy"][0] * 0.4, vy * 0.6 + active[tid]["vel_xy"][1] * 0.4),
                }
                tracks[tid][f1] = det

        for di, det in enumerate(dets):
            if di in used_d:
                continue
            tid = next_tid
            next_tid += 1
            active[tid] = {"bbox": det["bbox"], "hist": det["hist"].copy(), "last_f": f1, "vel_xy": (0.0, 0.0)}
            tracks[tid] = {f1: det}

    # Filter out tiny 1-2 frame flicker detections and rank by prominence (frames * median height)
    ranked = []
    for tid, fdict in tracks.items():
        if len(fdict) < 4:
            continue
        med_h = float(np.median([d["bbox"][3] - d["bbox"][1] for d in fdict.values()]))
        med_cx = float(np.median([0.5 * (d["bbox"][0] + d["bbox"][2]) for d in fdict.values()]))
        prominence = len(fdict) * (med_h / max(1.0, h))
        ranked.append((prominence, tid, med_h, med_cx, fdict))
    ranked.sort(key=lambda x: -x[0])
    return ranked


def run_mediapipe_hand_refinement(video_path: str, ranked_tracks: list, max_hand_tracks: int, cache_dir: Path, max_frames: int = 0):
    """
    Runs Google MediaPipe HandLandmarker (21 3D world landmarks) on zoomed high-res wrist crops
    for the top hero tracks, returning dict[(tid, f1, side) -> hand_kinematics_dict].
    """
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception as e:
        print(f"[mocap_extract] WARN: mediapipe unavailable ({e}); using RTMW3D 42-pt 3D hands directly.", flush=True)
        return {}

    model_path = _ensure_mediapipe_hand_model(cache_dir)
    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(opts)

    hero_tids = [t[1] for t in ranked_tracks[:max_hand_tracks]]
    track_lookup = {t[1]: t[4] for t in ranked_tracks[:max_hand_tracks]}
    refined = {}

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f1 = 0
    hits = 0
    t0 = time.time()
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        f1 += 1
        if max_frames > 0 and f1 > max_frames:
            break
        frame_rgb = None
        for tid in hero_tids:
            det = track_lookup[tid].get(f1)
            if det is None:
                continue
            k2d = det["k2d"]
            sc = det["scores"]
            bh = max(40.0, det["bbox"][3] - det["bbox"][1])
            for side, wrist_idx, hand_slice in (("L", 9, slice(91, 112)), ("R", 10, slice(112, 133))):
                if sc[wrist_idx] < 0.25:
                    continue
                h_pts = k2d[hand_slice]
                h_sc = sc[hand_slice]
                valid_h = h_sc >= 0.25
                if valid_h.sum() >= 3:
                    cx = float(np.mean(h_pts[valid_h, 0]))
                    cy = float(np.mean(h_pts[valid_h, 1]))
                else:
                    cx, cy = float(k2d[wrist_idx, 0]), float(k2d[wrist_idx, 1])
                rad = max(54.0, min(220.0, bh * 0.22))
                x0 = max(0, int(round(cx - rad)))
                y0 = max(0, int(round(cy - rad)))
                x1 = min(w, int(round(cx + rad)))
                y1 = min(h, int(round(cy + rad)))
                if x1 - x0 < 28 or y1 - y0 < 28:
                    continue
                if frame_rgb is None:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                crop = np.ascontiguousarray(frame_rgb[y0:y1, x0:x1])
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                res = landmarker.detect(mp_img)
                if not res.hand_world_landmarks:
                    continue
                # Pick the hand whose wrist is closest to target wrist center
                best_idx = 0
                best_d = 1e9
                cw, ch = float(x1 - x0), float(y1 - y0)
                tx_rel = (float(k2d[wrist_idx, 0]) - x0) / max(1.0, cw)
                ty_rel = (float(k2d[wrist_idx, 1]) - y0) / max(1.0, ch)
                for hi, lm_img in enumerate(res.hand_landmarks):
                    d = math.hypot(lm_img[0].x - tx_rel, lm_img[0].y - ty_rel)
                    if d < best_d:
                        best_d = d
                        best_idx = hi
                if best_d > 0.42:
                    continue
                wlms = res.hand_world_landmarks[best_idx]
                # MediaPipe world coords: +X right, +Y down, +Z away -> convert to Blender camera (+X right, +Y away/depth, +Z up)
                pts3 = np.array([[lm.x, lm.z, -lm.y] for lm in wlms], dtype=np.float32)
                kin = extract_hand_kinematics_from_21(pts3, is_left=(side == "L"))
                kin["source"] = "mediapipe_3d"
                refined[(tid, f1, side)] = kin
                hits += 1
    cap.release()
    landmarker.close()
    print(f"[mocap_extract] MediaPipe 3D Hand refinement: {hits} hero hand crops refined in {time.time() - t0:.1f}s", flush=True)
    return refined


def run_depth_anything_pass(video_path: str, ranked_tracks: list, domain: str, size: str, stride: int, device: str, max_frames: int = 0):
    """
    Runs Depth-Anything-V2-Metric (Indoor/Outdoor) on GPU to sample absolute metric depth (meters)
    at every tracked person's torso core + scene floor median.
    """
    if domain == "none":
        return {}, {}
    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except Exception as e:
        print(f"[mocap_extract] WARN: transformers/torch unavailable ({e}); using pinhole anthropometric depth.", flush=True)
        return {}, {}

    dom_title = "Indoor" if domain == "indoor" else "Outdoor"
    model_id = f"depth-anything/Depth-Anything-V2-Metric-{dom_title}-{size}-hf"
    print(f"[mocap_extract] Loading {model_id} on {device}...", flush=True)
    t0 = time.time()
    use_cuda = (device == "cuda" and torch.cuda.is_available())
    torch_dev = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype).to(torch_dev).eval()
    print(f"[mocap_extract] Depth-Anything-V2 loaded in {time.time() - t0:.1f}s", flush=True)

    # Index detections by frame for fast sampling
    by_frame = {}
    for _, tid, _, _, fdict in ranked_tracks:
        for f1, det in fdict.items():
            by_frame.setdefault(f1, []).append((tid, det))

    person_depths = {}  # (tid, f1) -> float meters
    floor_depths = {}   # f1 -> float meters

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f1 = 0
    t_loop = time.time()
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        f1 += 1
        if max_frames > 0 and f1 > max_frames:
            break
        if stride > 1 and (f1 - 1) % stride != 0 and f1 != max_frames:
            continue

        pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(torch_dev, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs.predicted_depth  # (1, H', W')
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False
            ).squeeze().cpu().numpy()

        # Floor band median (bottom 15% of image)
        floor_depths[f1] = float(np.median(pred[int(h * 0.85):, :]))
        for tid, det in by_frame.get(f1, []):
            k2d = det["k2d"]
            sc = det["scores"]
            # Sample around torso core (midpoint of shoulders 5,6 and hips 11,12)
            pts = []
            for ki in (5, 6, 11, 12):
                if sc[ki] >= 0.25:
                    pts.append(k2d[ki])
            if pts:
                cx = int(np.clip(np.mean([p[0] for p in pts]), 4, w - 5))
                cy = int(np.clip(np.mean([p[1] for p in pts]), 4, h - 5))
            else:
                b = det["bbox"]
                cx = int(np.clip(0.5 * (b[0] + b[2]), 4, w - 5))
                cy = int(np.clip(b[1] + 0.38 * (b[3] - b[1]), 4, h - 5))
            patch = pred[max(0, cy - 10):min(h, cy + 11), max(0, cx - 10):min(w, cx + 11)]
            if patch.size > 0:
                d_val = float(np.median(patch))
                if 0.35 <= d_val <= 60.0:
                    person_depths[(tid, f1)] = d_val
        if f1 % 60 == 1:
            print(f"  [Depth] frame {f1} ({time.time() - t_loop:.1f}s elapsed)", flush=True)
    cap.release()
    print(f"[mocap_extract] Metric depth finished in {time.time() - t_loop:.1f}s ({len(person_depths)} person samples)", flush=True)
    return person_depths, floor_depths


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.model_cache).resolve() if args.model_cache else (Path(__file__).resolve().parent / "_models")
    cut_starts = {1}
    if args.cuts.strip():
        for tok in args.cuts.split(","):
            tok = tok.strip()
            if tok.isdigit():
                cut_starts.add(int(tok))

    t_all = time.time()
    # Share the cross-process GPU semaphore lock with Blender EEVEE so 4-6 concurrent clips never OOM VRAM!
    gpu_ctx = acquire_gpu_slot() if args.device == "cuda" else nullcontext(0)
    with gpu_ctx as _gpu_slot:
        if args.device == "cuda":
            print(f"[mocap_extract] Acquired GPU slot #{_gpu_slot} for RTMW3D-X CUDA pass.", flush=True)
        raw_frames, meta = run_rtmw3d_pass(args.video, device=args.device, max_frames=args.max_frames)
    w, h, n_frames = meta["width"], meta["height"], meta["frames"]
    ranked = link_tracks_across_video(raw_frames, cut_starts, w, h)
    print(f"[mocap_extract] Linked {len(ranked)} persistent tracks (>=4 frames).", flush=True)

    # Save person_boxes.json for Blender's background-masked 3D camera tracker!
    person_boxes_by_frame = {}
    for f0, dets in enumerate(raw_frames):
        person_boxes_by_frame[str(f0 + 1)] = [
            [round(v, 1) for v in d["bbox"]] for d in dets
        ]
    boxes_path = out_dir / "person_boxes.json"
    boxes_path.write_text(json.dumps({"meta": meta, "boxes": person_boxes_by_frame}, indent=2), encoding="utf-8")

    # Dedicated MediaPipe 3D Hand refinement on top hero tracks
    refined_hands = {}
    if not args.no_hand_refine and ranked:
        refined_hands = run_mediapipe_hand_refinement(
            args.video, ranked, max_hand_tracks=args.max_hand_tracks, cache_dir=cache_dir, max_frames=args.max_frames
        )

    # Metric depth pass (Depth-Anything-V2-Metric on CUDA — also guarded by shared GPU lock!)
    depth_ctx = acquire_gpu_slot() if (args.device == "cuda" and args.depth_domain != "none") else nullcontext(0)
    with depth_ctx:
        person_depths, floor_depths = run_depth_anything_pass(
            args.video, ranked, domain=args.depth_domain, size=args.depth_size,
            stride=max(1, args.depth_stride), device=args.device, max_frames=args.max_frames
        )

    # Build smoothed per-track output (keep top 28 tracks so ALL close-up S1 & S2 crowd guests are preserved!)
    FACE_KEY_IDXS = (31, 50, 23, 39, 71, 77)  # chin, nose_bridge, r_jaw, l_jaw, r_mouth, l_mouth (COCO-WholeBody 23..90)
    out_tracks = []
    for rank_idx, (prom, tid, med_h, med_cx, fdict) in enumerate(ranked[:28]):
        f_list = sorted(fdict.keys())
        f_min, f_max = f_list[0], f_list[-1]
        span = f_max - f_min + 1

        k3d_arr = np.zeros((span, 133, 3), dtype=np.float64)
        k2d_arr = np.zeros((span, 133, 2), dtype=np.float64)
        sc_arr = np.zeros((span, 133), dtype=np.float64)
        depth_arr = np.zeros((span,), dtype=np.float64)
        valid_body = np.zeros((span,), dtype=bool)
        valid_depth = np.zeros((span,), dtype=bool)

        for f1, det in fdict.items():
            idx = f1 - f_min
            k3d_arr[idx] = det["k3d"]
            k2d_arr[idx] = det["k2d"]
            sc_arr[idx] = det["scores"]
            valid_body[idx] = True
            if (tid, f1) in person_depths:
                depth_arr[idx] = person_depths[(tid, f1)]
                valid_depth[idx] = True

        # Smooth 3D body & 2D pixels within track span (Gaussian 7-frame window, preserving crisp actions!)
        k3d_sm = _smooth_nd(k3d_arr, valid_body, win=7)
        k2d_sm = _smooth_nd(k2d_arr, valid_body, win=5)
        if valid_depth.sum() >= 1:
            depth_sm = _smooth_series_1d(depth_arr, valid_depth, win=9)
        else:
            # Anthropometric pinhole fallback (f_px ~ 1.0 * width, shoulder-to-hip ~ 0.52m)
            f_px = float(w)
            est = []
            for idx in range(span):
                if valid_body[idx]:
                    sh_mid = 0.5 * (k2d_sm[idx, 5] + k2d_sm[idx, 6])
                    hp_mid = 0.5 * (k2d_sm[idx, 11] + k2d_sm[idx, 12])
                    th_px = max(20.0, float(np.linalg.norm(sh_mid - hp_mid)))
                    est.append(f_px * 0.52 / th_px)
                else:
                    est.append(4.0)
            depth_sm = _smooth_series_1d(np.array(est, dtype=np.float64), valid_body, win=9)

        # Compact per-frame records (store 17 body + 6 feet + key face 5-pt + hand kinematics!)
        frames_out = {}
        for idx in range(span):
            f1 = f_min + idx
            if not valid_body[idx]:
                continue
            p3 = k3d_sm[idx]
            p2 = k2d_sm[idx]
            sc = sc_arr[idx]

            # Fuse hand kinematics: prefer MediaPipe 3D cropped hand if available, else RTMW3D 21-pt hand
            hands_f = {}
            for side, h_slice in (("L", slice(91, 112)), ("R", slice(112, 133))):
                if (tid, f1, side) in refined_hands:
                    hands_f[side] = refined_hands[(tid, f1, side)]
                else:
                    # RTMW3D 3D coords: X=right, Y=depth, Z=up (already matches our convention!)
                    h_pts = p3[h_slice]
                    h_kin = extract_hand_kinematics_from_21(h_pts, is_left=(side == "L"))
                    h_kin["source"] = "rtmw3d"
                    h_kin["mean_conf"] = round(float(np.mean(sc[h_slice])), 3)
                    hands_f[side] = h_kin

            frames_out[str(f1)] = {
                "bbox": [round(v, 1) for v in fdict[f1]["bbox"]],
                "depth_m": round(float(depth_sm[idx]), 4),
                "body_3d": [[round(float(x), 4) for x in p3[ki]] for ki in range(23)],  # 0..16 body + 17..22 feet
                "body_2d": [[round(float(x), 2) for x in p2[ki]] for ki in range(23)],
                "body_conf": [round(float(sc[ki]), 3) for ki in range(23)],
                "face_3d": [[round(float(x), 4) for x in p3[ki]] for ki in FACE_KEY_IDXS],
                "face_2d": [[round(float(x), 2) for x in p2[ki]] for ki in FACE_KEY_IDXS],
                "hands": hands_f,
            }

        out_tracks.append({
            "track_id": tid,
            "rank": rank_idx + 1,
            "frame_start": f_min,
            "frame_end": f_max,
            "num_frames": len(frames_out),
            "median_height_frac": round(med_h / max(1.0, h), 4),
            "median_u": round(med_cx / max(1.0, w), 4),
            "median_depth_m": round(float(np.median(depth_sm)), 3),
            "frames": frames_out,
        })

    mocap_path = out_dir / "mocap_raw.json"
    mocap_doc = {
        "schema": "wm_mocap_v6.0",
        "meta": meta,
        "cuts": sorted(cut_starts),
        "floor_depths_m": {str(k): round(v, 4) for k, v in sorted(floor_depths.items())},
        "tracks": out_tracks,
    }
    mocap_path.write_text(json.dumps(mocap_doc, ensure_ascii=False), encoding="utf-8")
    print(
        f"MOCAP_EXTRACT_OK | frames={n_frames} | tracks={len(out_tracks)} | "
        f"elapsed={time.time() - t_all:.1f}s | out={mocap_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
