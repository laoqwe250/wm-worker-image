"""
camera_solver_v12.py  (V12.5 Dynamic-Camera Solver: 3-tier motion classifier + tiered smoother + VGGT backend)
=============================================================================================================

Produces `camera_track_v12.json` (schema `wm_camera_track_v12.0`), a DROP-IN replacement for the
`wm_camera_track_v6.0` file written by `blender_camera_track.py`: identical `camera_frames` keys
({"loc", "euler" (XYZ), "matrix" (4x4 cam-to-world), "focal_mm", "sensor_width_mm"}) so
`mocap_retarget.apply_camera_track_to_scene(doc)` / `lift_track_to_world(...)` consume it unchanged.
Extra per-shot fields: `motion_class`, `camera_sign_flips_before`, `camera_sign_flips_after`,
`backend`, `scale_source`, `rot_range_deg`, `trans_range_m`, `max_cam_drot_deg_before/after`, `smoothing`.

Conventions (identical to blender_camera_track.py / mocap_retarget.py)
  * World: Blender Z-up, ground plane Z = 0, metres.
  * Blender camera: looks along local -Z, local +Y up.  Canonical static camera:
    loc (0, 0, cam_h), euler XYZ (pi/2, 0, 0)  -> looking along world +Y.
  * Frames are 1-based; `cuts` are 1-based shot START frames.  Smoothing NEVER crosses a cut
    (every shot is solved & smoothed independently; cut frames stay hard cuts, no blending).

1) 3-tier camera motion classifier + tiered smoother (pure numpy, works on ANY track)
  STATIC          rot range < 0.6 deg AND translation range < 1.5 % of median scene depth
                  -> every frame locked to the robust median pose (bit-identical frames).
  PAN_TILT        rotation significant, translation < 2 % of scene depth
                  -> position fixed to the median; rotation: quaternion-continuous, Hampel de-spike,
                     per-frame rate limit, zero-phase Savitzky-Golay with adaptive window escalation.
  DOLLY_HANDHELD  -> zero-phase SG on position + rotation (Hampel jitter removal, rate limit,
                     adaptive window escalation -> cubic/quadratic/linear fit fallback) until
                     `count_camera_sign_flips == 0`.
  Metric `count_camera_sign_flips(track)`: number of frames where any per-axis velocity
  (body-frame angular rate in deg/frame, or world translational velocity in m/frame) reverses sign
  while BOTH neighbouring magnitudes exceed the noise floor (0.015 deg/f, 0.5 mm/f).
  A smooth genuine reversal passes through ~0 velocity and is therefore not counted; jitter is.

2) VGGT backend (RTX 4090)  -- Visual Geometry Grounded Transformer (Wang et al., CVPR 2025)
  API verified against https://github.com/facebookresearch/vggt (README + vggt/models/vggt.py,
  vggt/utils/pose_enc.py, vggt/utils/load_fn.py on `main`, fetched 2026-12-05):
      from vggt.models.vggt import VGGT
      from vggt.utils.pose_enc import pose_encoding_to_extri_intri
      model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda")
      with torch.no_grad():
          with torch.autocast("cuda", dtype=bf16):  agg, ps_idx = model.aggregator(images[None])
          pose_enc = model.camera_head(agg)[-1]                       # [B,S,9] absT_quaR_FoV
          extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
          depth, depth_conf = model.depth_head(agg, images, ps_idx)   # [B,S,H,W,1], [B,S,H,W]
  Extrinsics are OpenCV camera-from-world ([R|t], x right, y down, z forward), world = first frame.
  Preprocessing replicates `load_and_preprocess_images(mode="crop")` on in-memory numpy frames:
  width -> 518 px, height -> round(h*518/w/14)*14, centre-crop height to <= 518, RGB in [0,1].
  Conversion: cam-to-world = inv([R|t]); OpenCV cam axes -> Blender cam axes via diag(1,-1,-1);
  VGGT world -> Blender Z-up world using MoGe-2 `ground_plane` pitch/roll (first keyframe placed at
  (0,0,cam_height_m), yaw 0 -> looking +Y); metric scale = MoGe `bg_depth_percentiles_m.p50` /
  median VGGT background depth (person boxes from mocap tracks masked out, conf >= frame median).
  Loud fallbacks (printed): level camera at 1.6 m; median background depth assumed 5.5 m.

  LICENSING (verified 2026-12-05):
    * Code (github.com/facebookresearch/vggt, LICENSE.txt "VGGT License v1", 2025-07-29): commercial
      use permitted EXCEPT military applications.
    * Checkpoint `facebook/VGGT-1B`: Hugging Face model card `license: cc-by-nc-4.0`  -> NON-COMMERCIAL.
    * Checkpoint `facebook/VGGT-1B-Commercial`: gated (application form, auto-approval, HF login
      required) and licensed for commercial use.
    => Commercial jobs: `--license-mode commercial` + `--vggt-model facebook/VGGT-1B-Commercial`
       (HF token on the worker) or `--backend blender-json`.  `--license-mode commercial` with a
       non-commercial checkpoint raises (explicit vggt) or falls back loudly to blender-json (auto).

  MegaSaM is intentionally NOT integrated: it needs compiled DROID-SLAM CUDA extensions plus extra
  depth/flow models and costs minutes per shot; VGGT is a single feed-forward pass (~1 s / 48 frames).

House rules: zero silent fallback.  `--backend vggt` raises RuntimeError if torch / CUDA / vggt is
missing; `--backend auto` prints which backend ran and why.  No bare `except: pass`.

CLI
  Mode A (no GPU, universal):
    python camera_solver_v12.py --from-camera-track camera_track.json --out camera_track_v12.json [--cuts 1,121]
  Mode B (video):
    python camera_solver_v12.py --video in.mp4 --mocap mocap_raw.json --out camera_track_v12.json \
        --backend auto|vggt|blender-json [--camera-track camera_track.json] \
        [--vggt-model facebook/VGGT-1B] [--max-keyframes 48] [--license-mode noncommercial|commercial]
  Exit codes: 0 OK, 2 usage/backend error, 3 strict red-line failure (sign flips after smoothing > 0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SCHEMA = "wm_camera_track_v12.0"
D_CV2BL = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes <-> Blender camera axes (self-inverse)

STATIC, PAN_TILT, DOLLY = "STATIC", "PAN_TILT", "DOLLY_HANDHELD"
DEFAULT_SCENE_DEPTH_M = 5.5   # blender_camera_track.py normalises median bundle distance to 5.5 m
DEFAULT_CAM_H_M = 1.6


def _log(msg: str):
    print(f"[camera_v12] {msg}", flush=True)


# ============================================================================================
# Rotation utilities (batched numpy, quaternions are w, x, y, z)
# ============================================================================================
def rotmat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    q = np.empty((len(R), 4))
    for i, m in enumerate(R):
        t = m[0, 0] + m[1, 1] + m[2, 2]
        if t > 0.0:
            s = math.sqrt(t + 1.0) * 2.0
            q[i] = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q[i] = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q[i] = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q[i] = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def quat_to_rotmat(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    q = q / np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_make_continuous(q) -> np.ndarray:
    q = np.array(q, dtype=np.float64).reshape(-1, 4)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0.0:
            q[i] = -q[i]
    return q


def rotvec_from_rotmat(R) -> np.ndarray:
    q = rotmat_to_quat(R)
    q[q[:, 0] < 0] *= -1.0
    v = q[:, 1:]
    s = np.linalg.norm(v, axis=1)
    ang = 2.0 * np.arctan2(s, q[:, 0])
    out = np.where((s > 1e-12)[:, None], v * (ang / np.maximum(s, 1e-12))[:, None], 2.0 * v)
    return out


def rotmat_from_rotvec(r) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64).reshape(-1, 3)
    a = np.linalg.norm(r, axis=1)
    half = 0.5 * a
    k = np.where(a > 1e-12, np.sin(half) / np.maximum(a, 1e-12), 0.5)
    q = np.concatenate([np.cos(half)[:, None], r * k[:, None]], axis=1)
    return quat_to_rotmat(q)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def rotmat_from_euler_xyz(e) -> np.ndarray:
    """Blender 'XYZ' Euler: R = Rz(z) @ Ry(y) @ Rx(x)."""
    E = np.asarray(e, dtype=np.float64).reshape(-1, 3)
    return np.stack([rot_z(z) @ rot_y(y) @ rot_x(x) for x, y, z in E])


def euler_xyz_from_rotmat(R) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    sy = np.clip(-R[:, 2, 0], -1.0, 1.0)
    y = np.arcsin(sy)
    cy = np.cos(y)
    reg = np.abs(cy) > 1e-6
    x = np.where(reg, np.arctan2(R[:, 2, 1], R[:, 2, 2]), np.arctan2(-R[:, 1, 2], R[:, 1, 1]))
    z = np.where(reg, np.arctan2(R[:, 1, 0], R[:, 0, 0]), 0.0)
    return np.stack([x, y, z], axis=1)


def unwrap_euler_seq(E) -> np.ndarray:
    E = np.array(E, dtype=np.float64)
    for i in range(1, len(E)):
        d = E[i] - E[i - 1]
        E[i] -= 2.0 * math.pi * np.round(d / (2.0 * math.pi))
    return E


def quat_slerp(q0, q1, t: float) -> np.ndarray:
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th)


def robust_mean_rotation(R) -> np.ndarray:
    """Markley quaternion average -> outlier rejection -> per-axis median refinement in tangent space."""
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    q = rotmat_to_quat(R)

    def _eig_mean(qs):
        M = qs.T @ qs
        w, V = np.linalg.eigh(M)
        return V[:, int(np.argmax(w))]

    qm = _eig_mean(q)
    Rm = quat_to_rotmat(qm)[0]
    rel = rotvec_from_rotmat(np.einsum("ji,njk->nik", Rm, R))
    ang = np.linalg.norm(rel, axis=1)
    keep = ang <= max(3.0 * float(np.median(ang)), 1e-9)
    if keep.sum() >= max(1, len(R) // 2):
        Rm = quat_to_rotmat(_eig_mean(q[keep]))[0]
        rel = rotvec_from_rotmat(np.einsum("ji,njk->nik", Rm, R))
    Rm = Rm @ rotmat_from_rotvec(np.median(rel, axis=0))[0]
    return Rm


# ============================================================================================
# Signal utilities
# ============================================================================================
def _odd_at_most(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n - 1


def savgol_np(x, window: int, order: int) -> np.ndarray:
    """Zero-phase Savitzky-Golay (least-squares polynomial) along axis 0; edges = polynomial fit of
    the first/last window (equivalent to scipy.signal.savgol_filter(mode='interp'))."""
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    X = x[:, None] if squeeze else x
    N = len(X)
    window = min(_odd_at_most(window), _odd_at_most(N))
    if N < 2 or window <= order:
        return x.copy()
    half = window // 2
    t = np.arange(-half, half + 1, dtype=np.float64)
    A = np.vander(t, order + 1, increasing=True)
    pinv = np.linalg.pinv(A)
    c0 = pinv[0]
    out = np.empty_like(X)
    from numpy.lib.stride_tricks import sliding_window_view
    for k in range(X.shape[1]):
        col = X[:, k]
        win = sliding_window_view(col, window)
        out[half:N - half, k] = win @ c0
        out[:half, k] = A[:half] @ (pinv @ col[:window])
        out[N - half:, k] = A[half + 1:] @ (pinv @ col[N - window:])
    return out[:, 0] if squeeze else out


def polyfit_np(x, deg: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    X = x[:, None] if squeeze else x
    N = len(X)
    deg = max(0, min(int(deg), N - 1))
    t = np.linspace(-1.0, 1.0, N) if N > 1 else np.zeros(1)
    A = np.vander(t, deg + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(A, X, rcond=None)
    out = A @ coef
    return out[:, 0] if squeeze else out


def hampel_np(x, window: int = 7, n_sigmas: float = 3.5) -> np.ndarray:
    """Outlier (spike) replacement by moving median; vectorised with edge padding."""
    x = np.asarray(x, dtype=np.float64)
    squeeze = x.ndim == 1
    X = (x[:, None] if squeeze else x).copy()
    N = len(X)
    if N < 3:
        return x.copy()
    window = max(3, min(_odd_at_most(window), _odd_at_most(N)))
    half = window // 2
    from numpy.lib.stride_tricks import sliding_window_view
    for k in range(X.shape[1]):
        col = X[:, k]
        pad = np.pad(col, half, mode="edge")
        win = sliding_window_view(pad, window)
        med = np.median(win, axis=1)
        mad = 1.4826 * np.median(np.abs(win - med[:, None]), axis=1)
        bad = np.abs(col - med) > n_sigmas * np.maximum(mad, 1e-9)
        bad &= np.abs(col - med) > 1e-9
        col[bad] = med[bad]
        X[:, k] = col
    return X[:, 0] if squeeze else X


def rate_limit_positions(P, max_step_m: float) -> np.ndarray:
    P = np.array(P, dtype=np.float64)
    for i in range(1, len(P)):
        d = P[i] - P[i - 1]
        n = float(np.linalg.norm(d))
        if n > max_step_m > 0:
            P[i] = P[i - 1] + d * (max_step_m / n)
    return P


def rate_limit_quats(q, max_step_deg: float) -> np.ndarray:
    q = quat_make_continuous(q)
    lim = math.radians(max_step_deg)
    for i in range(1, len(q)):
        d = float(np.clip(abs(np.dot(q[i], q[i - 1])), -1.0, 1.0))
        ang = 2.0 * math.acos(d)
        if ang > lim > 0:
            q[i] = quat_slerp(q[i - 1], q[i], lim / ang)
    return quat_make_continuous(q)


# ============================================================================================
# Metrics
# ============================================================================================
def _velocities(P, R):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    if len(P) < 2:
        return np.zeros((0, 3)), np.zeros((0, 3))
    vt = np.diff(P, axis=0)
    rel = np.einsum("nji,njk->nik", R[:-1], R[1:])          # body-frame relative rotation
    vr = np.degrees(rotvec_from_rotmat(rel))                  # deg / frame (x=tilt, y=pan, z=roll)
    return vt, vr


def _flip_mask(V, floor: float) -> np.ndarray:
    if len(V) < 2:
        return np.zeros(0, dtype=bool)
    a, b = V[:-1], V[1:]
    m = (a * b < 0.0) & (np.abs(a) > floor) & (np.abs(b) > floor)
    return m.any(axis=1)


def _flips_arrays(P, R, rot_floor_deg=0.015, trans_floor_m=0.0005, parts=("t", "r")) -> int:
    vt, vr = _velocities(P, R)
    m = np.zeros(max(0, len(vt) - 1), dtype=bool)
    if "t" in parts:
        m |= _flip_mask(vt, trans_floor_m)
    if "r" in parts:
        m |= _flip_mask(vr, rot_floor_deg)
    return int(m.sum())


def max_cam_drot_deg(R) -> float:
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    if len(R) < 2:
        return 0.0
    _, vr = _velocities(np.zeros((len(R), 3)), R)
    return float(np.degrees(np.linalg.norm(np.radians(vr), axis=1)).max())


def count_camera_sign_flips(track, rot_floor_deg: float = 0.015, trans_floor_m: float = 0.0005,
                            segments=None) -> int:
    """Number of frames where any per-axis angular (body-frame, deg/frame) or translational
    (world, m/frame) velocity reverses sign while both neighbouring magnitudes exceed the floor.

    `track` may be a camera-track doc (dict with `camera_frames`; its `shots` define segments so
    velocities never span a hard cut) or a tuple `(P[N,3], R[N,3,3])`.  `segments` optional list of
    (start_idx, end_idx_inclusive) index ranges into the arrays (or frame ranges for a doc)."""
    if isinstance(track, dict):
        frames, P, R, _, _ = track_doc_to_arrays(track)
        if segments is None:
            segs = []
            for sh in track.get("shots") or []:
                idx = [i for i, f in enumerate(frames) if sh["frame_start"] <= f <= sh["frame_end"]]
                if idx:
                    segs.append((idx[0], idx[-1]))
            segments = segs or [(0, len(frames) - 1)]
        else:
            segs = []
            for fa, fb in segments:  # frame ranges -> index ranges
                idx = [i for i, f in enumerate(frames) if int(fa) <= f <= int(fb)]
                if idx:
                    segs.append((idx[0], idx[-1]))
            segments = segs
    else:
        P, R = track
        P = np.asarray(P, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        if segments is None:
            segments = [(0, len(P) - 1)]
    total = 0
    for a, b in segments:
        total += _flips_arrays(P[a:b + 1], R[a:b + 1], rot_floor_deg, trans_floor_m)
    return total


# ============================================================================================
# Classifier + tiered smoother
# ============================================================================================
def _ranges(P, R, window: int):
    """Robust motion extents measured on a heavily low-passed copy (jitter does not count)."""
    N = len(P)
    w = max(3, min(_odd_at_most(max(9, N // 3)), _odd_at_most(N), window))
    Ps = savgol_np(hampel_np(P), w, 1) if N >= 3 else P
    Rm = robust_mean_rotation(R)
    rel = rotvec_from_rotmat(np.einsum("ji,njk->nik", Rm, R))
    rel_s = savgol_np(hampel_np(rel), w, 1) if N >= 3 else rel
    prc = lambda X: np.percentile(X, 97.5, axis=0) - np.percentile(X, 2.5, axis=0)
    trans_range = float(np.linalg.norm(prc(Ps)))
    rot_range = float(np.degrees(np.linalg.norm(prc(rel_s))))
    return rot_range, trans_range


def classify_camera_motion(P, R, scene_depth_m: float = DEFAULT_SCENE_DEPTH_M,
                           static_rot_deg: float = 0.6, static_trans_frac: float = 0.015,
                           pan_trans_frac: float = 0.02):
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    if len(P) < 3:
        return STATIC, {"rot_range_deg": 0.0, "trans_range_m": 0.0, "scene_depth_m": scene_depth_m}
    rot_range, trans_range = _ranges(P, R, window=10 ** 6)
    depth = max(0.5, float(scene_depth_m))
    if rot_range < static_rot_deg and trans_range < static_trans_frac * depth:
        label = STATIC
    elif trans_range < pan_trans_frac * depth:
        label = PAN_TILT
    else:
        label = DOLLY
    return label, {"rot_range_deg": round(rot_range, 4), "trans_range_m": round(trans_range, 5),
                   "scene_depth_m": round(depth, 3),
                   "thresholds": {"static_rot_deg": static_rot_deg,
                                  "static_trans_m": round(static_trans_frac * depth, 5),
                                  "pan_trans_m": round(pan_trans_frac * depth, 5)}}


def _escalate(X, check, w0: int, order: int = 2):
    """Smooth X with zero-phase SG, growing the window until check(Xs)==0; then poly 3/2/1 fallback."""
    N = len(X)
    log = []
    wmax = _odd_at_most(N)
    w = max(order + 3, _odd_at_most(w0) if w0 % 2 else w0 + 1)
    Xs = X
    while N >= order + 3:
        we = min(w, wmax)
        Xs = savgol_np(X, we, order)
        fl = check(Xs)
        log.append(f"sg{we}:{fl}")
        if fl == 0:
            return Xs, log
        if we >= wmax:
            break
        w = int(w * 1.6) | 1
    for deg in (3, 2, 1):
        if N > deg:
            Xs = polyfit_np(X, deg)
            fl = check(Xs)
            log.append(f"poly{deg}:{fl}")
            if fl == 0:
                return Xs, log
    return Xs, log


def gaussian_smooth_np(x, sigma: float) -> np.ndarray:
    """Zero-phase Gaussian smoothing (positive kernel => variation-diminishing: cannot create new
    velocity sign changes, no SG ringing).  Edges: linear extrapolation of a local LSQ line."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 3 or sigma <= 0:
        return x.copy()
    L = int(math.ceil(4.0 * sigma))
    k = np.exp(-0.5 * (np.arange(-L, L + 1) / sigma) ** 2)
    k /= k.sum()
    m = min(N, max(5, int(round(2 * sigma)) + 1))
    t = np.arange(m, dtype=np.float64)
    a1, a0 = np.polyfit(t, x[:m], 1)
    b1, b0 = np.polyfit(t, x[N - m:], 1)
    left = a0 + a1 * np.arange(-L, 0)
    right = b0 + b1 * (m - 1 + np.arange(1, L + 1))
    xp = np.concatenate([left, x, right])
    return np.convolve(xp, k, mode="valid")


def _ladder(N: int, w0: int):
    steps = []
    if N >= 5:
        steps.append(("sg", min(_odd_at_most(max(5, w0)), _odd_at_most(N))))
    s = 1.5
    while s <= max(1.5, N / 2.0):
        steps.append(("gauss", round(s, 2)))
        s *= 1.5
    steps += [("poly", 3), ("poly", 2), ("poly", 1)]
    return steps


def _apply_step(col, step):
    kind, p = step
    if kind == "sg":
        return savgol_np(col, p, 2)
    if kind == "gauss":
        return gaussian_smooth_np(col, p)
    return polyfit_np(col, p)


def _flips_1d(v, floor: float) -> int:
    if len(v) < 2:
        return 0
    a, b = v[:-1], v[1:]
    return int(((a * b < 0) & (np.abs(a) > floor) & (np.abs(b) > floor)).sum())


def _smooth_axes_adaptive(X, floor: float, w0: int, start=None):
    """Per-axis independent escalation: lightest ladder step whose per-axis velocity has 0 flips."""
    X = np.asarray(X, dtype=np.float64)
    N, K = X.shape
    ladder = _ladder(N, w0)
    start = start or [0] * K
    out = np.empty_like(X)
    chosen = []
    for k in range(K):
        idx = min(start[k], len(ladder) - 1)
        while True:
            col = _apply_step(X[:, k], ladder[idx])
            if _flips_1d(np.diff(col), floor) == 0 or idx == len(ladder) - 1:
                break
            idx += 1
        out[:, k] = col
        chosen.append(idx)
    return out, chosen, ladder


def _fmt_steps(chosen, ladder, axes="xyz"):
    return " ".join(f"{a}:{ladder[i][0]}{ladder[i][1]}" for a, i in zip(axes, chosen))


def smooth_shot(P, R, label: str, fps: float = 30.0, rot_floor_deg: float = 0.015,
                trans_floor_m: float = 0.0005, max_rot_step_deg: float = 20.0, max_trans_step_m: float = 0.5):
    """Tiered smoother for ONE shot (never call across a cut).  Returns (P_s, R_s, info).

    Rotation: quaternion-continuous -> Hampel de-spike -> per-frame rate limit (outlier guard) ->
    world-frame rotation vector about the robust mean -> per-axis zero-phase ladder
    [SG(w0, order 2) -> Gaussian sigma 1.5, 2.25, ... -> poly 3/2/1], escalated until the official
    body-rate sign-flip metric is 0.  Position (DOLLY only): same per-axis ladder in world XYZ."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    R = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    N = len(P)
    info = {"class": label}
    if N == 0:
        return P, R, info
    if label == STATIC or N < 3:
        p0 = np.median(P, axis=0)
        R0 = robust_mean_rotation(R)
        info["method"] = "lock_robust_median_pose"
        return np.repeat(p0[None], N, axis=0), np.repeat(R0[None], N, axis=0), info

    w0 = max(5, int(round(fps * 0.5)))
    I3 = np.repeat(np.eye(3)[None], N, axis=0)
    Z3 = np.zeros((N, 3))

    # ---- rotation
    q = quat_make_continuous(rotmat_to_quat(R))
    q = hampel_np(q, window=7, n_sigmas=3.5)
    q = rate_limit_quats(q / np.linalg.norm(q, axis=1, keepdims=True), max_rot_step_deg)
    Rc = quat_to_rotmat(q)
    R_ref = robust_mean_rotation(Rc)
    r = rotvec_from_rotmat(np.einsum("nij,kj->nik", Rc, R_ref))      # Rc = exp(r) @ R_ref
    rlog = []
    R_s = None
    if np.linalg.norm(r, axis=1).max() < math.radians(150.0):
        start = [0, 0, 0]
        floor_axis = math.radians(rot_floor_deg) * 0.7
        for _ in range(64):
            r_s, chosen, ladder = _smooth_axes_adaptive(r, floor_axis, w0, start)
            cand = np.einsum("nij,jk->nik", rotmat_from_rotvec(r_s), R_ref)
            fl = _flips_arrays(Z3, cand, rot_floor_deg, trans_floor_m, parts=("r",))
            rlog.append(f"[{_fmt_steps(chosen, ladder)}]:{fl}")
            if fl == 0:
                R_s = cand
                break
            if all(c >= len(ladder) - 1 for c in chosen):
                break
            # escalate the low-motion (noise) axes first; the dominant pan/tilt axis last
            rng_ax = np.ptp(r, axis=0)
            dom = int(np.argmax(rng_ax))
            others = [k for k in range(3) if k != dom and chosen[k] < len(ladder) - 1]
            start = list(chosen)
            if others:
                for k in others:
                    start[k] += 1
            else:
                start[dom] = min(chosen[dom] + 1, len(ladder) - 1)
    else:
        rlog.append("rotation span >150deg about mean -> joint quaternion escalation")
    if R_s is None:
        def _rcheck(qs):
            return _flips_arrays(Z3, quat_to_rotmat(qs), rot_floor_deg, trans_floor_m, parts=("r",))
        qs, qlog = _escalate(q, _rcheck, w0, order=2)
        rlog += ["joint_quat:"] + qlog
        R_s = quat_to_rotmat(qs)
    info["rot_smoothing"] = rlog

    if label == PAN_TILT:
        p0 = np.median(P, axis=0)
        info["method"] = "fixed_median_position+per_axis_zero_phase_rotation"
        return np.repeat(p0[None], N, axis=0), R_s, info

    # ---- DOLLY_HANDHELD position (per-axis flips == official translational metric)
    Pc = rate_limit_positions(hampel_np(P, window=7, n_sigmas=3.5), max_trans_step_m)
    P_s, chosen, ladder = _smooth_axes_adaptive(Pc, trans_floor_m, w0)
    fl = _flips_arrays(P_s, I3, rot_floor_deg, trans_floor_m, parts=("t",))
    info["pos_smoothing"] = [f"[{_fmt_steps(chosen, ladder)}]:{fl}"]
    info["method"] = "per_axis_zero_phase_position+rotation"
    return P_s, R_s, info


# ============================================================================================
# Track doc IO
# ============================================================================================
def track_doc_to_arrays(doc: dict):
    cf = doc.get("camera_frames") or {}
    if not cf:
        raise ValueError("camera track has no `camera_frames`")
    frames = sorted(int(k) for k in cf.keys())
    P = np.array([cf[str(f)]["loc"] for f in frames], dtype=np.float64)
    Rl = []
    for f in frames:
        e = cf[str(f)]
        if "matrix" in e:
            Rl.append(np.asarray(e["matrix"], dtype=np.float64)[:3, :3])
        else:
            Rl.append(rotmat_from_euler_xyz(e["euler"])[0])
    R = np.stack(Rl)
    # Re-orthonormalise (rounded JSON matrices)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    focal = np.array([float(cf[str(f)].get("focal_mm", 42.0)) for f in frames])
    sensor = np.array([float(cf[str(f)].get("sensor_width_mm", 36.0)) for f in frames])
    return frames, P, R, focal, sensor


def parse_cuts(s) -> list:
    if s is None:
        return []
    if isinstance(s, (list, tuple)):
        return sorted({int(v) for v in s})
    out = set()
    for tok in str(s).replace(";", ",").split(","):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return sorted(out)


def segments_from_cuts(frames: list, cuts: list) -> list:
    """Return list of (frame_start, frame_end) from 1-based shot start frames."""
    f_lo, f_hi = frames[0], frames[-1]
    starts = sorted({f_lo} | {c for c in cuts if f_lo < c <= f_hi})
    return [(s, (starts[i + 1] - 1) if i + 1 < len(starts) else f_hi) for i, s in enumerate(starts)]


def detect_pose_jumps(frames, P, R, min_jump_m: float = 0.3, min_jump_deg: float = 5.0, k: float = 8.0) -> list:
    vt, vr = _velocities(P, R)
    if len(vt) == 0:
        return []
    st = np.linalg.norm(vt, axis=1)
    sr = np.linalg.norm(vr, axis=1)
    jt = st > max(min_jump_m, k * float(np.median(st)))
    jr = sr > max(min_jump_deg, k * float(np.median(sr)))
    return [frames[i + 1] for i in np.nonzero(jt | jr)[0]]


def build_camera_frames(frames, P, R, focal, sensor) -> dict:
    E = unwrap_euler_seq(euler_xyz_from_rotmat(R))
    out = {}
    for i, f in enumerate(frames):
        M = np.eye(4)
        M[:3, :3] = R[i]
        M[:3, 3] = P[i]
        out[str(int(f))] = {
            "loc": [round(float(v), 5) for v in P[i]],
            "euler": [round(float(v), 6) for v in E[i]],
            "matrix": [[round(float(x), 6) for x in row] for row in M],
            "focal_mm": round(float(focal[i]), 4),
            "sensor_width_mm": round(float(sensor[i]), 4),
        }
    return out


def solve_shots(frames, P, R, focal, sensor, segments, *, backend: str, scale_source,
                base_shots=None, scene_depth_m: float = DEFAULT_SCENE_DEPTH_M, fps: float = 30.0,
                params: dict | None = None):
    """Classify + smooth every shot independently; returns (shots_out, P_out, R_out)."""
    params = params or {}
    rf = params.get("rot_floor_deg", 0.015)
    tf = params.get("trans_floor_m", 0.0005)
    P_out = P.copy()
    R_out = R.copy()
    shots_out = []
    idx_of = {f: i for i, f in enumerate(frames)}
    base_by_start = {int(s.get("frame_start", -1)): s for s in (base_shots or [])}
    for si, (fs, fe) in enumerate(segments):
        idx = [idx_of[f] for f in frames if fs <= f <= fe]
        if not idx:
            continue
        a, b = idx[0], idx[-1]
        Ps, Rs = P[a:b + 1], R[a:b + 1]
        label, stats = classify_camera_motion(
            Ps, Rs, scene_depth_m, params.get("static_rot_deg", 0.6),
            params.get("static_trans_frac", 0.015), params.get("pan_trans_frac", 0.02))
        flips_before = _flips_arrays(Ps, Rs, rf, tf)
        drot_before = max_cam_drot_deg(Rs)
        P2, R2, info = smooth_shot(Ps, Rs, label, fps, rf, tf,
                                   params.get("max_rot_step_deg", 20.0), params.get("max_trans_step_m", 0.5))
        flips_after = _flips_arrays(P2, R2, rf, tf)
        P_out[a:b + 1], R_out[a:b + 1] = P2, R2
        sh = dict(base_by_start.get(fs, {}))
        sh.pop("frames", None)
        sh.update({
            "frame_start": int(fs), "frame_end": int(fe),
            "focal_mm": round(float(np.median(focal[a:b + 1])), 4),
            "sensor_width_mm": round(float(np.median(sensor[a:b + 1])), 4),
            "motion_class": label,
            "camera_sign_flips_before": int(flips_before),
            "camera_sign_flips_after": int(flips_after),
            "max_cam_drot_deg_before": round(drot_before, 4),
            "max_cam_drot_deg_after": round(max_cam_drot_deg(R2), 4),
            "backend": backend,
            "scale_source": scale_source[si] if isinstance(scale_source, list) else scale_source,
            "rot_range_deg": stats["rot_range_deg"],
            "trans_range_m": stats["trans_range_m"],
            "scene_depth_m": stats["scene_depth_m"],
            "smoothing": info,
        })
        sh.setdefault("solve_method", backend)
        sh.setdefault("reprojection_error_px", -1.0)
        sh.setdefault("tracked_markers", 0)
        _log(f"shot {fs}-{fe}: {label} rot={stats['rot_range_deg']:.3f}deg trans={stats['trans_range_m']*1000:.1f}mm "
             f"flips {flips_before}->{flips_after} drot {drot_before:.3f}->{sh['max_cam_drot_deg_after']:.3f}deg/f "
             f"[{info.get('method')}]")
        shots_out.append(sh)
    return shots_out, P_out, R_out


def solve_from_camera_track(doc: dict, cuts=None, scene_depth_m: float | None = None, fps: float = 30.0,
                            params: dict | None = None, backend_label: str = "blender-json") -> dict:
    """Mode A: classify + tier-smooth an existing camera track (any source).  Pure numpy."""
    frames, P, R, focal, sensor = track_doc_to_arrays(doc)
    cuts = parse_cuts(cuts)
    if cuts:
        segments = segments_from_cuts(frames, cuts)
        seg_src = "cli_cuts"
    elif doc.get("shots"):
        segments = [(int(s["frame_start"]), int(s["frame_end"])) for s in doc["shots"]]
        seg_src = "input_shots"
    else:
        jumps = detect_pose_jumps(frames, P, R)
        segments = segments_from_cuts(frames, jumps)
        seg_src = "auto_pose_jump_detect"
        _log(f"WARNING: no cuts/shots given -> auto-detected hard cuts at {jumps or 'none'}")
    if scene_depth_m is None:
        scene_depth_m = DEFAULT_SCENE_DEPTH_M
        _log(f"scene depth for classifier thresholds: default {scene_depth_m} m "
             f"(blender_camera_track normalises median bundle depth to 5.5 m)")
    src_schema = doc.get("schema", "unknown")
    shots, P2, R2 = solve_shots(frames, P, R, focal, sensor, segments, backend=backend_label,
                                scale_source=f"input_track({src_schema})", base_shots=doc.get("shots"),
                                scene_depth_m=scene_depth_m, fps=fps, params=params)
    out = {k: v for k, v in doc.items() if k not in ("camera_frames", "shots", "schema")}
    out.update({
        "schema": SCHEMA,
        "source_schema": src_schema,
        "segments_source": seg_src,
        "cut_frames": [s["frame_start"] for s in shots[1:]],
        "shots": shots,
        "camera_frames": build_camera_frames(frames, P2, R2, focal, sensor),
    })
    out.setdefault("frames", len(frames))
    return out


# ============================================================================================
# Coordinate conversion (OpenCV / VGGT -> Blender)
# ============================================================================================
def opencv_extrinsic_to_blender_c2w(E) -> np.ndarray:
    """OpenCV camera-from-world [R|t] (3x4 or 4x4) -> Blender camera-to-world 4x4 in the SAME world."""
    E = np.asarray(E, dtype=np.float64)
    Rw2c, t = E[:3, :3], E[:3, 3]
    M = np.eye(4)
    M[:3, :3] = Rw2c.T @ D_CV2BL
    M[:3, 3] = -Rw2c.T @ t
    return M


def ground_aligned_camera_rotation(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Blender cam-to-world rotation of a yaw-0 camera given MoGe `ground_plane` pitch/roll
    (mocap_v12_backends._fit_ground_plane_ransac: up normal n in OpenCV cam coords,
    pitch = asin(n_z) [negative = looking down], roll = atan2(n_x, -n_y))."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    n = np.array([math.cos(p) * math.sin(r), -math.cos(p) * math.cos(r), math.sin(p)])  # world up in cv cam
    fwd = np.array([0.0, 0.0, 1.0]) - n * n[2]
    if np.linalg.norm(fwd) < 1e-6:
        raise ValueError("camera looks straight up/down; yaw undefined")
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, n)
    R_w2c_cols = np.stack([right, fwd, n], axis=1)   # columns = world X,Y,Z axes expressed in cv cam
    R_c2w_cv = R_w2c_cols.T
    return R_c2w_cv @ D_CV2BL


def vggt_extrinsics_to_blender(extrinsics, scale: float, pitch_deg: float = 0.0, roll_deg: float = 0.0,
                               cam_height_m: float = DEFAULT_CAM_H_M):
    """VGGT/OpenCV camera-from-world extrinsics [S,3,4] (VGGT world = first-frame camera) ->
    Blender (P[S,3], R[S,3,3]) in Z-up metric world; first frame at (0,0,cam_h), yaw 0 (looking +Y)."""
    Ex = np.asarray(extrinsics, dtype=np.float64).reshape(-1, 3, 4)
    Rw2c = Ex[:, :, :3]
    t = Ex[:, :, 3]
    C = -np.einsum("nji,nj->ni", Rw2c, t)                    # camera centres (VGGT units)
    Rb = np.einsum("nji,jk->nik", Rw2c, D_CV2BL)             # Blender cam rotation in VGGT world
    R0_bl = ground_aligned_camera_rotation(pitch_deg, roll_deg)
    A = R0_bl @ D_CV2BL @ Rw2c[0]                            # VGGT world -> Blender world
    R = np.einsum("ij,njk->nik", A, Rb)
    P = (scale * (C - C[0])) @ A.T + np.array([0.0, 0.0, cam_height_m])
    U, _, Vt = np.linalg.svd(R)
    return P, U @ Vt


def interpolate_keyframes(key_frames, P_k, R_k, all_frames):
    """Cubic Hermite (Catmull-Rom tangents) positions + slerp rotations, keyframes -> every frame."""
    kf = np.asarray(key_frames, dtype=np.float64)
    P_k = np.asarray(P_k, dtype=np.float64)
    q_k = quat_make_continuous(rotmat_to_quat(R_k))
    n = len(kf)
    F = np.asarray(all_frames, dtype=np.float64)
    if n == 1:
        return np.repeat(P_k[:1], len(F), 0), np.repeat(quat_to_rotmat(q_k[:1]), len(F), 0)
    m = np.zeros_like(P_k)
    for i in range(n):
        lo, hi = max(0, i - 1), min(n - 1, i + 1)
        m[i] = (P_k[hi] - P_k[lo]) / max(1e-9, kf[hi] - kf[lo])
    P = np.empty((len(F), 3))
    Q = np.empty((len(F), 4))
    for j, f in enumerate(F):
        i = int(np.clip(np.searchsorted(kf, f, side="right") - 1, 0, n - 2))
        h = kf[i + 1] - kf[i]
        u = float(np.clip((f - kf[i]) / h, 0.0, 1.0))
        h00, h10 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u
        h01, h11 = -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        P[j] = h00 * P_k[i] + h10 * h * m[i] + h01 * P_k[i + 1] + h11 * h * m[i + 1]
        Q[j] = quat_slerp(q_k[i], q_k[i + 1], u)
    return P, quat_to_rotmat(Q)


# ============================================================================================
# VGGT backend
# ============================================================================================
NONCOMMERCIAL_CKPTS = {"facebook/VGGT-1B"}


def check_vggt_available():
    try:
        import torch
    except Exception as e:  # noqa: BLE001 - reported verbatim, never swallowed
        return False, f"torch import failed: {e!r}"
    if not torch.cuda.is_available():
        return False, f"torch {torch.__version__} present but torch.cuda.is_available() is False"
    try:
        from vggt.models.vggt import VGGT  # noqa: F401
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"vggt import failed: {e!r} (pip install git+https://github.com/facebookresearch/vggt)"
    return True, f"torch {torch.__version__}, CUDA {torch.cuda.get_device_name(0)}"


def preprocess_frames_np(frames_rgb_518):
    """Replicates vggt.utils.load_fn.load_and_preprocess_images(mode='crop') on frames already resized
    to width 518 (see read_video_keyframes).  Returns float32 [S,3,H,W] in [0,1] and crop_y0."""
    hs = {f.shape[0] for f in frames_rgb_518}
    if len(hs) != 1:
        raise ValueError(f"inconsistent frame heights {hs}")
    h = hs.pop()
    y0 = (h - 518) // 2 if h > 518 else 0
    arr = np.stack([f[y0:y0 + min(h, 518)] for f in frames_rgb_518]).astype(np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(0, 3, 1, 2)), y0


def read_video_keyframes(video_path: str, frame_ids_1b):
    """Sequential decode; returns {f1: RGB uint8 resized to 518 x round(h*518/w/14)*14}, (W, H), n_frames."""
    import cv2
    want = set(int(f) for f in frame_ids_1b)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    new_h = int(round(H * (518.0 / W) / 14.0) * 14)
    out = {}
    f1 = 0
    last = max(want) if want else 0
    while f1 < last:
        ok, fr = cap.read()
        if not ok:
            break
        f1 += 1
        if f1 in want:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            out[f1] = cv2.resize(rgb, (518, new_h), interpolation=cv2.INTER_CUBIC)
    cap.release()
    missing = sorted(want - set(out))
    if missing:
        raise RuntimeError(f"video decode stopped early; missing frames {missing[:8]}...")
    return out, (W, H), new_h


class VGGTRunner:
    def __init__(self, model_id: str = "facebook/VGGT-1B"):
        import torch
        # Prevent 120-thread OpenMP futex spinlocks during 1.2B-param VGGT init inside cgroup-throttled containers
        try:
            _tcap = int(os.environ.get("TORCH_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS") or "6")
            if torch.get_num_threads() > max(2, _tcap):
                torch.set_num_threads(max(2, min(8, _tcap)))
        except Exception:
            pass
        from vggt.models.vggt import VGGT
        self.torch = torch
        self.device = "cuda"
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        t0 = time.time()

        def _load_state_dict_safe(ckpt_path: str):
            try:
                # mmap=True cuts 4.7GB model.pt CPU load from ~80-200s down to ~2-4s on PyTorch >=2.1!
                return torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
            except TypeError:
                return torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception as _wl_err:
                _log(f"torch.load(weights_only=True, mmap=True) on {ckpt_path} failed ({type(_wl_err).__name__}); retrying trusted weights_only=False")
                return torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Prefer fast local NVMe over slow RunPod MooseFS network /workspace (0 HuggingFace traffic across 100+ pods!)
        local_ckpt = os.environ.get("WM_VGGT_LOCAL_CKPT", "").strip()
        if not local_ckpt and model_id == "facebook/VGGT-1B":
            for _cand in (
                "/data/models_nvme/vggt/model.pt",
                "/workspace/wm_cluster/private_models/vggt/model.pt",
            ):
                if os.path.isfile(_cand) and os.path.getsize(_cand) > 100_000_000:
                    local_ckpt = _cand
                    break

        # Serialize first-time HF cache writes across concurrent workers on 32GB/48GB GPUs (POSIX flock)
        lock_fh = None
        if os.name == "posix" and not local_ckpt:
            try:
                import fcntl
                lock_fh = open("/tmp/wm_vggt_download.lock", "a+", encoding="utf-8")
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            except OSError:
                lock_fh = None

        model = None
        try:
            if local_ckpt and os.path.isfile(local_ckpt):
                _log(f"Loading VGGT from local pre-synced checkpoint: {local_ckpt}")
                sd = _load_state_dict_safe(local_ckpt)
                try:
                    # camera_solver_v12 only uses aggregator + camera_head + depth_head; skip unused point/track heads
                    model = VGGT(enable_camera=True, enable_point=False, enable_depth=True, enable_track=False)
                    sd_slim = {k: v for k, v in sd.items() if not k.startswith(("point_head.", "track_head."))}
                    try:
                        model.load_state_dict(sd_slim, strict=True, assign=True)
                    except TypeError:
                        model.load_state_dict(sd_slim, strict=True)
                except Exception as _slim_err:
                    _log(f"Slim VGGT(enable_point=False, enable_track=False, assign=True) fallback ({type(_slim_err).__name__}: {_slim_err}); loading full VGGT()")
                    model = VGGT()
                    try:
                        model.load_state_dict(sd, strict=True, assign=True)
                    except TypeError:
                        model.load_state_dict(sd, strict=True)
                del sd
            else:
                last_err = None
                for attempt in range(1, 4):
                    try:
                        model = VGGT.from_pretrained(model_id)
                        break
                    except Exception as e:  # noqa: BLE001 - loud, then explicit retry + documented manual path
                        last_err = e
                        _log(f"VGGT.from_pretrained({model_id!r}) attempt {attempt}/3 failed: {e!r}")
                        if attempt < 3:
                            time.sleep(2.0 * (3 ** (attempt - 1)))
                if model is None:
                    _log(f"Trying hf_hub_download({model_id!r}, 'model.pt') + load_state_dict (README manual path)")
                    from huggingface_hub import hf_hub_download
                    ckpt = None
                    last_err2 = None
                    for attempt in range(1, 4):
                        try:
                            ckpt = hf_hub_download(model_id, "model.pt")
                            break
                        except Exception as e2:  # noqa: BLE001
                            last_err2 = e2
                            if attempt < 3:
                                time.sleep(2.0 * (3 ** (attempt - 1)))
                    if ckpt is None:
                        raise RuntimeError(
                            f"cannot load VGGT checkpoint {model_id}: from_pretrained -> {last_err!r}; "
                            f"hf_hub_download -> {last_err2!r} (gated repo? set HF_TOKEN or mirror to R2)"
                        ) from last_err2
                    model = VGGT()
                    model.load_state_dict(_load_state_dict_safe(ckpt))
        finally:
            if lock_fh is not None:
                try:
                    import fcntl
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                lock_fh.close()
        self.model = model.to(self.device).eval()
        _log(f"VGGT loaded {model_id} in {time.time() - t0:.1f}s dtype={self.dtype}")

    def run(self, imgs_np):
        torch = self.torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        images = torch.from_numpy(imgs_np).to(self.device)[None]          # [1,S,3,H,W]
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=self.dtype):
                agg, ps_idx = self.model.aggregator(images)
            pose_enc = self.model.camera_head(agg)[-1]
            extr, intr = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
            depth, conf = self.model.depth_head(agg, images, ps_idx)
        res = (extr[0].float().cpu().numpy(), intr[0].float().cpu().numpy(),
               depth[0, ..., 0].float().cpu().numpy(), conf[0].float().cpu().numpy())
        del agg, depth, conf
        torch.cuda.empty_cache()
        return res


def _person_boxes_by_frame(mocap_doc: dict) -> dict:
    out = {}
    for tr in mocap_doc.get("tracks") or []:
        for fk, fd in (tr.get("frames") or {}).items():
            if "bbox" in fd:
                out.setdefault(int(fk), []).append(fd["bbox"])
    return out


def solve_with_vggt(video: str, mocap_doc: dict | None, out_cuts, model_id: str, max_keyframes: int,
                    fps: float, params: dict | None = None) -> dict:
    mocap_doc = mocap_doc or {}
    sg = mocap_doc.get("scene_geometry") or {}
    gp = sg.get("ground_plane") or {}
    if gp:
        pitch, roll, cam_h = float(gp.get("pitch_deg", 0.0)), float(gp.get("roll_deg", 0.0)), float(gp.get("cam_height_m", DEFAULT_CAM_H_M))
        _log(f"world alignment: MoGe ground_plane pitch={pitch} roll={roll} cam_h={cam_h} m")
    else:
        pitch, roll, cam_h = 0.0, 0.0, DEFAULT_CAM_H_M
        _log(f"WARNING FALLBACK: no MoGe ground_plane in mocap -> level camera at {cam_h} m")
    p50 = (sg.get("bg_depth_percentiles_m") or {}).get("p50")
    meta = mocap_doc.get("meta") or {}
    import cv2
    cap = cv2.VideoCapture(video)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    n_frames = int(meta.get("frames") or n_vid)
    frames = list(range(1, n_frames + 1))
    cuts = parse_cuts(out_cuts) or parse_cuts(mocap_doc.get("cuts"))
    segments = segments_from_cuts(frames, cuts)
    kf_by_shot = []
    for fs, fe in segments:
        n = min(max(1, int(max_keyframes)), fe - fs + 1)
        kf_by_shot.append(sorted({int(round(v)) for v in np.linspace(fs, fe, n)}))
    imgs, (W, H), new_h = read_video_keyframes(video, [f for k in kf_by_shot for f in k])
    boxes = _person_boxes_by_frame(mocap_doc)
    runner = VGGTRunner(model_id)
    P = np.zeros((n_frames, 3))
    R = np.repeat(np.eye(3)[None], n_frames, 0)
    focal = np.zeros(n_frames)
    scale_sources = []
    sx = 518.0 / W
    for (fs, fe), kfs in zip(segments, kf_by_shot):
        t0 = time.time()
        arr, y0 = preprocess_frames_np([imgs[f] for f in kfs])
        extr, intr, depth, conf = runner.run(arr)
        Hp, Wp = arr.shape[-2:]
        vals = []
        for i, f in enumerate(kfs):
            mask = conf[i] >= np.median(conf[i])
            for b in boxes.get(f, []):
                x0, x1 = int(max(0, b[0] * sx)), int(min(Wp, b[2] * sx))
                yy0, yy1 = int(max(0, b[1] * sx - y0)), int(min(Hp, b[3] * sx - y0))
                if x1 > x0 and yy1 > yy0:
                    mask[yy0:yy1, x0:x1] = False
            d = depth[i][mask & np.isfinite(depth[i]) & (depth[i] > 0)]
            if d.size:
                vals.append(d[:: max(1, d.size // 2000)])
        med_v = float(np.median(np.concatenate(vals))) if vals else float("nan")
        if p50 and np.isfinite(med_v) and med_v > 1e-6:
            scale, src = float(p50) / med_v, f"moge_bg_p50({p50}m)/vggt_bg_median({med_v:.4f})"
        else:
            scale = DEFAULT_SCENE_DEPTH_M / med_v if np.isfinite(med_v) and med_v > 1e-6 else 1.0
            src = f"FALLBACK_assumed_bg_median_{DEFAULT_SCENE_DEPTH_M}m"
            _log(f"WARNING FALLBACK shot {fs}-{fe}: no MoGe bg_depth p50 -> {src}")
        scale_sources.append(src)
        Pk, Rk = vggt_extrinsics_to_blender(extr, scale, pitch, roll, cam_h)
        shot_frames = list(range(fs, fe + 1))
        Pi, Ri = interpolate_keyframes(kfs, Pk, Rk, shot_frames)
        P[fs - 1:fe], R[fs - 1:fe] = Pi, Ri
        f_mm = float(np.median(intr[:, 0, 0])) / Wp * 36.0
        focal[fs - 1:fe] = f_mm
        _log(f"VGGT shot {fs}-{fe}: {len(kfs)} keyframes {Wp}x{Hp} in {time.time() - t0:.1f}s "
             f"focal={f_mm:.2f}mm scale={scale:.4f} [{src}]")
    sensor = np.full(n_frames, 36.0)
    scene_depth = float(p50) if p50 else DEFAULT_SCENE_DEPTH_M
    shots, P2, R2 = solve_shots(frames, P, R, focal, sensor, segments, backend="vggt",
                                scale_source=scale_sources, scene_depth_m=scene_depth, fps=fps, params=params)
    for sh, kfs in zip(shots, kf_by_shot):
        sh["solve_method"] = "vggt_feedforward"
        sh["vggt_model"] = model_id
        sh["vggt_keyframes"] = len(kfs)
    return {
        "schema": SCHEMA, "video": os.path.abspath(video), "width": W, "height": H, "frames": n_frames,
        "cut_frames": [s["frame_start"] for s in shots[1:]],
        "world_alignment": {"pitch_deg": pitch, "roll_deg": roll, "cam_height_m": cam_h,
                            "source": "moge2_ground_plane" if gp else "FALLBACK_level_1.6m"},
        "shots": shots, "camera_frames": build_camera_frames(frames, P2, R2, focal, sensor),
    }


# ============================================================================================
# CLI
# ============================================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="V12.5 dynamic camera solver (classifier + tiered smoother + VGGT)")
    ap.add_argument("--from-camera-track", default="", help="Mode A: smooth an existing camera_track.json (no GPU)")
    ap.add_argument("--video", default="")
    ap.add_argument("--mocap", default="", help="mocap_raw.json (scene_geometry, cuts, meta, person boxes)")
    ap.add_argument("--camera-track", default="", help="blender_camera_track.py output for backend blender-json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="auto", choices=["auto", "vggt", "blender-json"])
    ap.add_argument("--vggt-model", default="facebook/VGGT-1B")
    ap.add_argument("--license-mode", default="noncommercial", choices=["noncommercial", "commercial"])
    ap.add_argument("--max-keyframes", type=int, default=48)
    ap.add_argument("--cuts", default="", help="1-based shot start frames, e.g. 1,121,240")
    ap.add_argument("--fps", type=float, default=0.0, help="default: mocap meta fps or 30")
    ap.add_argument("--scene-depth-m", type=float, default=0.0, help="default: MoGe bg p50 or 5.5")
    ap.add_argument("--static-rot-deg", type=float, default=0.6)
    ap.add_argument("--static-trans-frac", type=float, default=0.015)
    ap.add_argument("--pan-trans-frac", type=float, default=0.02)
    ap.add_argument("--rot-floor-deg", type=float, default=0.015)
    ap.add_argument("--trans-floor-mm", type=float, default=0.5)
    ap.add_argument("--max-rot-step-deg", type=float, default=20.0, help="outlier guard (deg/frame)")
    ap.add_argument("--max-trans-step-m", type=float, default=0.5, help="outlier guard (m/frame)")
    ap.add_argument("--no-strict", action="store_true", help="do not exit 3 when sign flips remain")
    return ap.parse_args(argv)


def _load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    a = parse_args(argv)
    params = {"static_rot_deg": a.static_rot_deg, "static_trans_frac": a.static_trans_frac,
              "pan_trans_frac": a.pan_trans_frac, "rot_floor_deg": a.rot_floor_deg,
              "trans_floor_m": a.trans_floor_mm / 1000.0, "max_rot_step_deg": a.max_rot_step_deg,
              "max_trans_step_m": a.max_trans_step_m}
    mocap = _load_json(a.mocap) if a.mocap else None
    fps = a.fps or float(((mocap or {}).get("meta") or {}).get("fps") or 30.0)
    p50 = (((mocap or {}).get("scene_geometry") or {}).get("bg_depth_percentiles_m") or {}).get("p50")
    scene_depth = a.scene_depth_m or (float(p50) if p50 else None)

    if a.from_camera_track:
        _log(f"mode A (--from-camera-track): backend=blender-json tiered smoother on {a.from_camera_track}")
        doc = solve_from_camera_track(_load_json(a.from_camera_track), a.cuts or None, scene_depth, fps, params)
        backend = "blender-json"
    else:
        if not a.video:
            raise SystemExit("ERROR: need --from-camera-track or --video")
        backend = a.backend
        ok, reason = (False, "not checked")
        if backend in ("auto", "vggt"):
            ok, reason = check_vggt_available()
            lic_ok = not (a.license_mode == "commercial" and a.vggt_model in NONCOMMERCIAL_CKPTS)
            lic_reason = (f"--license-mode commercial forbids non-commercial checkpoint {a.vggt_model} "
                          f"(CC BY-NC 4.0); use facebook/VGGT-1B-Commercial or --backend blender-json")
            if backend == "vggt":
                if not ok:
                    raise RuntimeError(f"--backend vggt requested but unavailable: {reason}")
                if not lic_ok:
                    raise RuntimeError(lic_reason)
            else:
                if ok and lic_ok:
                    backend = "vggt"
                    _log(f"BACKEND auto -> vggt ({reason}; model {a.vggt_model})")
                else:
                    backend = "blender-json"
                    _log(f"BACKEND auto -> blender-json FALLBACK because: {reason if not ok else lic_reason}")
        if backend == "vggt":
            doc = solve_with_vggt(a.video, mocap, a.cuts or None, a.vggt_model, a.max_keyframes, fps, params)
            doc["license_mode"] = a.license_mode
        else:
            if not a.camera_track or not os.path.isfile(a.camera_track):
                raise RuntimeError("backend blender-json needs --camera-track <camera_track.json> "
                                   "(run blender_camera_track.py first); refusing silent canonical camera")
            _log(f"BACKEND blender-json: tiered smoother on {a.camera_track}")
            cuts = a.cuts or ((mocap or {}).get("cuts"))
            doc = solve_from_camera_track(_load_json(a.camera_track), cuts, scene_depth, fps, params)
            doc["video"] = os.path.abspath(a.video)

    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    fb = sum(s["camera_sign_flips_before"] for s in doc["shots"])
    fa = sum(s["camera_sign_flips_after"] for s in doc["shots"])
    classes = ",".join(s["motion_class"] for s in doc["shots"])
    print(f"CAMERA_SOLVER_V12_OK | backend={backend} | shots={len(doc['shots'])} | classes={classes} | "
          f"sign_flips {fb}->{fa} | frames={len(doc['camera_frames'])} | out={out}", flush=True)
    if fa > 0:
        print(f"[camera_v12] RED LINE: camera_sign_flips_after={fa} > 0", flush=True)
        if not a.no_strict:
            return 3
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as e:
        print(f"[camera_v12] ERROR: {e}", file=sys.stderr, flush=True)
        sys.exit(2)
