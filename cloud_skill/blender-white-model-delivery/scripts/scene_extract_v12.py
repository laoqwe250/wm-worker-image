"""
scene_extract_v12.py — V12.5 Automatic Colored 3D Background orchestrator (RTX 4090 cloud worker / local CPU).

Per shot (from mocap_raw.json `cuts`) it picks 1..3 keyframes (least person coverage, near middle) and produces:
  a. env_planes.json   — multi-plane RANSAC on MoGe-2 background points: ground (+cam height/pitch/roll),
                         slope planes (3-25 deg), up to 3 near-vertical walls with world extents, horizon v, sky fraction.
  b. terrain_grid.json — 30x20 low-poly heightfield (<= 1102 tris) with per-vertex layer classes (uneven scenes only).
  c. light_estimate.json — sun azimuth/elevation, key Kelvin, day/night/indoor, sky top/bottom colors (CPU).
  d. auto_layout.json  — YOLO-World open-vocab props -> world placement -> previs builder mapping
                         (+ auto_layout_build.py skeleton with exact coordinates).
  e. scene_bundle_v12.json — everything aggregated (+ palette from extract_scene_palette).

World convention (identical to the Blender side): Z-up metres, ground Z=0, camera at (0, 0, cam_h) looking along +Y.
OpenCV camera points p (x right, y down, z forward) -> world with up-normal n (cv coords, camera side):
  e_z = n, e_y = normalize(f - (f.n) n) with f=(0,0,1), e_x = e_y x e_z ; world = (e_x.p, e_y.p, h + e_z.p).
Pitch convention follows mocap_v12_backends: pitch_deg = asin(n_z) (negative = camera tilted DOWN).
Sun azimuth convention: degrees in world XY measured from +Y (camera forward) toward +X (screen right);
  180 = sun behind the camera (front-lit), 0 = sun in front of the camera (back-lit).

CLI:
  python scene_extract_v12.py --video in.mp4 --mocap mocap_raw.json [--person-boxes person_boxes.json]
         --out-dir scene_v12 [--moge auto|on|off] [--layout auto|yoloworld|off] [--keyframes-per-shot 1]

House rules: explicit `--moge on` / `--layout yoloworld` raise RuntimeError if unavailable; `auto` prints loudly
what ran and records it in the JSON; no silent fallbacks.
Licensing: ultralytics (YOLO-World runtime) is AGPL-3.0; YOLO-World weights (yolov8s-worldv2.pt) are distributed
by Ultralytics under AGPL-3.0 / Enterprise license. MoGe-2 code MIT, weights per Microsoft's model card.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Prevent 120-thread OpenBLAS/OpenMP futex spinlocks on cgroup-throttled cloud hosts (must run before numpy/cv2/torch)
if (os.cpu_count() or 0) > 16:
    for _tk in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
        "OPENCV_NUM_THREADS", "TORCH_NUM_THREADS",
    ):
        os.environ.setdefault(_tk, "6")

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

BUNDLE_SCHEMA = "wm_scene_bundle_v12"
PLANES_SCHEMA = "wm_env_planes_v12"
TERRAIN_SCHEMA = "wm_terrain_grid_v12"
LIGHT_SCHEMA = "wm_light_estimate_v12"
LAYOUT_SCHEMA = "wm_auto_layout_v12"
MOGE_MODEL_ID = "Ruicheng/moge-2-vitb-normal"
YOLOWORLD_WEIGHTS = "yolov8s-worldv2.pt"

LAYOUT_CLASSES = [
    "car", "truck", "bus", "motorcycle", "bicycle", "tree", "palm tree", "bush", "chair", "table",
    "sofa", "bed", "lamp post", "street light", "pillar", "column", "door", "window", "bench", "potted plant",
]


def _log(msg: str):
    print(f"[scene_v12] {msg}", flush=True)


def _loud(msg: str):
    bar = "!" * 96
    print(f"{bar}\n[scene_v12] {msg}\n{bar}", flush=True)


# =============================================================================
# 1. Geometry primitives (pure numpy, testable on synthetic clouds)
# =============================================================================

def up_normal_from_pitch_roll(pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Inverse of mocap_v12_backends conventions: pitch=asin(n_z), roll=atan2(n_x, -n_y)."""
    p, r = math.radians(pitch_deg), math.radians(roll_deg)
    n = np.array([math.cos(p) * math.sin(r), -math.cos(p) * math.cos(r), math.sin(p)], dtype=np.float64)
    return n / np.linalg.norm(n)


def cv_to_world_basis(n_cv) -> np.ndarray:
    """Rows = (e_x, e_y, e_z) expressed in OpenCV camera coords. world_vec = R @ cv_vec."""
    n = np.asarray(n_cv, dtype=np.float64)
    n = n / max(1e-12, np.linalg.norm(n))
    f = np.array([0.0, 0.0, 1.0])
    ey = f - float(f @ n) * n
    ey /= max(1e-12, np.linalg.norm(ey))
    ex = np.cross(ey, n)
    ex /= max(1e-12, np.linalg.norm(ex))
    return np.stack([ex, ey, n], axis=0)


def cv_points_to_world(pts_cv: np.ndarray, n_cv, cam_h: float) -> np.ndarray:
    R = cv_to_world_basis(n_cv)
    w = np.asarray(pts_cv, dtype=np.float64) @ R.T
    w[..., 2] += float(cam_h)
    return w


def camera_blender_matrix(n_cv) -> np.ndarray:
    """3x3 Blender camera rotation (columns = local X, Y, Z in world). Blender cam looks along local -Z."""
    R = cv_to_world_basis(n_cv)
    x_cv, y_cv, z_cv = R[:, 0], R[:, 1], R[:, 2]
    return np.stack([x_cv, -y_cv, -z_cv], axis=1)


def matrix_to_euler_xyz(M: np.ndarray) -> list[float]:
    """Blender 'XYZ' Euler (R = Rz @ Ry @ Rx) from a 3x3 rotation matrix, radians."""
    sy = -float(M[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(sy) < 0.99999:
        rx = math.atan2(float(M[2, 1]), float(M[2, 2]))
        rz = math.atan2(float(M[1, 0]), float(M[0, 0]))
    else:
        rx = math.atan2(-float(M[1, 2]), float(M[1, 1]))
        rz = 0.0
    return [rx, ry, rz]


def _fit_plane_svd(P: np.ndarray):
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    n = n / max(1e-12, np.linalg.norm(n))
    return n, -float(n @ c)


def _ransac_plane(P: np.ndarray, thr: np.ndarray, accept_normal, rng, iters: int = 300, two_point_vertical=None,
                  score_max: int = 6000):
    """MSAC plane estimation (truncated squared residual cost -> prefers well-supported AND tight planes).

    `thr` per-point threshold. `two_point_vertical` = up vector -> vertical planes from 2 samples.
    Hypotheses are scored on a random subset (<= score_max points) and refined on all points.
    """
    n_pts = len(P)
    if n_pts < 20:
        return None
    if n_pts > score_max:
        sidx = rng.choice(n_pts, size=score_max, replace=False)
        Ps, ts = P[sidx], thr[sidx]
    else:
        Ps, ts = P, thr
    ts2 = ts * ts
    m = len(Ps)
    best_cost, best = np.inf, None
    for _ in range(iters):
        if two_point_vertical is not None:
            i, j = rng.choice(m, size=2, replace=False)
            n = np.cross(Ps[j] - Ps[i], two_point_vertical)
        else:
            i, j, k = rng.choice(m, size=3, replace=False)
            n = np.cross(Ps[j] - Ps[i], Ps[k] - Ps[i])
        nl = float(np.linalg.norm(n))
        if nl < 1e-9:
            continue
        n = n / nl
        if not accept_normal(n):
            continue
        d = -float(n @ Ps[i])
        r = Ps @ n + d
        cost = float(np.minimum(r * r, ts2).sum())
        if cost < best_cost:
            best_cost, best = cost, (n, d)
    if best is None:
        return None
    n, d = best
    inl = np.abs(P @ n + d) <= thr
    # Iterative least-squares refinement on inliers (keeps orientation of the hypothesis)
    for _ in range(3):
        if inl.sum() < 3:
            break
        n2, d2 = _fit_plane_svd(P[inl])
        if float(n2 @ n) < 0:
            n2, d2 = -n2, -d2
        if not accept_normal(n2):
            break
        n, d = n2, d2
        inl = np.abs(P @ n + d) <= thr
    return n, d, inl


def _subsample(P: np.ndarray, max_n: int, rng):
    if len(P) <= max_n:
        return P, np.arange(len(P))
    idx = np.sort(rng.choice(len(P), size=max_n, replace=False))
    return P[idx], idx


def fit_env_planes(points_cv: np.ndarray, valid_mask=None, intrinsics_norm=None, seed: int = 0,
                   max_points: int = 24000, thr_abs: float = 0.02, thr_rel: float = 0.005,
                   max_walls: int = 3, max_slopes: int = 2, prior_up_cv=None, prior_tol_deg: float = 6.0) -> dict:
    """Multi-plane RANSAC on background points (people already masked out via `valid_mask`).

    points_cv: HxWx3 (or Nx3) OpenCV camera-space metric points; NaN / ~valid = sky / invalid.
    intrinsics_norm: 3x3 normalized intrinsics (fx/W, fy/H, cx/W, cy/H) for horizon computation.
    """
    rng = np.random.default_rng(seed)
    P_all = np.asarray(points_cv, dtype=np.float64)
    img_hw = P_all.shape[:2] if P_all.ndim == 3 else None
    flat = P_all.reshape(-1, 3)
    finite = np.all(np.isfinite(flat), axis=1)
    if valid_mask is not None:
        vm = np.asarray(valid_mask).reshape(-1).astype(bool)
        finite &= vm
    sky_frac = None
    if img_hw is not None:
        sky_frac = float(1.0 - np.all(np.isfinite(flat), axis=1).mean())
    rng_ok = finite.copy()
    rng_ok[finite] = (flat[finite, 2] > 0.2) & (np.linalg.norm(flat[finite], axis=1) < 150.0)
    P0 = flat[rng_ok]
    if len(P0) < 200:
        raise ValueError(f"fit_env_planes: only {len(P0)} valid background points (need >= 200)")
    P, _ = _subsample(P0, max_points, rng)
    thr = thr_abs + thr_rel * np.linalg.norm(P, axis=1)

    # ---- Ground: most-supported near-horizontal plane BELOW the camera (normal within 53 deg of camera-up).
    # Optional `prior_up_cv` (e.g. mocap scene_geometry ground normal) restricts candidates to +/-prior_tol_deg,
    # disambiguating large visible slopes from the true ground.
    prior = None
    if prior_up_cv is not None:
        prior = np.asarray(prior_up_cv, dtype=np.float64)
        prior = prior / max(1e-12, np.linalg.norm(prior))
        if prior[1] > 0:
            prior = -prior
    cos_tol = math.cos(math.radians(prior_tol_deg))

    def acc_ground(n):
        if prior is not None:
            return abs(float(n @ prior)) >= cos_tol
        return (-n[1] if n[1] < 0 else n[1]) >= 0.60

    def orient_up(n, d):
        if n[1] > 0:
            n, d = -n, -d
        return n, d

    best = None
    for _attempt in range(2):
        res = _ransac_plane(P, thr, acc_ground, rng, iters=1500)
        if res is None:
            continue
        n, d, inl = res
        n, d = orient_up(n, d)
        cam_h = d  # n.p + d = 0 on plane; camera at origin: signed distance = d (positive when camera on +n side)
        if cam_h > 0.05 and (best is None or inl.sum() > best[2].sum()):
            best = (n, d, inl)
    if best is None:
        raise ValueError("fit_env_planes: no ground plane found below the camera")
    n_g, d_g, inl_g = best
    cam_h = float(d_g)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(n_g[2])))))
    roll = math.degrees(math.atan2(float(n_g[0]), max(1e-6, float(-n_g[1]))))
    ground = {
        "normal_cv": [round(float(x), 6) for x in n_g],
        "d": round(float(d_g), 5),
        "cam_height_m": round(cam_h, 4),
        "pitch_deg": round(pitch, 3),
        "roll_deg": round(roll, 3),
        "cam_tilt_down_deg": round(-pitch, 3),
        "inlier_ratio": round(float(inl_g.mean()), 4),
        "prior": ("mocap_ground_plane+/-%.0fdeg" % prior_tol_deg) if prior is not None else None,
    }

    W = cv_points_to_world(P, n_g, cam_h)
    remaining = ~inl_g
    ez = np.array([0.0, 0.0, 1.0])

    # ---- Walls (vertical planes in world coords; 2-point hypotheses containing the up axis)
    walls = []
    wall_masks = []
    thr_w = thr
    for wi in range(max_walls):
        idx = np.nonzero(remaining)[0]
        if len(idx) < 150:
            break
        Wr = W[idx]
        res = _ransac_plane(Wr, thr_w[idx], lambda n: abs(n[2]) < 0.12, rng, iters=700, two_point_vertical=ez)
        if res is None:
            break
        n_w, d_w, inl = res
        if inl.sum() < max(150, 0.03 * len(W)):
            break
        Pin = Wr[inl]
        # Orient normal toward the camera (camera XY at origin -> signed dist of camera = d)
        if d_w < 0:
            n_w, d_w = -n_w, -d_w
        nh = np.array([n_w[0], n_w[1], 0.0])
        nh /= max(1e-9, np.linalg.norm(nh))
        t_axis = np.cross(ez, nh)  # horizontal in-plane axis
        s = Pin @ t_axis
        s0, s1 = np.percentile(s, [2, 98])
        z0, z1 = np.percentile(Pin[:, 2], [2, 98])
        if (s1 - s0) < 0.8 or (z1 - z0) < 0.6:
            remaining[idx[inl]] = False  # consumed as clutter, not a wall
            continue
        foot = -d_w * nh  # closest point of the plane to the camera XY origin (z ignored)
        pL = foot[:2] + t_axis[:2] * s0
        pR = foot[:2] + t_axis[:2] * s1
        # recompute exact foot offset along t: points satisfy n.p + d = 0
        walls.append({
            "index": wi,
            "normal_world": [round(float(nh[0]), 5), round(float(nh[1]), 5), 0.0],
            "distance_m": round(float(d_w / max(1e-9, np.linalg.norm(n_w[:2]))), 4),
            "p_left_xy": [round(float(pL[0]), 4), round(float(pL[1]), 4)],
            "p_right_xy": [round(float(pR[0]), 4), round(float(pR[1]), 4)],
            "width_m": round(float(s1 - s0), 3),
            "z_min_m": round(float(max(0.0, z0)), 3),
            "z_max_m": round(float(z1), 3),
            "n_inliers": int(inl.sum()),
            "support_frac": round(float(inl.sum() / len(W)), 4),
        })
        m_full = np.zeros(len(W), dtype=bool)
        m_full[idx[inl]] = True
        wall_masks.append(m_full)
        remaining &= ~m_full

    # ---- Slopes (tilted ground 3-25 deg relative to the fitted ground normal)
    slopes = []
    slope_masks = []
    for si in range(max_slopes):
        idx = np.nonzero(remaining)[0]
        if len(idx) < 120:
            break
        Wr = W[idx]

        def acc_slope(n):
            c = abs(float(n[2]))
            ang = math.degrees(math.acos(min(1.0, c)))
            return 3.0 <= ang <= 25.0

        res = _ransac_plane(Wr, thr[idx], acc_slope, rng, iters=1200)
        if res is None:
            break
        n_s, d_s, inl = res
        if inl.sum() < max(120, 0.02 * len(W)):
            break
        if n_s[2] < 0:
            n_s, d_s = -n_s, -d_s
        Pin = Wr[inl]
        ang = math.degrees(math.acos(min(1.0, float(n_s[2]))))
        # Horizontal component of the UP normal points DOWNHILL
        down = np.array([n_s[0], n_s[1], 0.0])
        dn = np.linalg.norm(down)
        down = down / dn if dn > 1e-9 else np.array([0.0, 1.0, 0.0])
        across = np.cross(ez, down)
        a = Pin[:, :2] @ down[:2]
        b = Pin[:, :2] @ across[:2]
        a0, a1 = np.percentile(a, [2, 98])
        b0, b1 = np.percentile(b, [2, 98])
        corners = []
        for aa, bb in ((a0, b0), (a1, b0), (a1, b1), (a0, b1)):
            xy = down[:2] * aa + across[:2] * bb
            z = -(n_s[0] * xy[0] + n_s[1] * xy[1] + d_s) / n_s[2]
            corners.append([round(float(xy[0]), 4), round(float(xy[1]), 4), round(float(z), 4)])
        slopes.append({
            "index": si,
            "normal_world": [round(float(x), 6) for x in n_s],
            "d_world": round(float(d_s), 5),
            "angle_deg": round(ang, 3),
            "downhill_azimuth_deg": round(math.degrees(math.atan2(down[0], down[1])), 2),
            "corners_world": corners,
            "z_range_m": [round(float(np.percentile(Pin[:, 2], 2)), 3), round(float(np.percentile(Pin[:, 2], 98)), 3)],
            "n_inliers": int(inl.sum()),
            "support_frac": round(float(inl.sum() / len(W)), 4),
        })
        m_full = np.zeros(len(W), dtype=bool)
        m_full[idx[inl]] = True
        slope_masks.append(m_full)
        remaining &= ~m_full

    horizon_v = None
    if intrinsics_norm is not None:
        K = np.asarray(intrinsics_norm, dtype=np.float64)
        fy, cy = float(K[1, 1]), float(K[1, 2])
        if abs(n_g[1]) > 1e-6:
            horizon_v = cy - fy * float(n_g[2]) / float(n_g[1])

    ground_pts = W[inl_g]
    gx0, gx1 = np.percentile(ground_pts[:, 0], [2, 98]) if len(ground_pts) else (-5.0, 5.0)
    gy0, gy1 = np.percentile(ground_pts[:, 1], [2, 98]) if len(ground_pts) else (1.0, 20.0)
    depth_p = np.percentile(np.linalg.norm(P, axis=1), [10, 25, 50, 75, 90])
    keep_terrain = inl_g.copy()
    for sm in slope_masks:
        keep_terrain |= sm
    keep_terrain |= remaining & (W[:, 2] < 2.5) & (W[:, 2] > -2.0)
    for wm in wall_masks:
        keep_terrain &= ~wm
    front_walls = [w_["distance_m"] for w_ in walls if abs(w_["normal_world"][1]) > 0.7]
    terrain_y_max = float(min(front_walls) - 0.15) if front_walls else 80.0
    return {
        "schema": PLANES_SCHEMA,
        "source": "moge2_points_ransac",
        "ground": ground,
        "slopes": slopes,
        "walls": walls,
        "horizon_v_norm": round(float(horizon_v), 5) if horizon_v is not None else None,
        "sky_frac": round(sky_frac, 4) if sky_frac is not None else None,
        "ground_footprint_xy": [[round(float(gx0), 3), round(float(gy0), 3)], [round(float(gx1), 3), round(float(gy1), 3)]],
        "bg_depth_percentiles_m": {f"p{k}": round(float(v), 3) for k, v in zip((10, 25, 50, 75, 90), depth_p)},
        "backdrop_distance_m": round(float(min(80.0, max(6.0, depth_p[3]))), 2),
        "n_points_used": int(len(P)),
        "_terrain_points_world": W[keep_terrain],  # stripped before JSON export
        "_terrain_y_max": terrain_y_max,
    }


def planes_from_mocap_ground(scene_geometry: dict, intrinsics_norm=None) -> dict:
    """Local/no-GPU mode: planes derived from mocap_raw.json scene_geometry.ground_plane (LOUDLY labelled)."""
    gp = (scene_geometry or {}).get("ground_plane") or {}
    source = "mocap_ground_plane"
    if not gp:
        gp = {"cam_height_m": 1.6, "pitch_deg": 0.0, "roll_deg": 0.0}
        source = "default_assumed(cam_h=1.6,pitch=0,roll=0;mocap_has_no_ground_plane)"
        _loud("[PLANES] mocap scene_geometry.ground_plane MISSING -> using ASSUMED camera height 1.6 m, pitch 0, roll 0 "
              "(re-run mocap_extract with --depth-backend moge2, or scene_extract_v12 --moge on, for measured geometry)")
    h = float(gp.get("cam_height_m", 1.6))
    pitch = float(gp.get("pitch_deg", 0.0))
    roll = float(gp.get("roll_deg", 0.0))
    n = up_normal_from_pitch_roll(pitch, roll)
    horizon_v = None
    if intrinsics_norm is not None and abs(n[1]) > 1e-6:
        K = np.asarray(intrinsics_norm, dtype=np.float64)
        horizon_v = float(K[1, 2]) - float(K[1, 1]) * float(n[2]) / float(n[1])
    bgp = (scene_geometry or {}).get("bg_depth_percentiles_m") or {}
    backdrop = float(bgp.get("p75", bgp.get("p50", 25.0)))
    return {
        "schema": PLANES_SCHEMA,
        "source": source,
        "ground": {
            "normal_cv": [round(float(x), 6) for x in n], "d": round(h, 5),
            "cam_height_m": round(h, 4), "pitch_deg": round(pitch, 3), "roll_deg": round(roll, 3),
            "cam_tilt_down_deg": round(-pitch, 3), "inlier_ratio": None,
        },
        "slopes": [], "walls": [],
        "walls_note": "no depth points (MoGe-2 off/unavailable) -> walls/slopes not measured; Blender builds a palette backdrop at backdrop_distance_m",
        "horizon_v_norm": round(horizon_v, 5) if horizon_v is not None else None,
        "sky_frac": None,
        "ground_footprint_xy": None,
        "bg_depth_percentiles_m": bgp or None,
        "backdrop_distance_m": round(float(min(80.0, max(6.0, backdrop))), 2),
    }


# =============================================================================
# 2. Terrain heightfield
# =============================================================================

def _fill_holes_nearest(Z: np.ndarray, known: np.ndarray, max_iter: int = 200) -> np.ndarray:
    Z = Z.copy()
    known = known.copy()
    if not known.any():
        return np.zeros_like(Z)
    for _ in range(max_iter):
        if known.all():
            break
        pad_z = np.pad(np.where(known, Z, 0.0), 1)
        pad_k = np.pad(known.astype(np.float64), 1)
        s = np.zeros_like(Z)
        c = np.zeros_like(Z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                s += pad_z[1 + dy:1 + dy + Z.shape[0], 1 + dx:1 + dx + Z.shape[1]]
                c += pad_k[1 + dy:1 + dy + Z.shape[0], 1 + dx:1 + dx + Z.shape[1]]
        newly = (~known) & (c > 0)
        Z[newly] = s[newly] / c[newly]
        known = known | newly
    return Z


def _median3(Z: np.ndarray) -> np.ndarray:
    pad = np.pad(Z, 1, mode="edge")
    stack = [pad[1 + dy:1 + dy + Z.shape[0], 1 + dx:1 + dx + Z.shape[1]] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    return np.median(np.stack(stack, 0), axis=0)


def build_terrain_grid(pts_world: np.ndarray, nx: int = 30, ny: int = 20, uneven_std_m: float = 0.12,
                       uneven_range_m: float = 0.35, z_band=(-2.5, 4.0), y_max: float = 80.0) -> dict:
    """Regular nx x ny vertex heightfield (cell-centred medians) over the visible ground footprint."""
    P = np.asarray(pts_world, dtype=np.float64)
    P = P[np.all(np.isfinite(P), axis=1)]
    P = P[(P[:, 2] > z_band[0]) & (P[:, 2] < z_band[1]) & (P[:, 1] > 0.3) & (P[:, 1] < y_max)]
    if len(P) < 100:
        raise ValueError(f"build_terrain_grid: only {len(P)} usable ground points")
    x0, x1 = np.percentile(P[:, 0], [4, 96])
    y0, y1 = np.percentile(P[:, 1], [4, 96])
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    dx = (x1 - x0) / max(1, nx - 1)
    dy = (y1 - y0) / max(1, ny - 1)
    ix = np.clip(np.round((P[:, 0] - x0) / max(1e-9, dx)).astype(int), 0, nx - 1)
    iy = np.clip(np.round((P[:, 1] - y0) / max(1e-9, dy)).astype(int), 0, ny - 1)
    Z = np.zeros((ny, nx))
    known = np.zeros((ny, nx), dtype=bool)
    cell = iy * nx + ix
    order = np.argsort(cell, kind="stable")
    cs = cell[order]
    zs = P[order, 2]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(cs)]])
    for s, e in zip(starts, ends):
        if e - s >= 3:
            c = cs[s]
            Z[c // nx, c % nx] = float(np.median(zs[s:e]))
            known[c // nx, c % nx] = True
    n_known = int(known.sum())
    if n_known < 6:
        raise ValueError("build_terrain_grid: too few populated cells")
    lo, hi = np.percentile(Z[known], [1, 99])
    Z = np.where(known, np.clip(Z, lo, hi), Z)
    Z = _fill_holes_nearest(Z, known)
    med = _median3(Z)
    spikes = np.abs(Z - med) > 0.5
    Z = np.where(spikes, med, Z)
    # one gentle smoothing pass (0.5 * self + 0.5 * 3x3 mean) -> natural low-poly undulation, no needle facets
    padz = np.pad(Z, 1, mode="edge")
    mean3 = sum(padz[1 + a:1 + a + Z.shape[0], 1 + b:1 + b + Z.shape[1]] for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9.0
    Z = 0.5 * Z + 0.5 * mean3
    std = float(Z.std())
    zr = float(np.percentile(Z, 95) - np.percentile(Z, 5))
    is_uneven = bool(std > uneven_std_m or zr > uneven_range_m)

    gy_, gx_ = np.gradient(Z, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx_, gy_)))
    zmin, zmax = float(Z.min()), float(Z.max())
    t = (Z - zmin) / max(1e-6, zmax - zmin)
    layer = np.where(t < 0.33, 0, np.where(t < 0.66, 1, 2))
    layer = np.minimum(2, layer + (slope_deg > 22.0).astype(int))
    names = ("low", "mid", "high")

    verts = []
    layers = []
    for j in range(ny):
        for i in range(nx):
            verts.append([round(float(xs[i]), 4), round(float(ys[j]), 4), round(float(Z[j, i]), 4)])
            layers.append(names[int(layer[j, i])])
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return {
        "schema": TERRAIN_SCHEMA,
        "nx": nx, "ny": ny,
        "x_range": [round(float(x0), 4), round(float(x1), 4)],
        "y_range": [round(float(y0), 4), round(float(y1), 4)],
        "vertices": verts,
        "faces": faces,
        "layer": layers,
        "n_tris": len(faces),
        "populated_cells": n_known,
        "height_std_m": round(std, 4),
        "height_p5_p95_range_m": round(zr, 4),
        "max_slope_deg": round(float(slope_deg.max()), 2),
        "is_uneven": is_uneven,
    }


# =============================================================================
# 3. Light estimate (CPU)
# =============================================================================

def kelvin_to_srgb(k: float) -> tuple:
    t = max(10.0, min(400.0, k / 100.0))
    r = 255.0 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    g = (99.4708025861 * math.log(t) - 161.1195681661) if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    if t >= 66:
        b = 255.0
    elif t <= 19:
        b = 0.0
    else:
        b = 138.5177312231 * math.log(t - 10) - 305.0447927307
    return tuple(float(np.clip(c / 255.0, 0.0, 1.0)) for c in (r, g, b))


def linear_rgb_to_cct(rgb_lin) -> float:
    r, g, b = (float(x) for x in rgb_lin[:3])
    X = 0.4124 * r + 0.3576 * g + 0.1805 * b
    Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    Z = 0.0193 * r + 0.1192 * g + 0.9505 * b
    s = X + Y + Z
    if s < 1e-6:
        return 6500.0
    x, y = X / s, Y / s
    n = (x - 0.3320) / (0.1858 - y) if abs(0.1858 - y) > 1e-6 else 0.0
    cct = 449.0 * n ** 3 + 3525.0 * n ** 2 + 6823.3 * n + 5520.33
    return float(np.clip(cct, 2200.0, 12000.0))


def estimate_light(frame_bgr: np.ndarray, person_boxes=None, sky_mask=None, hfov_deg: float = 60.0,
                   palette_zones: dict | None = None, work_width: int = 320) -> dict:
    import cv2
    import extract_scene_palette as esp

    H0, W0 = frame_bgr.shape[:2]
    w = min(work_width, W0)
    h = max(16, int(round(H0 * w / float(W0))))
    img = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA) if w != W0 else frame_bgr
    pmask = esp.person_mask_from_boxes(person_boxes, W0, H0, w, h)
    masks, lab, tex, sky_src = esp.compute_zone_masks(img, pmask, sky_mask=sky_mask)
    L = lab[..., 0]
    sky = masks["sky"]
    bg = ~pmask & ~sky
    rgb_lin = esp.srgb_to_linear(img[..., ::-1].astype(np.float64) / 255.0)
    mean_L = float(L[~pmask].mean()) if (~pmask).any() else float(L.mean())
    sky_frac = float(sky.mean())
    top_L = float(L[: max(1, h // 5)].mean())

    # Scene type
    if mean_L < 28.0 and top_L < 40.0:
        scene_type = "night"
    elif sky_frac < 0.02 and top_L < 72.0:
        scene_type = "indoor"
    else:
        scene_type = "day"

    # Horizontal luminance gradient on non-sky background (light from the brighter side)
    cols = np.arange(w)[None, :].repeat(h, 0)
    left = bg & (cols < w * 0.5)
    right = bg & (cols >= w * 0.5)
    gx = 0.0
    if left.sum() > 50 and right.sum() > 50:
        gx = (float(L[right].mean()) - float(L[left].mean())) / max(10.0, mean_L)

    # Shadow-side heuristic next to each person's feet (darker side = shadow side -> sun opposite)
    sh_votes = []
    for b in person_boxes or []:
        x0, y0, x1, y1 = (float(v) * w / W0 if i % 2 == 0 else float(v) * h / H0 for i, v in enumerate(b[:4]))
        bw, bh = x1 - x0, y1 - y0
        ya, yb = int(max(0, y1 - 0.06 * bh)), int(min(h, y1 + 0.05 * bh + 2))
        la0, la1 = int(max(0, x0 - 0.7 * bw)), int(max(0, x0))
        ra0, ra1 = int(min(w, x1)), int(min(w, x1 + 0.7 * bw))
        if yb - ya < 2 or la1 - la0 < 2 or ra1 - ra0 < 2:
            continue
        lv = L[ya:yb, la0:la1].mean()
        rv = L[ya:yb, ra0:ra1].mean()
        sh_votes.append(float(rv - lv) / max(10.0, mean_L))  # >0 -> left darker -> shadow left -> sun right
    sh = float(np.mean(sh_votes)) if sh_votes else 0.0

    # Brightest sky blob (sun or bright sky side in frame)
    sun_in_frame = False
    sky_peak_x = None
    if sky.sum() > 30:
        thr = np.percentile(L[sky], 97)
        peak = sky & (L >= thr)
        if peak.sum() > 3:
            sky_peak_x = float(cols[peak].mean()) / w
            if float(L[peak].mean()) > 97.0 and float(L[sky].std()) > 4.0:
                sun_in_frame = True

    side = float(np.clip(0.65 * gx + 0.35 * sh, -1.0, 1.0))  # >0 -> sun on screen-right
    if sun_in_frame and sky_peak_x is not None:
        az = (sky_peak_x - 0.5) * hfov_deg  # back-lit: sun ahead within FOV
        az_method = "sun_blob_in_sky"
    else:
        off = 35.0 + 45.0 * min(1.0, abs(side) * 4.0)
        az = 180.0 - off if side >= 0 else 180.0 + off
        az_method = "luminance_gradient+shadow_side"
    az = (az + 360.0) % 360.0

    contrast = float(np.std(L[bg])) / max(10.0, mean_L) if bg.sum() > 50 else 0.3
    if scene_type == "day":
        elev = float(np.clip(58.0 - 40.0 * contrast, 18.0, 62.0))
        if sun_in_frame:
            elev = 15.0
    elif scene_type == "night":
        elev = 35.0
    else:
        elev = 50.0

    # Key color temperature from bright, low-chroma background (non-sky) region
    bright = bg & (L >= np.percentile(L[bg], 88)) if bg.sum() > 50 else (~pmask)
    if bright.sum() < 10:
        bright = ~pmask
    mean_bright = rgb_lin[bright].mean(axis=0)
    kelvin = linear_rgb_to_cct(mean_bright)
    if scene_type == "night":
        kelvin = min(kelvin, 4200.0)

    # Sky gradient colors (top/bottom) — saturation clamped
    if sky.sum() > 30:
        rows_idx = np.nonzero(sky)[0]
        rmid = np.median(rows_idx)
        top_m = sky & (np.arange(h)[:, None] <= rmid)
        bot_m = sky & (np.arange(h)[:, None] > rmid)
        top_c = rgb_lin[top_m].mean(axis=0) if top_m.sum() > 5 else rgb_lin[sky].mean(axis=0)
        bot_c = rgb_lin[bot_m].mean(axis=0) if bot_m.sum() > 5 else top_c
        sky_src2 = "sky_pixels"
    else:
        base = (palette_zones or {}).get("sky", {}).get("dominant") or [0.55, 0.62, 0.70, 1.0]
        top_c = np.array(base[:3]) * 0.92
        bot_c = np.minimum(1.0, np.array(base[:3]) * 1.08)
        sky_src2 = "palette_sky(no_visible_sky)"
    top_rgba, _ = esp.sanitize_env_rgb(top_c)
    bot_rgba, _ = esp.sanitize_env_rgb(bot_c)

    conf = 0.25 + 0.35 * min(1.0, abs(side) * 4.0) + (0.25 if sun_in_frame else 0.0) + (0.15 if sh_votes else 0.0)
    if scene_type != "day":
        conf *= 0.6
    return {
        "schema": LIGHT_SCHEMA,
        "scene_type": scene_type,
        "sun_azimuth_deg": round(az, 2),
        "sun_elevation_deg": round(elev, 2),
        "azimuth_convention": "deg from +Y (camera forward) toward +X; 180 = sun behind camera",
        "azimuth_method": az_method,
        "key_kelvin": round(kelvin, 0),
        "key_rgb_srgb": [round(c, 4) for c in kelvin_to_srgb(kelvin)],
        "sky_top_rgba": list(top_rgba),
        "sky_bottom_rgba": list(bot_rgba),
        "sky_color_source": sky_src2,
        "sky_mask_source": sky_src,
        "sky_frac": round(sky_frac, 4),
        "mean_L": round(mean_L, 2),
        "lr_gradient": round(gx, 4),
        "shadow_side_vote": round(sh, 4),
        "contrast": round(contrast, 4),
        "sun_in_frame": bool(sun_in_frame),
        "confidence": round(float(min(1.0, conf)), 3),
    }


# =============================================================================
# 4. Auto layout (YOLO-World detections -> world placement -> builder mapping)
# =============================================================================

CLASS_CN = {
    "car": "轿车", "truck": "货车", "bus": "巴士", "motorcycle": "摩托车", "bicycle": "自行车",
    "tree": "树木", "palm tree": "棕榈树", "bush": "灌木", "chair": "椅子", "table": "桌子",
    "sofa": "沙发", "bed": "床铺", "lamp post": "路灯", "street light": "路灯", "pillar": "立柱",
    "column": "立柱", "door": "门扇", "window": "窗户", "bench": "长椅", "potted plant": "盆栽",
}

CLASS_DEPTH_RATIO = {  # typical depth (m) along view when size unknown
    "car": 4.5, "truck": 6.5, "bus": 11.0, "motorcycle": 2.0, "bicycle": 1.7, "tree": 2.5, "palm tree": 2.0,
    "bush": 1.4, "chair": 0.5, "table": 0.8, "sofa": 0.9, "bed": 2.0, "lamp post": 0.3, "street light": 0.3,
    "pillar": 0.5, "column": 0.5, "door": 0.12, "window": 0.12, "bench": 0.6, "potted plant": 0.5,
}


def ray_from_pixel(u: float, v: float, K_px) -> np.ndarray:
    fx, fy, cx, cy = K_px
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    return d


def ray_ground_intersect_cv(u, v, K_px, n_cv, cam_h):
    """Ground satisfies n.p = -h (camera at origin). Returns cv point or None if ray points above horizon."""
    d = ray_from_pixel(u, v, K_px)
    nd = float(np.asarray(n_cv) @ d)
    if nd >= -1e-6:
        return None
    t = -float(cam_h) / nd
    return d * t


def ray_plane_intersect_world(u, v, K_px, n_cv, cam_h, plane_n_world, plane_d_world):
    d_cv = ray_from_pixel(u, v, K_px)
    R = cv_to_world_basis(n_cv)
    d_w = R @ d_cv
    o_w = np.array([0.0, 0.0, float(cam_h)])
    nw = np.asarray(plane_n_world, dtype=np.float64)
    den = float(nw @ d_w)
    if abs(den) < 1e-9:
        return None
    t = -(float(nw @ o_w) + float(plane_d_world)) / den
    if t <= 0:
        return None
    return o_w + t * d_w


def _bbox_overlap_frac(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area_a


def project_bbox_to_world(bbox, K_px, n_cv, cam_h, points_cv=None, img_wh=None) -> dict | None:
    """bbox bottom-centre -> world ground contact (MoGe points first, ray-ground fallback) + metric size."""
    x0, y0, x1, y1 = (float(v) for v in bbox[:4])
    u = 0.5 * (x0 + x1)
    v = y1 - 1.0
    p_cv = None
    method = "ray_ground_plane"
    if points_cv is not None and img_wh is not None:
        Hp, Wp = points_cv.shape[:2]
        sx, sy = Wp / float(img_wh[0]), Hp / float(img_wh[1])
        pu = int(np.clip(u * sx, 0, Wp - 1))
        rows = [int(np.clip((v - k * (y1 - y0) * 0.02) * sy, 0, Hp - 1)) for k in range(0, 4)]
        cand = []
        for pv in rows:
            win = points_cv[max(0, pv - 1):pv + 2, max(0, pu - 2):pu + 3].reshape(-1, 3)
            win = win[np.all(np.isfinite(win), axis=1)]
            if len(win):
                cand.append(np.median(win, axis=0))
        if cand:
            p_cv = np.median(np.stack(cand, 0), axis=0)
            method = "moge2_points"
    if p_cv is None:
        p_cv = ray_ground_intersect_cv(u, v, K_px, n_cv, cam_h)
        if p_cv is None:
            return None
    z_fwd = float(p_cv[2])
    if z_fwd <= 0.3:
        return None
    fx, fy = float(K_px[0]), float(K_px[1])
    w_m = (x1 - x0) * z_fwd / fx
    h_m = (y1 - y0) * z_fwd / fy
    pw = cv_points_to_world(p_cv[None, :], n_cv, cam_h)[0]
    return {"foot_world": [float(pw[0]), float(pw[1]), float(pw[2])], "width_m": float(w_m), "height_m": float(h_m),
            "range_m": z_fwd, "method": method}


def map_detection_to_builder(cls: str, width_m: float, height_m: float, bbox_aspect: float, foot_xy=(0.0, 1.0)) -> dict:
    """Map an open-vocab class to a previs builder + style + kwargs (yaw in radians, forward axis per builder)."""
    cls = cls.lower().strip()
    view_yaw = math.atan2(-float(foot_xy[0]), float(foot_xy[1]))  # yaw that faces the builder's -Y toward camera
    out = {"class": cls, "name_cn": CLASS_CN.get(cls, "物件")}
    if cls in ("car", "truck"):
        side_view = bbox_aspect > 1.75
        style = "suv" if (cls == "truck" or height_m > 1.62) else "sedan"
        yaw = (view_yaw + math.pi * 0.5) if side_view else view_yaw
        scale = 1.0
        if cls == "truck":
            scale = 1.25
        out.update(module="previs_props", builder="add_car_prop", style=style, yaw=yaw, scale=scale,
                   footprint_radius_m=2.4 * scale, yaw_rule="side_view(aspect>1.75)->along X" if side_view else "front/back view")
    elif cls == "bus":
        side_view = bbox_aspect > 1.9
        out.update(module="previs_autoset", builder="add_bus_prop", style="city", yaw=(view_yaw + math.pi * 0.5) if side_view else view_yaw,
                   scale=1.0, footprint_radius_m=5.8)
    elif cls == "motorcycle":
        side_view = bbox_aspect > 1.3
        out.update(module="previs_props", builder="add_motorcycle_prop", style=None,
                   yaw=(view_yaw + math.pi * 0.5) if side_view else view_yaw, scale=1.0, footprint_radius_m=1.1)
    elif cls == "bicycle":
        side_view = bbox_aspect > 1.2
        out.update(module="previs_autoset", builder="add_bicycle_prop", style=None,
                   yaw=(view_yaw + math.pi * 0.5) if side_view else view_yaw, scale=1.0, footprint_radius_m=0.95)
    elif cls in ("tree", "palm tree", "bush"):
        if cls == "palm tree":
            style = "palm"
        elif cls == "bush":
            style = "coastal_bush"
        else:
            style = "pine" if (width_m / max(0.1, height_m)) < 0.42 else "broadleaf"
        h = float(np.clip(height_m, 0.8 if style == "coastal_bush" else 2.5, 3.0 if style == "coastal_bush" else 14.0))
        out.update(module="previs_props", builder="add_layered_tree_prop", style=style, yaw=0.0, height=h,
                   footprint_radius_m=max(0.6, 0.30 * h if style != "coastal_bush" else 0.7 * h))
    elif cls == "chair":
        style = "armchair" if width_m > 0.62 else "dining"
        out.update(module="previs_props", builder="add_chair_prop", style=style, yaw=view_yaw, footprint_radius_m=0.4)
    elif cls == "table":
        w = float(np.clip(width_m, 0.6, 2.4))
        style = "round" if 0.75 < bbox_aspect < 1.35 and w < 1.3 else "rect"
        hgt = float(np.clip(height_m, 0.42, 0.80))
        if hgt < 0.55:
            style = "tea_table"
        out.update(module="previs_props", builder="add_table_prop", style=style, yaw=view_yaw,
                   size_xyz=[w, max(0.6, min(1.2, w * 0.58)), hgt], footprint_radius_m=0.55 * w + 0.1)
    elif cls == "sofa":
        out.update(module="previs_autoset", builder="add_sofa_prop", style="three_seat" if width_m > 1.6 else "loveseat",
                   yaw=view_yaw, width=float(np.clip(width_m, 1.2, 2.8)), footprint_radius_m=0.6 * float(np.clip(width_m, 1.2, 2.8)))
    elif cls == "bed":
        out.update(module="previs_autoset", builder="add_bed_prop", style="double" if width_m > 1.3 else "single",
                   yaw=view_yaw, footprint_radius_m=1.25)
    elif cls in ("lamp post", "street light"):
        out.update(module="previs_autoset", builder="add_street_lamp_prop", style="street",
                   yaw=view_yaw, height=float(np.clip(height_m, 3.0, 9.0)), footprint_radius_m=0.4)
    elif cls in ("pillar", "column"):
        out.update(module="previs_autoset", builder="add_pillar_prop", style="round" if cls == "column" else "square",
                   yaw=view_yaw, height=float(np.clip(height_m, 2.4, 9.0)), radius=float(np.clip(0.5 * width_m, 0.15, 0.7)),
                   footprint_radius_m=float(np.clip(0.5 * width_m, 0.15, 0.7)) + 0.15)
    elif cls == "door":
        out.update(module="previs_autoset", builder="add_door_prop", style="panel", yaw=view_yaw,
                   width=float(np.clip(width_m, 0.8, 2.0)), height=float(np.clip(height_m, 1.9, 3.0)), footprint_radius_m=0.6)
    elif cls == "window":
        out.update(module="previs_autoset", builder="add_window_prop", style="framed", yaw=view_yaw,
                   width=float(np.clip(width_m, 0.6, 3.0)), height=float(np.clip(height_m, 0.6, 2.2)), footprint_radius_m=0.5)
    elif cls == "bench":
        out.update(module="previs_autoset", builder="add_bench_prop", style="park", yaw=view_yaw,
                   length=float(np.clip(width_m, 1.0, 2.4)), footprint_radius_m=0.7)
    elif cls == "potted plant":
        out.update(module="previs_autoset", builder="add_potted_plant_prop", style="pot", yaw=0.0,
                   height=float(np.clip(height_m, 0.4, 1.8)), footprint_radius_m=0.35)
    else:
        raise KeyError(f"map_detection_to_builder: unknown class '{cls}'")
    out["yaw"] = round(float(out["yaw"]), 4)
    return out


def layout_from_detections(dets: list[dict], K_px, n_cv, cam_h, img_wh, person_boxes=None, points_cv=None,
                           walls_world=None, hero_overlap_max: float = 0.35, min_conf: float = 0.12) -> dict:
    """dets: [{"cls": str, "conf": float, "bbox": [x0,y0,x1,y1]}] in image pixels."""
    items, skipped = [], []
    dets = sorted(dets, key=lambda d: -float(d.get("conf", 0.0)))
    kept_boxes = []
    for d in dets:
        cls = str(d["cls"]).lower()
        bb = [float(x) for x in d["bbox"][:4]]
        conf = float(d.get("conf", 0.0))
        if conf < min_conf:
            skipped.append({"cls": cls, "bbox": bb, "reason": f"conf {conf:.2f} < {min_conf}"})
            continue
        ov = max((_bbox_overlap_frac(bb, pb) for pb in (person_boxes or [])), default=0.0)
        if ov > hero_overlap_max:
            skipped.append({"cls": cls, "bbox": bb, "reason": f"overlaps tracked person {ov:.2f}"})
            continue
        dup = next((kb for kb in kept_boxes if _bbox_overlap_frac(bb, kb) > 0.7 and _bbox_overlap_frac(kb, bb) > 0.7), None)
        if dup is not None:
            skipped.append({"cls": cls, "bbox": bb, "reason": "duplicate of higher-confidence box"})
            continue
        if cls == "window":
            # Windows: centre ray -> nearest detected wall plane; without walls they are skipped (logged)
            if not walls_world:
                skipped.append({"cls": cls, "bbox": bb, "reason": "window needs a wall plane (none detected)"})
                continue
            u, v = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
            best = None
            for wl in walls_world:
                nw = np.array(wl["normal_world"], dtype=np.float64)
                dw = float(wl["distance_m"])  # wall points satisfy n.p = -distance (normal faces the camera)
                hit = ray_plane_intersect_world(u, v, K_px, n_cv, cam_h, nw, dw)
                if hit is not None and (best is None or np.linalg.norm(hit) < np.linalg.norm(best[0])):
                    best = (hit, wl)
            if best is None:
                skipped.append({"cls": cls, "bbox": bb, "reason": "window ray misses every wall"})
                continue
            hit, wl = best
            rng_m = float(np.linalg.norm(hit - np.array([0, 0, cam_h])))
            w_m = (bb[2] - bb[0]) * rng_m / float(K_px[0])
            h_m = (bb[3] - bb[1]) * rng_m / float(K_px[1])
            nwv = np.array(wl["normal_world"])
            m = map_detection_to_builder(cls, w_m, h_m, (bb[2] - bb[0]) / max(1.0, bb[3] - bb[1]), (hit[0], hit[1]))
            m["yaw"] = round(math.atan2(float(nwv[0]), -float(nwv[1])), 4)
            loc = [round(float(hit[0] + nwv[0] * 0.04), 4), round(float(hit[1] + nwv[1] * 0.04), 4), 0.0]
            m.update(location=loc, sill_z=round(float(max(0.3, hit[2] - 0.5 * h_m)), 3), conf=round(conf, 3), bbox=bb,
                     method="ray_wall_plane", size_m=[round(w_m, 3), round(h_m, 3)])
            items.append(m)
            kept_boxes.append(bb)
            continue
        pr = project_bbox_to_world(bb, K_px, n_cv, cam_h, points_cv=points_cv, img_wh=img_wh)
        if pr is None:
            skipped.append({"cls": cls, "bbox": bb, "reason": "bbox bottom above horizon / invalid depth"})
            continue
        fx, fy, fz = pr["foot_world"]
        aspect = (bb[2] - bb[0]) / max(1.0, bb[3] - bb[1])
        m = map_detection_to_builder(cls, pr["width_m"], pr["height_m"], aspect, (fx, fy))
        # Push the object's centre half a depth behind the visible contact point (seen from the camera)
        dep = CLASS_DEPTH_RATIO.get(cls, 0.5)
        if m["builder"] in ("add_car_prop", "add_bus_prop", "add_motorcycle_prop", "add_bicycle_prop"):
            side_on = abs(math.sin(m["yaw"] - math.atan2(-fx, fy))) > 0.7
            half_w = {"add_car_prop": 0.92, "add_bus_prop": 1.25, "add_motorcycle_prop": 0.20, "add_bicycle_prop": 0.15}[m["builder"]]
            dep = half_w * float(m.get("scale", 1.0)) if side_on else dep * 0.5
        else:
            dep = dep * 0.5
        r_xy = math.hypot(fx, fy)
        ux, uy = (fx / r_xy, fy / r_xy) if r_xy > 1e-6 else (0.0, 1.0)
        cx_, cy_ = fx + ux * dep, fy + uy * dep
        m.update(location=[round(cx_, 4), round(cy_, 4), 0.0], contact_world=[round(fx, 4), round(fy, 4), round(fz, 4)],
                 conf=round(conf, 3), bbox=bb, method=pr["method"], size_m=[round(pr["width_m"], 3), round(pr["height_m"], 3)],
                 range_m=round(pr["range_m"], 3))
        items.append(m)
        kept_boxes.append(bb)
    return {"schema": LAYOUT_SCHEMA, "items": items, "skipped": skipped}


def _resolve_yoloworld_weights(weights: str) -> str:
    """Prefer pre-baked Docker weight cache so 4090 shots never re-download per clip."""
    p = Path(weights)
    if p.is_file():
        return str(p)
    env_p = os.environ.get("WM_YOLOWORLD_WEIGHTS", "").strip()
    if env_p and Path(env_p).is_file():
        return env_p
    for cand in (
        Path("/root/.cache/wm_yolo") / p.name,
        Path.home() / ".cache" / "wm_yolo" / p.name,
    ):
        if cand.is_file():
            return str(cand)
    return weights


def run_yoloworld(frame_bgr, classes=LAYOUT_CLASSES, weights=YOLOWORLD_WEIGHTS, conf=0.12, device=None) -> list[dict]:
    """Requires `ultralytics` (AGPL-3.0). Raises ImportError/RuntimeError — caller decides (never silent)."""
    from ultralytics import YOLOWorld  # noqa: WPS433 (deliberate lazy import)

    resolved = _resolve_yoloworld_weights(str(weights))
    m = YOLOWorld(resolved)
    m.set_classes(list(classes))
    kw = {"conf": conf, "verbose": False}
    if device:
        kw["device"] = device
    res = m.predict(frame_bgr, **kw)
    out = []
    for r in res:
        names = r.names
        for b in r.boxes:
            ci = int(b.cls.item())
            out.append({"cls": str(names[ci]), "conf": float(b.conf.item()), "bbox": [float(x) for x in b.xyxy[0].tolist()]})
    return out


def emit_layout_build_script(layout: dict, shot_key: str, path: Path, collection_name: str = "场景环境"):
    lines = [
        '"""Auto-generated by scene_extract_v12.py — explicit builder calls for auto_layout items.',
        f"Shot {shot_key}. Run inside Blender (scripts dir on sys.path). Coordinates: canonical camera world (camera at (0,0,h) looking +Y).",
        'Prefer previs_autoset.build_auto_set(bundle) which also snaps bases to terrain & clears hero footprints."""',
        "import sys",
        f"sys.path.insert(0, r\"{SCRIPT_DIR}\")",
        "import previs_props as pp",
        "import previs_autoset as pa",
        f'COL = "{collection_name}"',
        "",
    ]
    for i, it in enumerate(layout.get("items", []), 1):
        nm = f'{it["name_cn"]}_自动{i:02d}_{shot_key}'
        loc = tuple(it["location"])
        mod = "pp" if it["module"] == "previs_props" else "pa"
        b = it["builder"]
        args = [f'name="{nm}"', f"location={loc}", f"yaw={it['yaw']}", "collection_name=COL"]
        if b in ("add_car_prop",):
            args += [f'style="{it["style"]}"', f"scale={it.get('scale', 1.0)}"]
        elif b == "add_layered_tree_prop":
            args += [f'style="{it["style"]}"', f"height={it['height']:.2f}", f"seed={i}"]
        elif b == "add_chair_prop":
            args += [f'style="{it["style"]}"']
        elif b == "add_table_prop":
            args += [f'style="{it["style"]}"', f"size_xyz={tuple(round(x, 3) for x in it['size_xyz'])}"]
        elif b in ("add_street_lamp_prop", "add_potted_plant_prop"):
            args += [f"height={it['height']:.2f}"]
        elif b == "add_pillar_prop":
            args += [f'style="{it["style"]}"', f"height={it['height']:.2f}", f"radius={it['radius']:.3f}"]
        elif b == "add_door_prop":
            args += [f"width={it['width']:.2f}", f"height={it['height']:.2f}"]
        elif b == "add_window_prop":
            args += [f"width={it['width']:.2f}", f"height={it['height']:.2f}", f"sill_z={it.get('sill_z', 0.9):.2f}"]
        elif b == "add_sofa_prop":
            args += [f"width={it['width']:.2f}"]
        elif b == "add_bench_prop":
            args += [f"length={it['length']:.2f}"]
        elif b == "add_bed_prop":
            args += [f'style="{it["style"]}"']
        lines.append(f"{mod}.{b}({', '.join(args)})  # {it['class']} conf={it['conf']} via {it['method']}")
    if not layout.get("items"):
        lines.append("# (no layout items for this shot)")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 5. MoGe-2 keyframe inference
# =============================================================================

def load_moge(device: str):
    import torch
    from moge.model.v2 import MoGeModel

    dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = MoGeModel.from_pretrained(MOGE_MODEL_ID).to(dev).eval()
    return model, dev


def moge_infer_keyframe(model, dev, frame_bgr, max_side: int = 960) -> dict:
    import cv2
    import torch

    h, w = frame_bgr.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if s < 0.999:
        rgb = cv2.resize(rgb, (max(64, int(w * s)), max(64, int(h * s))), interpolation=cv2.INTER_AREA)
    ten = torch.tensor(rgb / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)
    with torch.inference_mode():
        out = model.infer(ten)
    pts = out["points"].detach().cpu().numpy().astype(np.float64)
    mask = out["mask"].detach().cpu().numpy().astype(bool) if "mask" in out else np.all(np.isfinite(pts), axis=-1)
    normal = out["normal"].detach().cpu().numpy() if "normal" in out else None
    K = out["intrinsics"].detach().cpu().numpy().astype(np.float64) if "intrinsics" in out else None
    pts[~mask] = np.nan
    return {"points": pts, "mask": mask, "normal": normal, "intrinsics_norm": K, "size": [rgb.shape[1], rgb.shape[0]]}


# =============================================================================
# 6. Orchestrator
# =============================================================================

def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def hero_footprints_for_shot(tracks, f0, f1, K_px, n_cv, cam_h, min_frac=0.10) -> list:
    out = []
    span = max(1, f1 - f0 + 1)
    for tr in tracks or []:
        fr = tr.get("frames", {})
        bbs = [fr[str(f)]["bbox"] for f in range(f0, f1 + 1) if str(f) in fr and "bbox" in fr[str(f)]]
        if len(bbs) < max(2, min_frac * span):
            continue
        feet = []
        for bb in bbs[:: max(1, len(bbs) // 40)]:
            p = ray_ground_intersect_cv(0.5 * (bb[0] + bb[2]), bb[3] - 1.0, K_px, n_cv, cam_h)
            if p is not None and p[2] < 60.0:
                feet.append(cv_points_to_world(p[None, :], n_cv, cam_h)[0][:2])
        if feet:
            F = np.array(feet)
            c = np.median(F, axis=0)
            r = float(np.clip(np.percentile(np.linalg.norm(F - c, axis=1), 90) + 0.6, 0.6, 6.0))
            out.append([round(float(c[0]), 3), round(float(c[1]), 3), round(r, 3), int(tr.get("track_id", -1))])
    return out


def run(args) -> dict:
    import cv2
    import extract_scene_palette as esp

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mocap = json.loads(Path(args.mocap).read_text(encoding="utf-8"))
    meta = mocap.get("meta", {})
    sg = mocap.get("scene_geometry") or {}
    tracks = mocap.get("tracks") or []

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    VW, VH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    N = int(meta.get("frames") or cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 24.0)
    MW, MH = int(meta.get("width") or VW), int(meta.get("height") or VH)

    if args.person_boxes:
        boxes, bmeta = esp.load_person_boxes(args.person_boxes)
        BW, BH = int(bmeta.get("width", MW) or MW), int(bmeta.get("height", MH) or MH)
    else:
        boxes, BW, BH = {}, MW, MH
        for tr in tracks:
            for fk, fd in tr.get("frames", {}).items():
                if "bbox" in fd:
                    boxes.setdefault(fk, []).append(fd["bbox"])
    bsx, bsy = VW / float(BW), VH / float(BH)
    msx, msy = VW / float(MW), VH / float(MH)

    lens = float(sg.get("estimated_lens_mm_36") or args.lens_mm)
    lens_src = "mocap_scene_geometry" if sg.get("estimated_lens_mm_36") else "cli_default"
    K_px_video = (VW * lens / 36.0, VW * lens / 36.0, VW * 0.5, VH * 0.5)

    # ---- backend availability (explicit vs auto)
    moge_model, moge_dev, moge_status = None, None, "off"
    if args.moge in ("on", "auto"):
        try:
            import torch  # noqa: F401
            if args.moge == "auto" and not torch.cuda.is_available():
                raise RuntimeError("CUDA not available (auto mode refuses multi-minute CPU MoGe-2)")
            moge_model, moge_dev = load_moge(args.device)
            moge_status = f"moge2:{MOGE_MODEL_ID}@{moge_dev}"
            _log(f"MoGe-2 loaded ({moge_status})")
        except Exception as e:  # explicit handling below — never silent
            if args.moge == "on":
                raise RuntimeError(f"--moge on requested but MoGe-2 is unavailable: {type(e).__name__}: {e}") from e
            moge_status = f"unavailable({type(e).__name__}: {e})"
            _loud(f"[MOGE] AUTO: MoGe-2 unavailable -> planes derived from mocap ground plane. Reason: {type(e).__name__}: {e}")
    layout_status = "off"
    yolo_ready = False
    if args.layout in ("yoloworld", "auto"):
        try:
            import ultralytics  # noqa: F401
            yolo_ready = True
            layout_status = f"yoloworld:{YOLOWORLD_WEIGHTS}"
        except Exception as e:
            if args.layout == "yoloworld":
                raise RuntimeError(f"--layout yoloworld requested but ultralytics/YOLO-World is unavailable: {type(e).__name__}: {e}") from e
            layout_status = f"unavailable({type(e).__name__}: {e})"
            _loud(f"[LAYOUT] AUTO: YOLO-World unavailable -> auto layout SKIPPED. Reason: {type(e).__name__}: {e}")

    cuts = sorted({int(c) for c in (mocap.get("cuts") or [1])} | {1})
    shots = esp.shot_ranges(cuts, N)
    max_moge_shots = int(getattr(args, "max_moge_shots", 0) or 0)
    heavy_shot_keys = {k for k, _, _ in shots}
    if max_moge_shots > 0 and len(shots) > max_moge_shots:
        # Always keep S01 + the longest shots up to max_moge_shots (reuses geometry on rapid reaction cutaways!)
        ranked = sorted(shots[1:], key=lambda it: -(it[2] - it[1]))
        heavy_shot_keys = {shots[0][0]} | {k for k, _, _ in ranked[: max(0, max_moge_shots - 1)]}
        _log(f"V12.12 fast mode: running MoGe-2/YOLO on {len(heavy_shot_keys)}/{len(shots)} representative shot(s): {sorted(heavy_shot_keys)}")
    _log(f"video {VW}x{VH} @ {fps:.2f}fps, {N} frames, {len(shots)} shot(s); moge={moge_status}; layout={layout_status}")

    bundle_shots = []
    palette_shots = []
    last_heavy_geo = None
    for key, f0, f1 in shots:
        t_s = time.time()
        sdir = out_dir / key
        sdir.mkdir(parents=True, exist_ok=True)
        kfs = esp.pick_keyframes(f0, f1, boxes, VW, VH, n=max(1, min(3, args.keyframes_per_shot)), box_scale=(bsx, bsy))
        frames = {f: esp.read_frame(cap, f) for f in kfs}
        pboxes = {f: esp.scale_boxes(boxes.get(str(f), []), bsx, bsy) for f in kfs}
        run_heavy = (key in heavy_shot_keys) or (last_heavy_geo is None)

        planes, terrain, moge_out = None, None, {}
        if not run_heavy and last_heavy_geo is not None:
            planes = json.loads(json.dumps(last_heavy_geo["planes"]))
            terrain = json.loads(json.dumps(last_heavy_geo["terrain"]))
            K_px_video = last_heavy_geo["K_px_video"]
            lens = last_heavy_geo["lens"]
            lens_src = f"reused:{last_heavy_geo['shot_key']}"
        elif moge_model is not None:
            best_planes = None
            for f in kfs:
                mo = moge_infer_keyframe(moge_model, moge_dev, frames[f])
                moge_out[f] = mo
                Hp, Wp = mo["points"].shape[:2]
                pm = esp.person_mask_from_boxes(pboxes[f], VW, VH, Wp, Hp, pad_x=0.12, pad_y=0.06)
                gp_m = sg.get("ground_plane") or {}
                prior = up_normal_from_pitch_roll(gp_m["pitch_deg"], gp_m.get("roll_deg", 0.0)) if "pitch_deg" in gp_m else None
                pl = None
                try:
                    pl = fit_env_planes(mo["points"], valid_mask=~pm, intrinsics_norm=mo["intrinsics_norm"], seed=f,
                                        prior_up_cv=prior, prior_tol_deg=8.0)
                except ValueError as e_prior:
                    if prior is not None:
                        try:
                            pl = fit_env_planes(mo["points"], valid_mask=~pm, intrinsics_norm=mo["intrinsics_norm"], seed=f,
                                                prior_up_cv=None)
                            _log(f"{key} f={f}: relaxed global ground prior ({e_prior}) -> per-shot RANSAC ok")
                        except ValueError as e_free:
                            _loud(f"[PLANES] {key} f={f}: {e_free} (close-up / occluded floor)")
                    else:
                        _loud(f"[PLANES] {key} f={f}: {e_prior} (close-up / occluded floor)")
                if pl is not None and (best_planes is None or (pl["ground"]["inlier_ratio"] or 0) > (best_planes[1]["ground"]["inlier_ratio"] or 0)):
                    best_planes = (f, pl)
            if best_planes is not None:
                kf_geo, planes = best_planes
                mo = moge_out[kf_geo]
                K = mo["intrinsics_norm"]
                if K is not None:
                    K_px_video = (float(K[0, 0]) * VW, float(K[1, 1]) * VH, float(K[0, 2]) * VW, float(K[1, 2]) * VH)
                    lens = float(K[0, 0]) * 36.0
                    lens_src = "moge2_intrinsics"
                try:
                    terrain = build_terrain_grid(planes["_terrain_points_world"], y_max=planes["_terrain_y_max"])
                except ValueError as e:
                    terrain = {"schema": TERRAIN_SCHEMA, "is_uneven": False, "skipped": f"terrain failed: {e}"}
                    _loud(f"[TERRAIN] {key}: {e}")
                if not terrain.get("is_uneven", False) and "vertices" in terrain:
                    terrain = {"schema": TERRAIN_SCHEMA, "is_uneven": False, "height_std_m": terrain["height_std_m"],
                               "skipped": "flat scene (height std/range below threshold) -> flat ground only"}
            else:
                mo0 = moge_out[kfs[0]]
                K = mo0.get("intrinsics_norm")
                if K is not None:
                    K_px_video = (float(K[0, 0]) * VW, float(K[1, 1]) * VH, float(K[0, 2]) * VW, float(K[1, 2]) * VH)
                    lens = float(K[0, 0]) * 36.0
                    lens_src = "moge2_intrinsics"
                    K_norm = K
                else:
                    K_norm = np.array([[K_px_video[0] / VW, 0, 0.5], [0, K_px_video[1] / VH, 0.5], [0, 0, 1]])
                planes = planes_from_mocap_ground(sg, intrinsics_norm=K_norm)
                terrain = {"schema": TERRAIN_SCHEMA, "is_uneven": False,
                           "skipped": "no visible floor below camera in keyframes -> mocap_ground_plane fallback"}
                _loud(f"[PLANES] {key}: no visible floor in {len(kfs)} keyframe(s); using mocap_ground_plane (cam_h={planes['ground']['cam_height_m']}m)")
        else:
            K_norm = np.array([[K_px_video[0] / VW, 0, 0.5], [0, K_px_video[1] / VH, 0.5], [0, 0, 1]])
            planes = planes_from_mocap_ground(sg, intrinsics_norm=K_norm)
            terrain = {"schema": TERRAIN_SCHEMA, "is_uneven": False, "skipped": "no depth points (MoGe-2 off/unavailable)"}
            _log(f"{key}: planes source = mocap_ground_plane (cam_h={planes['ground']['cam_height_m']}m pitch={planes['ground']['pitch_deg']})")

        n_cv = np.array(planes["ground"]["normal_cv"], dtype=np.float64)
        cam_h = float(planes["ground"]["cam_height_m"])

        # palette (uses MoGe invalid-depth mask as sky when available)
        pals = []
        for f in kfs:
            sky_mask = (~moge_out[f]["mask"]) if f in moge_out else None
            p = esp.extract_palette_from_frame(frames[f], pboxes[f], sky_mask=sky_mask)
            p["frame"] = f
            pals.append(p)
        pal_m = esp.merge_palettes(pals)
        palette_shots.append({"shot_key": key, "frame_range": [f0, f1], "keyframes": kfs, "zones": pal_m["zones"],
                              "keyframe_meta": [p["meta"] | {"frame": p["frame"]} for p in pals]})

        kf0 = kfs[0]
        hfov = 2.0 * math.degrees(math.atan(0.5 * VW / K_px_video[0]))
        light = estimate_light(frames[kf0], pboxes[kf0], sky_mask=(~moge_out[kf0]["mask"]) if kf0 in moge_out else None,
                               hfov_deg=hfov, palette_zones=pal_m["zones"])

        # auto layout
        if not run_heavy and last_heavy_geo is not None:
            layout = json.loads(json.dumps(last_heavy_geo["layout"]))
            layout["status"] = f"reused:{last_heavy_geo['shot_key']}"
        elif yolo_ready:
            try:
                dets = run_yoloworld(frames[kf0], device=("cuda:0" if args.device == "cuda" else "cpu"))
            except Exception as e:
                if args.layout == "yoloworld":
                    raise RuntimeError(f"YOLO-World inference failed: {type(e).__name__}: {e}") from e
                _loud(f"[LAYOUT] AUTO: YOLO-World inference failed on {key} -> layout skipped: {type(e).__name__}: {e}")
                dets = None
            if dets is not None:
                pts_cv = moge_out[kf0]["points"] if kf0 in moge_out else None
                layout = layout_from_detections(dets, K_px_video, n_cv, cam_h, (VW, VH), person_boxes=pboxes[kf0],
                                                points_cv=pts_cv, walls_world=planes.get("walls"))
                layout["status"] = layout_status
                layout["n_detections"] = len(dets)
            else:
                layout = {"schema": LAYOUT_SCHEMA, "items": [], "skipped": [], "status": "inference_failed"}
        else:
            layout = {"schema": LAYOUT_SCHEMA, "items": [], "skipped": [], "status": layout_status}
        layout["keyframe"] = kf0

        K_px_meta = (K_px_video[0] / msx, K_px_video[1] / msy, K_px_video[2] / msx, K_px_video[3] / msy)
        heroes = hero_footprints_for_shot(tracks, f0, f1, K_px_meta, n_cv, cam_h)
        Mcam = camera_blender_matrix(n_cv)
        camera = {
            "location": [0.0, 0.0, round(cam_h, 4)],
            "matrix_world_3x3": [[round(float(x), 6) for x in row] for row in Mcam],
            "rotation_euler_xyz_rad": [round(x, 6) for x in matrix_to_euler_xyz(Mcam)],
            "lens_mm": round(lens, 3), "lens_source": lens_src, "sensor_width_mm": 36.0,
            "resolution": [VW, VH],
        }

        planes_json = _strip_private(planes)
        if run_heavy:
            last_heavy_geo = {
                "shot_key": key,
                "planes": planes_json,
                "terrain": terrain,
                "layout": layout,
                "K_px_video": K_px_video,
                "lens": lens,
            }
        (sdir / "env_planes.json").write_text(json.dumps(planes_json, indent=2, ensure_ascii=False), encoding="utf-8")
        (sdir / "terrain_grid.json").write_text(json.dumps(terrain, ensure_ascii=False), encoding="utf-8")
        (sdir / "light_estimate.json").write_text(json.dumps(light, indent=2, ensure_ascii=False), encoding="utf-8")
        (sdir / "auto_layout.json").write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")
        emit_layout_build_script(layout, key, sdir / "auto_layout_build.py")
        bundle_shots.append({
            "shot_key": key, "frame_range": [f0, f1], "keyframes": kfs,
            "camera": camera, "palette": pal_m["zones"], "env_planes": planes_json, "terrain_grid": terrain,
            "light_estimate": light, "auto_layout": layout, "hero_footprints": heroes,
            "timing_s": round(time.time() - t_s, 2),
        })
        _log(f"{key} [{f0}-{f1}] kf={kfs} walls={len(planes_json['walls'])} slopes={len(planes_json['slopes'])} "
             f"terrain={'uneven' if terrain.get('is_uneven') else 'flat/skip'} light={light['scene_type']} "
             f"az={light['sun_azimuth_deg']} el={light['sun_elevation_deg']} K={light['key_kelvin']} "
             f"layout={len(layout['items'])} heroes={len(heroes)} ({time.time() - t_s:.1f}s)")
    cap.release()

    pal_json = esp.build_palette_json(args.video, VW, VH, fps, N, palette_shots,
                                      esp.merge_palettes([{"zones": s["zones"]} for s in palette_shots])["zones"])
    (out_dir / "scene_palette.json").write_text(json.dumps(pal_json, indent=2, ensure_ascii=False), encoding="utf-8")
    bundle = {
        "schema": BUNDLE_SCHEMA, "version": "12.5",
        "video": str(args.video), "mocap": str(args.mocap),
        "meta": {"width": VW, "height": VH, "fps": fps, "frames": N},
        "backends": {"moge": moge_status, "layout": layout_status, "palette": "kmeans_lab_cpu", "light": "heuristic_cpu"},
        "world_convention": "Z-up metres, ground Z=0, camera at (0,0,cam_h) looking +Y (canonical per shot)",
        "palette_global": pal_json["global"],
        "shots": bundle_shots,
        "elapsed_s": round(time.time() - t_all, 2),
    }
    (out_dir / "scene_bundle_v12.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    _log(f"wrote {out_dir / 'scene_bundle_v12.json'} ({len(bundle_shots)} shot(s), {bundle['elapsed_s']}s)")
    return bundle


def main(argv=None):
    ap = argparse.ArgumentParser(description="V12.5 automatic colored 3D background extractor")
    ap.add_argument("--video", required=True)
    ap.add_argument("--mocap", required=True, help="mocap_raw.json (wm_mocap_v12.0)")
    ap.add_argument("--person-boxes", default="", help="person_boxes.json (default: boxes from mocap tracks)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--moge", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--layout", choices=("auto", "yoloworld", "off"), default="auto")
    ap.add_argument("--keyframes-per-shot", type=int, default=1)
    ap.add_argument("--max-moge-shots", type=int, default=0, help="V12.12 fast mode: run MoGe-2/YOLO on at most N longest shots (0=all); shorter cutaway shots reuse nearest heavy shot geometry")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lens-mm", type=float, default=35.0, help="fallback lens when mocap lacks estimated_lens_mm_36")
    args = ap.parse_args(argv)
    if not 1 <= args.keyframes_per_shot <= 3:
        raise SystemExit("--keyframes-per-shot must be 1..3")
    return run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
