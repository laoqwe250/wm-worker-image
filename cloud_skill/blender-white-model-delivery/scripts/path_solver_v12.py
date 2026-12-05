#!/usr/bin/env python3
"""
path_solver_v12.py -- V12.5 motion-path upgrade (pure numpy; NO bpy import, scipy optional).

World convention (matches blender_kit / mocap_retarget): Blender Z-up, ground Z=0, metres.

Public API
----------
Foot contacts / anti foot-sliding
  pin_foot_contacts(root_xyz, ankle_l, ankle_r, contact_l, contact_r, on_thr=0.55, off_thr=0.40,
                    min_len=3, ramp=4, rest_ankle_z=0.086, smooth_sigma=2.0) -> dict
  foot_contact_from_mocap_track(track_doc, f_lo, f_hi, fps=30.0) -> dict
  estimate_foot_contact_velocity(ankle_xyz, fps, ...) -> (N,) contact probability
  retarget_leg_proportions(root_xyz, ankle_l, ankle_r, joints24=None, subject_leg_m=None, ...) -> dict
      (V12.5 crouch fix: scale subject leg proportions onto the rig BEFORE pinning)
  root_height_for_leg_reach(root_xyz, ankle_l, ankle_r, yaw_rad=None, ...) -> ((N,3) root with lowered Z, stats)
      (last-resort safety only: knee_margin 2 mm, max_drop 4 cm; smooths only the extra drop)
  toe_roll_pitch(ankle_target, contact_segments, ...) -> (N,) foot pitch keeping toes grounded on heel-off

Global multi-actor trajectory QP
  solve_multi_actor_paths_qp(actors, n_frames, obstacles=None, d_min=0.48, weights=None,
                             max_iters=25, ...) -> dict
  drape_paths_on_ground(paths_xy, height_fn=None) -> (A,N) Z
  banded_cholesky_solve(ab_lower, b, block=None) -> x        (own numpy banded SPD solver)
  solve_banded_spd(ab_lower, b, backend="auto") -> (x, backend_used)

Off-screen / occlusion gaps
  projection_matrices_from_camera_track(doc) -> {frame: (3,4) world->pixel}
  project_points(P, xyz) -> (u, v, w)
  fill_track_gaps_spline(frames, xyz, observed_mask, cam_proj=None, img_w=None, img_h=None,
                         border_frac=0.04, margin_px=40, max_extrap=60, ...) -> dict

House rules: deterministic, no silent fallbacks (every fallback is reported in the returned
dict), no single-frame jumps (all blends are smootherstep / Hermite / zero-phase smoothing).
"""
from __future__ import annotations

import math
import time

import numpy as np

try:  # optional fast path only -- every code path also works without scipy
    from scipy.linalg import solveh_banded as _scipy_solveh_banded  # type: ignore
    HAVE_SCIPY = True
except ImportError:  # explicit: scipy simply not installed (Blender bundled python)
    _scipy_solveh_banded = None
    HAVE_SCIPY = False

REST_ANKLE_Z = 0.086
RIG_HIP_Z = 0.895
RIG_HIP_SX = 0.094
RIG_LEG_LEN = 0.809  # thigh 0.415 + shin 0.394 (create_blockman)
# SMPL-24 leg chains (hip, knee, ankle) and template pelvis-joint height above the hip joints
SMPL_LEG_L = (1, 4, 7)
SMPL_LEG_R = (2, 5, 8)
SMPL_PELVIS_ABOVE_HIP_PER_LEG = 0.1176  # SMPL neutral template: 0.091 m / 0.774 m leg

__all__ = [
    "pin_foot_contacts", "foot_contact_from_mocap_track", "estimate_foot_contact_velocity",
    "subject_leg_length_from_joints24", "retarget_leg_proportions", "gvhmr_to_shot_world", "transform_gvhmr_track",
    "root_height_for_leg_reach", "toe_roll_pitch", "solve_multi_actor_paths_qp", "drape_paths_on_ground",
    "banded_cholesky_solve", "solve_banded_spd", "projection_matrices_from_camera_track",
    "project_points", "fill_track_gaps_spline", "smootherstep", "second_diff_max",
]


# ----------------------------------------------------------------------------------------------
# Small numeric helpers
# ----------------------------------------------------------------------------------------------
def smootherstep(t):
    """Perlin smootherstep 6t^5-15t^4+10t^3 on clipped t (C2: zero 1st/2nd derivative at 0 and 1)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def second_diff_max(x) -> float:
    """max |x[f+1] - 2 x[f] + x[f-1]| (vector norm over trailing axis when x is (N,D))."""
    x = np.asarray(x, dtype=float)
    if x.shape[0] < 3:
        return 0.0
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    if d2.ndim == 1:
        return float(np.max(np.abs(d2)))
    return float(np.max(np.linalg.norm(d2, axis=-1)))


def _gauss_smooth(x, sigma):
    """Zero-phase Gaussian smoothing along axis 0 with odd (point) reflection at both ends,
    which preserves linear trends at the boundaries (no end flattening)."""
    x = np.asarray(x, dtype=float)
    if sigma <= 0.0 or x.shape[0] < 3:
        return x.copy()
    rad = int(math.ceil(3.0 * sigma))
    rad = min(rad, x.shape[0] - 1)
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
    k /= k.sum()
    head = 2.0 * x[0] - x[rad:0:-1]
    tail = 2.0 * x[-1] - x[-2:-rad - 2:-1]
    xp = np.concatenate([head, x, tail], axis=0)
    if xp.ndim == 1:
        return np.convolve(xp, k, mode="valid")
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        out[:, j] = np.convolve(xp[:, j], k, mode="valid")
    return out


def _interp_nans(arr):
    """Linear gap fill along axis 0 with edge hold. arr (N,) or (N,D). Returns (filled, n_missing).
    Raises when a column is entirely missing (caller must handle explicitly)."""
    a = np.array(arr, dtype=float, copy=True)
    one_d = a.ndim == 1
    if one_d:
        a = a[:, None]
    n_missing = 0
    idx = np.arange(a.shape[0])
    for j in range(a.shape[1]):
        good = np.isfinite(a[:, j])
        if not good.any():
            raise ValueError("_interp_nans: column entirely missing -- cannot gap fill")
        n_missing = max(n_missing, int((~good).sum()))
        if not good.all():
            a[~good, j] = np.interp(idx[~good], idx[good], a[good, j])
    return (a[:, 0] if one_d else a), n_missing


def _runs(mask):
    """Contiguous True runs of a bool array -> list of (start, end) inclusive."""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _theil_sen_slope(t, y):
    """Robust slope (median of pairwise slopes). y (k,) or (k,D)."""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size < 2:
        return np.zeros(y.shape[1:]) if y.ndim > 1 else 0.0
    i, j = np.triu_indices(t.size, k=1)
    dt = (t[j] - t[i])
    if y.ndim == 1:
        return float(np.median((y[j] - y[i]) / dt))
    return np.median((y[j] - y[i]) / dt[:, None], axis=0)


# ----------------------------------------------------------------------------------------------
# 1. Foot-contact pinning
# ----------------------------------------------------------------------------------------------
def _hysteresis(p, on_thr, off_thr):
    out = np.zeros(p.shape[0], dtype=bool)
    state = False
    for i, v in enumerate(p):
        if (not state) and v >= on_thr:
            state = True
        elif state and v < off_thr:
            state = False
        out[i] = state
    return out


def _contact_segments(p, on_thr, off_thr, min_len, bridge=1):
    """Schmitt-trigger contact state -> bridge <=bridge-frame dropouts -> drop segments < min_len."""
    st = _hysteresis(p, on_thr, off_thr)
    segs = _runs(st)
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] - 1 <= bridge:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s, e) for s, e in merged if (e - s + 1) >= int(min_len)]


def _extent_xy(xy):
    """Max pairwise distance of a small (L,2) point set."""
    if xy.shape[0] < 2:
        return 0.0
    d = xy[:, None, :] - xy[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


def _end_slope(vals, idx_list):
    """Mean first difference over a few consecutive indices (robust local slope)."""
    if len(idx_list) < 2:
        return np.zeros(vals.shape[1:])
    v = vals[np.asarray(idx_list)]
    return np.diff(v, axis=0).mean(axis=0)


def _heel_lift_weight(z, prob, on_thr, heel_lift_m, flat_tol=0.010):
    """0 while the heel is down (ankle within flat_tol of its stance ground level), smoothly -> 1 once the
    ankle has risen heel_lift_m above it (heel-off / toe-roll phase). Ground level = median ankle Z on
    confident contact frames (5th percentile when there are fewer than 3)."""
    if not heel_lift_m or heel_lift_m <= 0.0:
        return np.zeros_like(z), None
    m = prob >= on_thr
    g = float(np.median(z[m])) if m.sum() >= 3 else float(np.percentile(z, 5.0))
    return smootherstep((z - g - flat_tol) / float(heel_lift_m)), g


def pin_foot_contacts(root_xyz, ankle_l, ankle_r, contact_l, contact_r, on_thr=0.55, off_thr=0.40,
                      min_len=3, ramp=4, rest_ankle_z=REST_ANKLE_Z, smooth_sigma=2.0, heel_lift_m=0.04,
                      full_pin_prob=0.85):
    """Anti foot-sliding: pin stance feet to per-segment anchors and absorb the slide in a smooth
    root XY offset field.

    Inputs: root_xyz/ankle_l/ankle_r (N,3) world metres; contact_l/contact_r (N,) probabilities.
    Returns dict(root_xyz, ankle_l_target, ankle_r_target, contact_segments, offset_xy, stats).
      * ankle targets: exact anchor XY during stance (drift 0), smootherstep hand-over ramps of
        `ramp` frames into/out of swing, Z clamped >= rest_ankle_z (Z otherwise untouched).
      * root: XY + smooth offset (stance-weighted blend, contact weights ramped with smootherstep,
        non-contact gaps bridged by smootherstep blend of the two linear extrapolations => C1/C2,
        never snapping back), then gentle zero-phase Gaussian smoothing. Root Z untouched.
      * heel-off (V12.5): the full pin applies while the heel is down. Once the stance ankle rises
        (toe-roll before toe-off, weight hl = smootherstep((z - ground - 1 cm) / heel_lift_m)) the ankle XY
        target blends back to the mocap ankle (the ankle legitimately rolls forward/up about the planted
        toe), and heel-off frames neither bias the anchor nor drive the root correction. Pinning the
        ankle through heel-off would stretch the trailing leg at double support and force the hips down
        (the 'crouching walk'). heel_lift_m=0 restores the strict whole-segment pin.
      * pin strength follows contact confidence: exact pin once p >= full_pin_prob, smootherstep blend
        toward the mocap ankle for off_thr < p < full_pin_prob (landing / lift-off frames where GVHMR's
        velocity contact is already > on_thr while the foot is still settling) -- otherwise the foot is
        snapped to its landing spot a few frames early and the leading leg is stretched.
        full_pin_prob <= on_thr restores the hard pin on every segment frame.
    """
    root = np.asarray(root_xyz, dtype=float)
    al = np.asarray(ankle_l, dtype=float)
    ar = np.asarray(ankle_r, dtype=float)
    cl = np.asarray(contact_l, dtype=float).reshape(-1)
    cr = np.asarray(contact_r, dtype=float).reshape(-1)
    n = root.shape[0]
    for nm, a in (("root_xyz", root), ("ankle_l", al), ("ankle_r", ar)):
        if a.shape != (n, 3):
            raise ValueError(f"pin_foot_contacts: {nm} must be ({n},3), got {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"pin_foot_contacts: {nm} contains NaN/inf -- gap fill first")
    for nm, c in (("contact_l", cl), ("contact_r", cr)):
        if c.shape != (n,) or not np.isfinite(c).all():
            raise ValueError(f"pin_foot_contacts: {nm} must be finite ({n},)")
    if not (0.0 <= off_thr < on_thr <= 1.0):
        raise ValueError("pin_foot_contacts: need 0 <= off_thr < on_thr <= 1")

    ankles = {"L": al, "R": ar}
    probs = {"L": cl, "R": cr}
    segs = {s: _contact_segments(probs[s], on_thr, off_thr, min_len) for s in ("L", "R")}
    hl = {}
    ground_z = {}
    pinw = {}
    for s in ("L", "R"):
        hl[s], ground_z[s] = _heel_lift_weight(ankles[s][:, 2], probs[s], on_thr, heel_lift_m)
        if full_pin_prob > on_thr:
            cw = smootherstep((probs[s] - off_thr) / max(1e-6, float(full_pin_prob) - off_thr))
        else:
            cw = np.ones(n)
        pinw[s] = (1.0 - hl[s]) * cw  # 1 = exact pin (heel down, confident contact)

    d_off = {s: np.zeros((n, 2)) for s in ("L", "R")}
    w_off = {s: np.zeros(n) for s in ("L", "R")}
    anchors = {s: [] for s in ("L", "R")}
    drift_before = 0.0
    all_heel_off_segments = 0
    for s in ("L", "R"):
        xy = ankles[s][:, :2]
        for (a, b) in segs[s]:
            idx = np.arange(a, b + 1)
            w = np.clip(probs[s][idx], 1e-3, 1.0)
            flat = pinw[s][idx]
            wa = w * flat
            if float(wa.sum()) < 1e-3 * idx.size:  # tip-toe / running stance: no heel-down frame at all
                all_heel_off_segments += 1
                wa = w
            anc = (wa[:, None] * xy[idx]).sum(0) / wa.sum()
            anchors[s].append(anc)
            flat_idx = idx[flat > 0.5]
            if flat_idx.size:
                drift_before = max(drift_before, _extent_xy(xy[flat_idx]))
            d_off[s][idx] = anc[None, :] - xy[idx]
            if ramp > 0:
                edge = np.minimum(idx - a + 1, b - idx + 1).astype(float)
                rw = smootherstep(edge / float(ramp))
            else:
                rw = np.ones(idx.size)
            w_off[s][idx] = w * rw * np.maximum(flat, 1e-3)

    wsum = w_off["L"] + w_off["R"]
    known = wsum > 0.0
    off = np.zeros((n, 2))
    off[known] = (w_off["L"][known, None] * d_off["L"][known]
                  + w_off["R"][known, None] * d_off["R"][known]) / wsum[known, None]

    gaps_filled = 0
    if known.any():
        kidx = np.flatnonzero(known)
        for (g0, g1) in _runs(~known):
            gaps_filled += 1
            L = g1 - g0 + 1
            if g0 > 0 and g1 < n - 1:  # interior gap: smootherstep blend of two linear extrapolations
                pa, pb = g0 - 1, g1 + 1
                va = _end_slope(off, [i for i in range(max(0, pa - 3), pa + 1) if known[i]][-4:])
                vb = _end_slope(off, [i for i in range(pb, min(n, pb + 4)) if known[i]][:4])
                T = float(pb - pa)
                for f in range(g0, g1 + 1):
                    t = (f - pa) / T
                    sa = off[pa] + va * (f - pa)
                    sb = off[pb] + vb * (f - pb)
                    S = float(smootherstep(t))
                    off[f] = (1.0 - S) * sa + S * sb
            else:  # leading / trailing: damped constant-velocity extrapolation, then hold
                tau = max(1.0, 2.0 * ramp)
                if g0 == 0:
                    pb = g1 + 1
                    vb = _end_slope(off, [i for i in range(pb, min(n, pb + 4)) if known[i]][:4])
                    for f in range(g0, g1 + 1):
                        k = pb - f
                        off[f] = off[pb] - vb * tau * (1.0 - math.exp(-k / tau))
                else:
                    pa = g0 - 1
                    va = _end_slope(off, [i for i in range(max(0, pa - 3), pa + 1) if known[i]][-4:])
                    for f in range(g0, g1 + 1):
                        k = f - pa
                        off[f] = off[pa] + va * tau * (1.0 - math.exp(-k / tau))
        _ = kidx
    off_raw = off.copy()
    off = _gauss_smooth(off, smooth_sigma)

    root_out = root.copy()
    root_out[:, :2] += off

    # Ankle targets: anchors during stance, smooth hand-over ramps during swing.
    targets = {}
    ik_corr = 0.0
    for s in ("L", "R"):
        free = ankles[s].copy()
        free[:, :2] += off
        tgt = free.copy()
        sg = segs[s]
        for k, (a, b) in enumerate(sg):
            pw = pinw[s][a:b + 1, None]
            tgt[a:b + 1, :2] = pw * anchors[s][k][None, :] + (1.0 - pw) * free[a:b + 1, :2]
            ik_corr = max(ik_corr, float(np.linalg.norm(free[a:b + 1, :2] - tgt[a:b + 1, :2], axis=1).max()))
        corr = np.zeros((n, 2))
        for k, (a, b) in enumerate(sg):
            # out of stance (after b)
            nxt = sg[k + 1][0] if k + 1 < len(sg) else n
            L = nxt - b - 1
            if L > 0:
                wp = float(min(ramp + 1, L + 1)) if nxt < n else float(ramp + 1)
                c0 = tgt[b, :2] - free[b, :2]
                for f in range(b + 1, min(nxt, b + 1 + int(wp))):
                    corr[f] += c0 * float(smootherstep(1.0 - (f - b) / wp))
            # into stance (before a)
            prv = sg[k - 1][1] if k > 0 else -1
            L = a - prv - 1
            if L > 0:
                wp = float(min(ramp + 1, L + 1)) if prv >= 0 else float(ramp + 1)
                c1 = tgt[a, :2] - free[a, :2]
                for f in range(max(prv + 1, a - int(wp) + 1), a):
                    corr[f] += c1 * float(smootherstep(1.0 - (a - f) / wp))
        stance = np.zeros(n, dtype=bool)
        for (a, b) in sg:
            stance[a:b + 1] = True
        tgt[~stance, :2] = free[~stance, :2] + corr[~stance]
        tgt[:, 2] = np.maximum(tgt[:, 2], float(rest_ankle_z))
        targets[s] = tgt

    drift_after = 0.0
    heel_off_frames = 0
    for s in ("L", "R"):
        for (a, b) in segs[s]:
            fl = np.arange(a, b + 1)[pinw[s][a:b + 1] >= 1.0 - 1e-9]  # exact-pin frames (heel down, confident)
            heel_off_frames += int((b - a + 1) - fl.size)
            if fl.size:
                drift_after = max(drift_after, _extent_xy(targets[s][fl, :2]))

    d_root_in = np.diff(root[:, :2], axis=0)
    d_root_out = np.diff(root_out[:, :2], axis=0)
    stats = {
        "n_frames": int(n),
        "segments_L": len(segs["L"]),
        "segments_R": len(segs["R"]),
        "stance_drift_before_mm": round(drift_before * 1000.0, 3),
        "stance_drift_after_mm": round(drift_after * 1000.0, 3),
        "ik_correction_max_mm": round(ik_corr * 1000.0, 3),
        "root_offset_max_m": round(float(np.linalg.norm(off, axis=1).max()) if n else 0.0, 5),
        "root_max_step_in_m": round(float(np.linalg.norm(d_root_in, axis=1).max()) if n > 1 else 0.0, 5),
        "root_max_step_out_m": round(float(np.linalg.norm(d_root_out, axis=1).max()) if n > 1 else 0.0, 5),
        "root_max_excess_step_m": round(float(np.linalg.norm(d_root_out - d_root_in, axis=1).max()) if n > 1 else 0.0, 5),
        "root_max_acc_in_m": round(second_diff_max(root[:, :2]), 6),
        "root_max_acc_out_m": round(second_diff_max(root_out[:, :2]), 6),
        "offset_max_acc_m": round(second_diff_max(off), 6),
        "target_max_acc_L_m": round(second_diff_max(targets["L"]), 6),
        "target_max_acc_R_m": round(second_diff_max(targets["R"]), 6),
        "non_contact_gaps_bridged": int(gaps_filled),
        "no_contact_detected": bool(not known.any()),
        "heel_off_rolling_frames": int(heel_off_frames),
        "all_heel_off_segments": int(all_heel_off_segments),
        "stance_ground_ankle_z": {s: (None if ground_z[s] is None else round(ground_z[s], 4)) for s in ("L", "R")},
    }
    return {
        "root_xyz": root_out,
        "ankle_l_target": targets["L"],
        "ankle_r_target": targets["R"],
        "contact_segments": {"L": segs["L"], "R": segs["R"]},
        "anchors": {s: [a.tolist() for a in anchors[s]] for s in ("L", "R")},
        "offset_xy": off,
        "offset_xy_raw": off_raw,
        "stats": stats,
    }


def estimate_foot_contact_velocity(ankle_xyz, fps, speed_on=0.20, speed_off=0.60, height_on=0.035,
                                   height_off=0.090, ground_ankle_z="auto", smooth_sigma=1.0):
    """Velocity/height-based contact probability (fallback when GVHMR contact is absent).
    p = (1 - smoothstep(speed_on..speed_off, speed m/s)) * (1 - smoothstep(height_on..height_off, h)),
    with h = ankle z above the ground ankle level (5th percentile of ankle z when 'auto')."""
    a = np.asarray(ankle_xyz, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("estimate_foot_contact_velocity: ankle_xyz must be finite (N,3)")
    if a.shape[0] < 3:
        raise ValueError("estimate_foot_contact_velocity: need >= 3 frames")
    a_s = _gauss_smooth(a, smooth_sigma)
    vel = np.gradient(a_s, axis=0) * float(fps)
    speed = np.linalg.norm(vel, axis=1)
    gz = float(np.percentile(a_s[:, 2], 5.0)) if ground_ankle_z == "auto" else float(ground_ankle_z)
    h = a_s[:, 2] - gz

    def _sstep(lo, hi, x):
        t = np.clip((x - lo) / max(1e-9, hi - lo), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    return (1.0 - _sstep(speed_on, speed_off, speed)) * (1.0 - _sstep(height_on, height_off, h))


def foot_contact_from_mocap_track(track_doc, f_lo, f_hi, fps=30.0):
    """Extract (root, ankles, contact) arrays for frames f_lo..f_hi (inclusive) from a
    `wm_mocap_v12.0` track using the GVHMR fields, with linear gap fill (edge hold).

    * gvhmr_world_joints_24: SMPL 7=l_ankle, 8=r_ankle; gvhmr_root_world: root.
    * gvhmr_foot_contact [l_ankle, l_foot, r_ankle, r_foot] -> contact_l = max(l_ankle, l_foot) ...
    * Frames lacking contact probabilities are filled by `estimate_foot_contact_velocity`
      (reported in `contact_source` / `n_contact_velocity_filled`; never silent).
    Raises ValueError when no frame in range carries GVHMR world joints (world ankles unknown:
    lift ankles yourself and call estimate_foot_contact_velocity + pin_foot_contacts directly).
    """
    frames = track_doc.get("frames", {})
    fr_ids = list(range(int(f_lo), int(f_hi) + 1))
    n = len(fr_ids)
    if n < 3:
        raise ValueError("foot_contact_from_mocap_track: need >= 3 frames")
    root = np.full((n, 3), np.nan)
    al = np.full((n, 3), np.nan)
    ar = np.full((n, 3), np.nan)
    cl = np.full(n, np.nan)
    cr = np.full(n, np.nan)
    J = np.full((n, 24, 3), np.nan)
    for i, f in enumerate(fr_ids):
        fd = frames.get(str(f))
        if not fd:
            continue
        j24 = fd.get("gvhmr_world_joints_24")
        if j24 is not None and len(j24) >= 12:
            jj = np.asarray(j24, dtype=float)[:24]
            J[i, :jj.shape[0]] = jj
            al[i] = j24[7]
            ar[i] = j24[8]
            if fd.get("gvhmr_root_world") is None:
                root[i] = j24[0]
        rw = fd.get("gvhmr_root_world")
        if rw is not None:
            root[i] = rw
        fc = fd.get("gvhmr_foot_contact")
        if fc is not None and len(fc) >= 4:
            cl[i] = max(float(fc[0]), float(fc[1]))
            cr[i] = max(float(fc[2]), float(fc[3]))
    if not np.isfinite(al).any() or not np.isfinite(ar).any():
        raise ValueError(
            f"foot_contact_from_mocap_track: no gvhmr_world_joints_24 in frames {f_lo}..{f_hi}; "
            "world ankles unavailable -> lift ankles to world and use estimate_foot_contact_velocity()")
    if not np.isfinite(root).any():
        raise ValueError("foot_contact_from_mocap_track: no gvhmr_root_world / pelvis joint in range")
    n_missing_joints = int((~np.isfinite(al[:, 0])).sum())
    root, _ = _interp_nans(root)
    al, _ = _interp_nans(al)
    ar, _ = _interp_nans(ar)
    # full joint set (gap filled per joint that has any data; joints never seen stay NaN)
    Jf = J.reshape(n, 72)
    for c in range(72):
        if np.isfinite(Jf[:, c]).any():
            Jf[:, c], _ = _interp_nans(Jf[:, c])
    J = Jf.reshape(n, 24, 3)
    vel_l = estimate_foot_contact_velocity(al, fps)
    vel_r = estimate_foot_contact_velocity(ar, fps)
    miss_l = ~np.isfinite(cl)
    miss_r = ~np.isfinite(cr)
    if miss_l.all() and miss_r.all():
        source = "velocity_fallback"
    elif miss_l.any() or miss_r.any():
        source = "gvhmr+velocity_fill"
    else:
        source = "gvhmr"
    cl = np.where(miss_l, vel_l, cl)
    cr = np.where(miss_r, vel_r, cr)
    if source != "gvhmr":
        print(f"[path_solver_v12] foot contact source={source}: velocity estimator filled "
              f"L={int(miss_l.sum())} R={int(miss_r.sum())} of {n} frames")
    return {
        "frames": fr_ids,
        "root_xyz": root,
        "ankle_l": al,
        "ankle_r": ar,
        "joints24": J,
        "contact_l": np.clip(cl, 0.0, 1.0),
        "contact_r": np.clip(cr, 0.0, 1.0),
        "contact_source": source,
        "n_contact_velocity_filled": int(miss_l.sum() + miss_r.sum()),
        "n_missing_joint_frames": n_missing_joints,
    }


def gvhmr_to_shot_world(camera_world_track, shot_f0, n_avg=5):
    """Rigid transform from the grounded GVHMR world (mocap_raw `gvhmr_*` fields, Blender Z-up, ground Z~0)
    to the SHOT world used by camera_solver_v12 / scene_extract_v12 / previs_autoset: the shot's first-frame
    camera sits at (0, 0, h) looking along +Y, ground Z = 0.
    Uses `camera_world_track` written by mocap_v12_backends (cam_pos_grounded_bl / cam_fwd_bl, 1-based frames,
    averaged over `n_avg` frames from shot_f0). Rotation is about Z only (both worlds are gravity aligned).
    Returns dict(R (3,3), t (3,), yaw_offset_rad, cam_height_gvhmr_m, cam_pos_gvhmr, frames_used).
    Raises ValueError when the track has no camera poses (old mocap -> re-run mocap_extract V12.5)."""
    cwt = camera_world_track or {}
    pos = cwt.get("cam_pos_grounded_bl")
    fwd = cwt.get("cam_fwd_bl")
    if not pos or not fwd:
        raise ValueError("gvhmr_to_shot_world: camera_world_track lacks cam_pos_grounded_bl/cam_fwd_bl "
                         "(mocap_raw.json predates V12.5 -> re-run mocap_extract.py)")
    P = np.asarray(pos, dtype=float)
    Fw = np.asarray(fwd, dtype=float)
    i0 = int(shot_f0) - 1
    if not (0 <= i0 < P.shape[0]):
        raise ValueError(f"gvhmr_to_shot_world: shot_f0={shot_f0} outside camera track (1..{P.shape[0]})")
    idx = np.arange(i0, min(P.shape[0], i0 + max(1, int(n_avg))))
    C = P[idx].mean(axis=0)
    f = Fw[idx, :2].mean(axis=0)
    if float(np.linalg.norm(f)) < 1e-3:
        raise ValueError("gvhmr_to_shot_world: camera looks straight up/down at shot start -- yaw undefined")
    a = math.atan2(f[0], f[1])  # rotate by +a about Z maps the camera heading onto +Y
    ca, sa = math.cos(a), math.sin(a)
    R = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    t = -R @ np.array([C[0], C[1], 0.0])
    return {"R": R, "t": t, "yaw_offset_rad": a, "cam_height_gvhmr_m": float(C[2]),
            "cam_pos_gvhmr": C.tolist(), "frames_used": [int(idx[0]) + 1, int(idx[-1]) + 1]}


def transform_gvhmr_track(track_doc, xform):
    """Copy of a wm_mocap_v12.0 track with every gvhmr_* world field mapped by gvhmr_to_shot_world():
    root / 24 joints rotated+translated, torso yaw += yaw_offset. Other fields are shared (not copied)."""
    R = np.asarray(xform["R"], dtype=float)
    t = np.asarray(xform["t"], dtype=float)
    da = float(xform["yaw_offset_rad"])
    out = dict(track_doc)
    frames = {}
    for fk, fd in (track_doc.get("frames") or {}).items():
        nd = dict(fd)
        if fd.get("gvhmr_root_world") is not None:
            nd["gvhmr_root_world"] = (R @ np.asarray(fd["gvhmr_root_world"], dtype=float) + t).tolist()
        if fd.get("gvhmr_world_joints_24") is not None:
            J = np.asarray(fd["gvhmr_world_joints_24"], dtype=float)
            nd["gvhmr_world_joints_24"] = (J @ R.T + t).tolist()
        if fd.get("gvhmr_torso_yaw_rad") is not None:
            nd["gvhmr_torso_yaw_rad"] = float(fd["gvhmr_torso_yaw_rad"]) + da
        frames[fk] = nd
    out["frames"] = frames
    out["world"] = "shot"
    return out


def subject_leg_length_from_joints24(joints24):
    """Robust subject leg length (hip -> knee -> ankle) from SMPL-24 world joints (N,24,3).
    Per side: median over finite frames of |hip-knee| + |knee-ankle| (SMPL 1/2 hips, 4/5 knees,
    7/8 ankles). Returns dict(leg_m, leg_l_m, leg_r_m, n_frames). Raises when no finite frame."""
    J = np.asarray(joints24, dtype=float)
    if J.ndim != 3 or J.shape[1] < 9 or J.shape[2] != 3:
        raise ValueError(f"subject_leg_length_from_joints24: need (N,24,3), got {J.shape}")
    out = {}
    for side, (h, k, a) in (("l", SMPL_LEG_L), ("r", SMPL_LEG_R)):
        seg = np.linalg.norm(J[:, h] - J[:, k], axis=1) + np.linalg.norm(J[:, k] - J[:, a], axis=1)
        seg = seg[np.isfinite(seg)]
        if seg.size == 0:
            raise ValueError(f"subject_leg_length_from_joints24: no finite {side} leg joints")
        out[side] = (float(np.median(seg)), int(seg.size))
    leg = 0.5 * (out["l"][0] + out["r"][0])
    if not (0.45 <= leg <= 1.25):
        raise ValueError(f"subject_leg_length_from_joints24: implausible leg length {leg:.3f} m "
                         "(expected 0.45..1.25 m) -- check GVHMR joints / units")
    return {"leg_m": leg, "leg_l_m": out["l"][0], "leg_r_m": out["r"][0],
            "n_frames": min(out["l"][1], out["r"][1])}


def retarget_leg_proportions(root_xyz, ankle_l, ankle_r, joints24=None, subject_leg_m=None,
                             rig_leg_m=RIG_LEG_LEN, rig_hip_z=RIG_HIP_Z, rest_ankle_z=REST_ANKLE_Z,
                             contact_l=None, contact_r=None, ground_ankle_z="auto"):
    """V12.5 root-cause fix for the 'crouching walk': retarget the subject's leg proportions onto
    the rig BEFORE foot pinning, so a normal human stride needs ~0 hip lowering on the rig.

    k = rig_leg_m / subject_leg_m (subject leg from GVHMR joints via subject_leg_length_from_joints24,
    or `subject_leg_m` explicitly). Everything is measured relative to the subject's stance-ankle
    ground level g (median ankle Z on contact frames, else 5th percentile) and re-based on the rig:
      ankle_rig.xy = pelvis.xy + k * (ankle.xy - pelvis.xy)       (world travel path unchanged)
      ankle_rig.z  = rest_ankle_z + k * (ankle.z - g)
      hip_rig.z    = rest_ankle_z + k * (hip.z - g)               (hip = mid SMPL hips 1/2)
      origin.z     = hip_rig.z - rig_hip_z                        (armature origin, ~0 when standing)
    The natural pelvis bob of the capture (lowest at double support) is therefore kept, scaled.
    Without joints24 the SMPL pelvis joint is used with the template hip offset (0.1176 * leg below
    the pelvis) -- printed loudly, never silent.
    Returns dict(root_xyz (N,3) armature origin, ankle_l, ankle_r, stats)."""
    root = np.asarray(root_xyz, dtype=float)
    al = np.asarray(ankle_l, dtype=float)
    ar = np.asarray(ankle_r, dtype=float)
    n = root.shape[0]
    for nm, a in (("root_xyz", root), ("ankle_l", al), ("ankle_r", ar)):
        if a.shape != (n, 3) or not np.isfinite(a).all():
            raise ValueError(f"retarget_leg_proportions: {nm} must be finite ({n},3), got {a.shape}")
    J = None
    if joints24 is not None:
        J = np.asarray(joints24, dtype=float)
        if J.shape[0] != n:
            raise ValueError(f"retarget_leg_proportions: joints24 has {J.shape[0]} frames, expected {n}")
    if subject_leg_m is None:
        if J is None:
            raise ValueError("retarget_leg_proportions: give joints24 (GVHMR) or subject_leg_m")
        leg_info = subject_leg_length_from_joints24(J)
        subject_leg_m = leg_info["leg_m"]
        leg_source = "gvhmr_joints24"
    else:
        subject_leg_m = float(subject_leg_m)
        leg_source = "explicit"
        if not (0.30 <= subject_leg_m <= 1.30):
            raise ValueError(f"retarget_leg_proportions: implausible subject_leg_m={subject_leg_m}")
    k = float(rig_leg_m) / float(subject_leg_m)

    if J is not None and np.isfinite(J[:, [1, 2], 2]).all():
        hip_z = 0.5 * (J[:, 1, 2] + J[:, 2, 2])
        hip_source = "smpl_hips_1_2"
    else:
        hip_z = root[:, 2] - SMPL_PELVIS_ABOVE_HIP_PER_LEG * subject_leg_m
        hip_source = "pelvis_minus_template_offset"
        print(f"[path_solver_v12] retarget: hip height from pelvis joint - "
              f"{SMPL_PELVIS_ABOVE_HIP_PER_LEG * subject_leg_m:.3f} m (no finite SMPL hip joints)")

    if ground_ankle_z == "auto":
        zs = []
        for a, c in ((al, contact_l), (ar, contact_r)):
            if c is not None:
                cc = np.asarray(c, dtype=float).reshape(n)
                m = cc >= 0.55
                if m.sum() >= 3:
                    zs.append(a[m, 2])
        if zs:
            g = float(np.median(np.concatenate(zs)))
            g_source = "contact_median"
        else:
            g = float(np.percentile(np.minimum(al[:, 2], ar[:, 2]), 5.0))
            g_source = "p5_min_ankle"
    else:
        g = float(ground_ankle_z)
        g_source = "explicit"

    out_root = root.copy()
    out_l = al.copy()
    out_r = ar.copy()
    for src, dst in ((al, out_l), (ar, out_r)):
        dst[:, :2] = root[:, :2] + k * (src[:, :2] - root[:, :2])
        dst[:, 2] = float(rest_ankle_z) + k * (src[:, 2] - g)
    hip_rig = float(rest_ankle_z) + k * (hip_z - g)
    out_root[:, 2] = hip_rig - float(rig_hip_z)

    def _reach_ratio(ank):
        return np.linalg.norm(np.stack([ank[:, 0] - out_root[:, 0], ank[:, 1] - out_root[:, 1],
                                        hip_rig - ank[:, 2]], axis=1), axis=1) / float(rig_leg_m)

    rr = np.maximum(_reach_ratio(out_l), _reach_ratio(out_r))
    stats = {
        "k_rig_over_subject": round(k, 4),
        "subject_leg_m": round(float(subject_leg_m), 4),
        "rig_leg_m": round(float(rig_leg_m), 4),
        "leg_source": leg_source,
        "hip_source": hip_source,
        "ground_ankle_z_subject": round(g, 4),
        "ground_source": g_source,
        "origin_z_min_m": round(float(out_root[:, 2].min()), 4),
        "origin_z_max_m": round(float(out_root[:, 2].max()), 4),
        "pelvis_bob_m": round(float(np.ptp(out_root[:, 2])), 4),
        "reach_ratio_p50": round(float(np.median(rr)), 4),
        "reach_ratio_max": round(float(rr.max()), 4),
    }
    return {"root_xyz": out_root, "ankle_l": out_l, "ankle_r": out_r, "k": k, "stats": stats}


def root_height_for_leg_reach(root_xyz, ankle_l, ankle_r, yaw_rad=None, scale=1.0, hip_z=RIG_HIP_Z,
                              hip_sx=RIG_HIP_SX, leg_len=RIG_LEG_LEN, knee_margin=0.002, max_drop=0.04,
                              smooth_iters=60, smooth_sigma=2.5, contact_l=None, contact_r=None,
                              swing_tolerance_m=0.015, contact_thr=0.40):
    """LAST-RESORT safety only (V12.5): after retarget_leg_proportions() a normal stride needs ~0
    lowering. Lowers the armature root Z just enough that both pinned ankle targets are reachable
    by the 2-bone leg (length `leg_len - knee_margin`, scaled), using a smooth lower envelope
    (z = min(z_req, gauss(z)) iterated) so the bob is C1-smooth and never above the requirement.
    Defaults: knee_margin 2 mm (stance legs may be as straight as the capture; near a straight leg every
    1 cm of extra hip drop costs ~10 deg of knee bend), max_drop 4 cm (anything more
    means the input proportions are wrong -> reported in `max_drop_capped_frames`, never silent).
    `engaged_frames` reports how often it lowered the root by > 1 mm.
    contact_l/contact_r (optional (N,) probabilities): when given, the exact reach is enforced only on
    stance frames (p >= contact_thr, where the pinned foot must land exactly); swing legs may fall short
    of their target by up to `swing_tolerance_m` (the IK leg simply straightens -- the swing foot ends a few
    mm higher/closer, never lower), so a swing leg never drags the whole body down.
    yaw convention: rig faces -Y at yaw 0, R_z(yaw); side L = +X local. Returns (N,3) and stats."""
    root = np.asarray(root_xyz, dtype=float).copy()
    n = root.shape[0]
    yaw = np.zeros(n) if yaw_rad is None else np.asarray(yaw_rad, dtype=float).reshape(n)
    reach = (leg_len - knee_margin) * scale
    z_req = root[:, 2].copy()
    unreachable = 0
    swing_over = 0.0
    for side, ank, cp in (("L", np.asarray(ankle_l, float), contact_l), ("R", np.asarray(ankle_r, float), contact_r)):
        sx = (hip_sx if side == "L" else -hip_sx) * scale
        hip_xy = root[:, :2] + np.stack([np.cos(yaw) * sx, np.sin(yaw) * sx], axis=1)
        h = np.linalg.norm(hip_xy - ank[:, :2], axis=1)
        if cp is None:
            reach_f = np.full(n, reach)
        else:
            st = np.asarray(cp, dtype=float).reshape(n) >= float(contact_thr)
            reach_f = np.where(st, reach, reach + float(swing_tolerance_m) * scale)
            hip3 = np.concatenate([hip_xy, (root[:, 2] + hip_z * scale)[:, None]], axis=1)
            dist = np.linalg.norm(hip3 - ank, axis=1)
            if (~st).any():
                swing_over = max(swing_over, float(np.clip(dist[~st] - reach, 0.0, None).max()))
        bad = h >= reach_f
        unreachable += int(bad.sum())
        vert = np.sqrt(np.maximum(reach_f ** 2 - np.minimum(h, reach_f) ** 2, 0.0))
        z_side = ank[:, 2] + vert - hip_z * scale
        z_req = np.minimum(z_req, z_side)
    capped = z_req < root[:, 2] - max_drop - 1e-9
    z_req = np.maximum(z_req, root[:, 2] - max_drop)
    # V12.5: smooth only the EXTRA DROP (a smooth upper envelope of the required drop), never the
    # absolute height -- smoothing the absolute curve would flatten the capture's own pelvis bob
    # (sharp minima at double support) and lower the hips on almost every frame.
    d_req = np.maximum(root[:, 2] - z_req, 0.0)
    if float(d_req.max()) > 0.0:
        d = d_req.copy()
        ds = _gauss_smooth(d, smooth_sigma)
        for _ in range(int(smooth_iters)):
            under = d_req - ds
            if float(under.max()) <= 1e-5:
                break
            d = d + np.maximum(under, 0.0) * 1.5
            ds = _gauss_smooth(d, smooth_sigma)
        ds = np.maximum(np.maximum(ds, d_req), 0.0)  # exact guarantee
    else:
        ds = d_req
    zs = root[:, 2] - ds
    out = root.copy()
    out[:, 2] = zs
    drop = root[:, 2] - zs
    engaged = int((drop > 1e-3).sum())
    if capped.any():
        print(f"[path_solver_v12] WARNING root_height_for_leg_reach: {int(capped.sum())} frames need more than "
              f"max_drop={max_drop} m of hip lowering -- leg proportions not retargeted?")
    return out, {"max_drop_m": round(float(drop.max()), 4),
                 "mean_drop_m": round(float(drop.mean()), 4),
                 "engaged_frames": engaged, "engaged_pct": round(100.0 * engaged / max(1, n), 1),
                 "stance_only": bool(contact_l is not None or contact_r is not None),
                 "swing_short_by_max_m": round(swing_over, 4),
                 "unreachable_frames": unreachable, "max_drop_capped_frames": int(capped.sum()),
                 "z_max_acc_m": round(second_diff_max(zs), 6)}


def toe_roll_pitch(ankle_target, contact_segments, rest_ankle_z=REST_ANKLE_Z, toe_lever=0.20,
                   max_pitch=0.70, ramp=4):
    """Per-frame foot pitch (rad, + = toes down) that keeps the toes on the ground when a pinned
    stance ankle rises above its rest height (heel-off / toe-off): pitch = asin((z - rest)/toe_lever)
    inside contact segments, faded to 0 over `ramp` swing frames with smootherstep (no pops).
    contact_segments: list of (start, end) inclusive (pin_foot_contacts()['contact_segments'][side])."""
    a = np.asarray(ankle_target, dtype=float)
    n = a.shape[0]
    pitch = np.zeros(n)
    for (s, e) in contact_segments:
        h = np.clip((a[s:e + 1, 2] - float(rest_ankle_z)) / float(toe_lever), 0.0, math.sin(max_pitch))
        pitch[s:e + 1] = np.arcsin(h)
    if ramp > 0:
        for (s, e) in contact_segments:
            for k in range(1, int(ramp) + 1):
                w_ = float(smootherstep(1.0 - k / (ramp + 1.0)))
                if e + k < n:
                    pitch[e + k] = max(pitch[e + k], pitch[e] * w_)
                if s - k >= 0:
                    pitch[s - k] = max(pitch[s - k], pitch[s] * w_)
    return pitch


# ----------------------------------------------------------------------------------------------
# 2. Banded SPD solver (LAPACK lower-band layout: ab[i - j, j] = A[i, j], 0 <= i - j <= kd)
# ----------------------------------------------------------------------------------------------
def _band_to_blocks(ab, B):
    kd = ab.shape[0] - 1
    n = ab.shape[1]
    if B < kd:
        raise ValueError("block size must be >= kd")
    nb = (n + B - 1) // B
    npad = nb * B
    abp = np.zeros((kd + 1, npad))
    abp[:, :n] = ab
    D = np.zeros((nb, B, B))
    p, q = np.tril_indices(B)
    keep = (p - q) <= kd
    p, q = p[keep], q[keep]
    blk = np.arange(nb)[:, None] * B
    rows = blk + p[None, :]
    cols = blk + q[None, :]
    vals = abp[(p - q)[None, :], cols] * (rows < n)
    D[:, p, q] = vals
    D[:, q, p] = vals
    for r in range(n, npad):  # identity padding
        D[-1, r - (nb - 1) * B, r - (nb - 1) * B] = 1.0
    S = np.zeros((max(nb - 1, 0), B, B))
    if nb > 1:
        P, Q = np.meshgrid(np.arange(B), np.arange(B), indexing="ij")
        dd = B + P - Q
        k2 = dd <= kd
        Pk, Qk, dk = P[k2], Q[k2], dd[k2]
        blk2 = np.arange(nb - 1)[:, None] * B
        rows2 = blk2 + B + Pk[None, :]
        cols2 = blk2 + Qk[None, :]
        S[:, Pk, Qk] = abp[dk[None, :], cols2] * (rows2 < n)
    return D, S, n, npad


def banded_cholesky_solve(ab_lower, b, block=None):
    """Own numpy banded SPD solver. ab_lower: LAPACK lower-band layout (kd+1, n). b: (n,) or (n,k).
    Implementation: block-tridiagonal Cholesky with block size B >= kd (B x B dense blocks), i.e.
    A = L L^T with L_ii = chol(D_i - L_{i,i-1} L_{i,i-1}^T), L_{i+1,i} = S_i L_ii^{-T}; forward /
    backward block substitution. O(n kd^2) flops, n/B python iterations."""
    ab = np.asarray(ab_lower, dtype=float)
    kd = ab.shape[0] - 1
    B = int(block) if block else max(16, kd)
    D, S, n, npad = _band_to_blocks(ab, B)
    nb = D.shape[0]
    bb = np.asarray(b, dtype=float)
    one_d = bb.ndim == 1
    rhs = np.zeros((npad, 1 if one_d else bb.shape[1]))
    rhs[:n] = bb[:, None] if one_d else bb
    Linv = np.empty((nb, B, B))
    Ls = np.empty((max(nb - 1, 0), B, B))
    cur = D[0]
    eye = np.eye(B)
    for i in range(nb):
        try:
            Lii = np.linalg.cholesky(cur)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(f"banded_cholesky_solve: matrix not SPD at block {i}") from exc
        Li = np.linalg.solve(Lii, eye)  # lower-triangular inverse
        Linv[i] = Li
        if i + 1 < nb:
            Lsub = S[i] @ Li.T
            Ls[i] = Lsub
            cur = D[i + 1] - Lsub @ Lsub.T
    y = rhs.reshape(nb, B, -1).copy()
    y[0] = Linv[0] @ y[0]
    for i in range(1, nb):
        y[i] = Linv[i] @ (y[i] - Ls[i - 1] @ y[i - 1])
    x = y
    x[-1] = Linv[-1].T @ x[-1]
    for i in range(nb - 2, -1, -1):
        x[i] = Linv[i].T @ (x[i] - Ls[i].T @ x[i + 1])
    out = x.reshape(npad, -1)[:n]
    return out[:, 0] if one_d else out


def solve_banded_spd(ab_lower, b, backend="auto"):
    """backend: 'auto' (scipy.linalg.solveh_banded if importable, else own numpy), 'scipy', 'numpy'."""
    if backend == "scipy" and not HAVE_SCIPY:
        raise RuntimeError("solve_banded_spd: backend='scipy' requested but scipy is not importable")
    if backend in ("auto", "scipy") and HAVE_SCIPY:
        return _scipy_solveh_banded(ab_lower, b, lower=True, check_finite=False), "scipy"
    if backend not in ("auto", "numpy", "scipy"):
        raise ValueError(f"solve_banded_spd: unknown backend {backend!r}")
    return banded_cholesky_solve(ab_lower, b), "numpy"


# ----------------------------------------------------------------------------------------------
# 2b. Global multi-actor trajectory QP (sequential convex approximation + active set)
# ----------------------------------------------------------------------------------------------
_DEFAULT_QP_WEIGHTS = {"lat": 1.0, "along": 0.08, "depth": 0.30, "vel": 0.5, "acc": 200.0, "jerk": 600.0,
                       "ridge": 1e-6}


def _diff_band(n, order):
    """Band (lower, (order+1, n)) of D^T D for the forward difference operator of given order."""
    c = np.array([math.comb(order, k) * (-1) ** (order - k) for k in range(order + 1)], dtype=float)
    qb = np.zeros((order + 1, n))
    rows = n - order
    if rows <= 0:
        return qb
    r = np.arange(rows)
    for p in range(order + 1):
        for q in range(p + 1):  # entry (r+p, r+q), p >= q -> band k = p - q at column r+q
            np.add.at(qb[p - q], r + q, c[p] * c[q])
    return qb


def drape_paths_on_ground(paths_xy, height_fn=None):
    """Z for each path sample: height_fn(x, y) (vectorised) or 0.0 (flat ground at Z=0)."""
    p = np.asarray(paths_xy, dtype=float)
    if height_fn is None:
        return np.zeros(p.shape[:-1])
    z = np.asarray(height_fn(p[..., 0], p[..., 1]), dtype=float)
    if z.shape != p.shape[:-1] or not np.isfinite(z).all():
        raise ValueError("drape_paths_on_ground: height_fn must return finite array of shape paths[...,0]")
    return z


def solve_multi_actor_paths_qp(actors, n_frames, obstacles=None, d_min=0.48, weights=None, max_iters=25,
                               r_actor=None, penalty=1e6, tol_m=1e-3, backend="auto", verbose=False):
    """Global multi-actor XY trajectory solve.

    actors: list of dicts, each (N = n_frames):
      obs_xy (N,2) observed ground XY (NaN = missing), obs_conf (N,) optional (default 1),
      cam_ray_xy (N,2) or (2,) unit horizontal camera->actor view direction, or None (isotropic),
      depth_xy (N,2) optional MoGe depth-prior position (only its along-ray component is used),
      depth_conf (N,) optional, vel_xy (N,2) optional GVHMR velocity in m/frame (x[f+1]-x[f]),
      radius optional (default r_actor or d_min/2).
    obstacles: list of dicts {center: (2,) or (N,2), radius: float, active: (N,) bool optional, name}.
    Objective: sum conf*(w_lat (n.e)^2 + w_along (r.e)^2) + w_depth conf_d (r.(x-depth))^2
               + w_vel |D1 x - v|^2 + w_acc |D2 x|^2 + w_jerk |D3 x|^2 (+ tiny ridge).
    Constraints: |x_a - x_b| >= d_min, |x_a - c_o| >= r_a + r_o (every frame), enforced by SCA:
      linearised half-spaces u^T(x_a - x_b) >= d (subset of the true feasible set) added as heavy
      quadratic penalties for the active set; constraints whose multiplier turns negative are released.
    Variable order frame-major (f, actor, xy) => banded SPD (kd = 8A-1), solved with
    scipy.linalg.solveh_banded (if importable) or the own numpy banded Cholesky.
    Returns dict(paths (A,N,2), iterations, max_violation_m, min_pair_dist_m, min_obstacle_clearance_m,
                 solve_ms (per pass mean), solve_ms_total, max_acc, backend, active_counts)."""
    A = len(actors)
    N = int(n_frames)
    if A < 1 or N < 4:
        raise ValueError("solve_multi_actor_paths_qp: need >= 1 actor and >= 4 frames")
    w = dict(_DEFAULT_QP_WEIGHTS)
    if weights:
        unknown = set(weights) - set(w)
        if unknown:
            raise ValueError(f"solve_multi_actor_paths_qp: unknown weight keys {sorted(unknown)}")
        w.update(weights)
    obstacles = list(obstacles or [])
    r_act_default = float(r_actor) if r_actor is not None else 0.5 * float(d_min)
    K = 2 * A                      # variables per frame
    n = K * N
    kd = 4 * K - 1                 # max index offset: 3 frames (jerk) + intra-frame coupling
    t_all = time.perf_counter()

    # ---------- base (constraint-free) system ----------
    ab0 = np.zeros((kd + 1, n))
    rhs0 = np.zeros(n)
    ab0_d = ab0[0].reshape(N, A, 2)
    ab0_1 = ab0[1].reshape(N, A, 2)    # (row x+1=y, col x) -> stored at [.., 0]
    rhs_v = rhs0.reshape(N, A, 2)
    smooth = np.zeros((4, N))
    smooth[:3] += w["acc"] * _diff_band(N, 2)
    smooth += w["jerk"] * _diff_band(N, 3)
    for k in range(4):
        ab0[k * K].reshape(N, K)[:, :] += smooth[k][:, None]

    radii = np.zeros(A)
    rays = np.zeros((A, N, 2))
    obs_all = np.zeros((A, N, 2))
    obs_ok = np.zeros((A, N), dtype=bool)
    for a, act in enumerate(actors):
        obs = np.asarray(act["obs_xy"], dtype=float).reshape(N, 2)
        ok = np.isfinite(obs).all(axis=1)
        if not ok.any():
            raise ValueError(f"solve_multi_actor_paths_qp: actor {a} has no observations")
        conf = np.asarray(act.get("obs_conf", np.ones(N)), dtype=float).reshape(N)
        conf = np.where(ok & np.isfinite(conf), np.clip(conf, 0.0, None), 0.0)
        ray = act.get("cam_ray_xy")
        if ray is None:
            Wxx = conf * w["lat"]
            Wyy = conf * w["lat"]
            Wxy = np.zeros(N)
            rays[a] = np.nan
        else:
            rr = np.asarray(ray, dtype=float)
            rr = np.broadcast_to(rr, (N, 2)).copy()
            nr = np.linalg.norm(rr, axis=1)
            if not (np.isfinite(nr).all() and (nr > 1e-9).all()):
                raise ValueError(f"solve_multi_actor_paths_qp: actor {a} cam_ray_xy has zero/NaN rows")
            rr /= nr[:, None]
            rays[a] = rr
            nx, ny = -rr[:, 1], rr[:, 0]
            Wxx = conf * (w["lat"] * nx * nx + w["along"] * rr[:, 0] ** 2)
            Wyy = conf * (w["lat"] * ny * ny + w["along"] * rr[:, 1] ** 2)
            Wxy = conf * (w["lat"] * nx * ny + w["along"] * rr[:, 0] * rr[:, 1])
        o = np.where(ok[:, None], obs, 0.0)
        ab0_d[:, a, 0] += Wxx
        ab0_d[:, a, 1] += Wyy
        ab0_1[:, a, 0] += Wxy
        rhs_v[:, a, 0] += Wxx * o[:, 0] + Wxy * o[:, 1]
        rhs_v[:, a, 1] += Wxy * o[:, 0] + Wyy * o[:, 1]
        # depth prior along the ray
        dxy = act.get("depth_xy")
        if dxy is not None:
            if ray is None:
                raise ValueError(f"solve_multi_actor_paths_qp: actor {a} depth_xy requires cam_ray_xy")
            dxy = np.asarray(dxy, dtype=float).reshape(N, 2)
            dok = np.isfinite(dxy).all(axis=1)
            dc = np.asarray(act.get("depth_conf", np.ones(N)), dtype=float).reshape(N)
            wd = np.where(dok, w["depth"] * np.clip(dc, 0.0, None), 0.0)
            rr = rays[a]
            dz = np.where(dok[:, None], dxy, 0.0)
            proj = (rr * dz).sum(1)
            ab0_d[:, a, 0] += wd * rr[:, 0] ** 2
            ab0_d[:, a, 1] += wd * rr[:, 1] ** 2
            ab0_1[:, a, 0] += wd * rr[:, 0] * rr[:, 1]
            rhs_v[:, a, 0] += wd * proj * rr[:, 0]
            rhs_v[:, a, 1] += wd * proj * rr[:, 1]
        # velocity term vs GVHMR velocity
        vel = act.get("vel_xy")
        if vel is not None and w["vel"] > 0.0:
            vel = np.asarray(vel, dtype=float).reshape(N, 2)
            vok = np.isfinite(vel).all(axis=1)[:-1]
            wv = np.where(vok, w["vel"], 0.0)            # row r couples frames r, r+1
            vz = np.where(vok[:, None], vel[:-1], 0.0)
            for c in range(2):
                ab0_d[:-1, a, c] += wv
                ab0_d[1:, a, c] += wv
                ab0[K].reshape(N, A, 2)[:-1, a, c] -= wv
                rhs_v[:-1, a, c] -= wv * vz[:, c]
                rhs_v[1:, a, c] += wv * vz[:, c]
        # tiny ridge toward nearest observation (keeps unobserved runs determinate)
        idx = np.arange(N)
        oi = np.flatnonzero(ok)
        near = oi[np.clip(np.searchsorted(oi, idx), 0, oi.size - 1)]
        near2 = oi[np.clip(np.searchsorted(oi, idx) - 1, 0, oi.size - 1)]
        near = np.where(np.abs(near2 - idx) < np.abs(near - idx), near2, near)
        ab0_d[:, a, :] += w["ridge"]
        rhs_v[:, a, :] += w["ridge"] * obs[near]
        radii[a] = float(act.get("radius", r_act_default))
        obs_all[a] = np.where(ok[:, None], obs, obs[near])
        obs_ok[a] = ok

    # ---------- obstacles ----------
    obs_c = []
    for oi_, ob in enumerate(obstacles):
        c = np.asarray(ob["center"], dtype=float)
        c = np.broadcast_to(c, (N, 2)).copy() if c.shape == (2,) else c.reshape(N, 2)
        act_m = np.asarray(ob.get("active", np.ones(N, dtype=bool)), dtype=bool).reshape(N)
        obs_c.append((c, float(ob["radius"]), act_m, ob.get("name", f"obstacle_{oi_}")))
    O = len(obs_c)

    pairs = [(a, b) for a in range(A) for b in range(a + 1, A)]
    P = len(pairs)
    pa_idx = np.array([p[0] for p in pairs], dtype=int)
    pb_idx = np.array([p[1] for p in pairs], dtype=int)
    act_pair = np.zeros((P, N), dtype=bool)
    nrm_pair = np.zeros((P, N, 2))
    act_obs = np.zeros((A, O, N), dtype=bool)
    nrm_obs = np.zeros((A, O, N, 2))
    d_target = float(d_min) + 1e-4
    rho = float(penalty)

    solve_times = []
    backend_used = None

    def _solve(ab, rhs):
        nonlocal backend_used
        t0 = time.perf_counter()
        x, backend_used = solve_banded_spd(ab, rhs, backend=backend)
        solve_times.append((time.perf_counter() - t0) * 1000.0)
        return x.reshape(N, A, 2)

    def _pair_normals(X, prev):
        D = X[:, pa_idx, :] - X[:, pb_idx, :]           # (N,P,2)
        D = np.transpose(D, (1, 0, 2))                   # (P,N,2)
        dist = np.linalg.norm(D, axis=2)
        U = D / np.maximum(dist, 1e-12)[..., None]
        bad = dist < 1e-4
        if bad.any():
            for p_, f_ in zip(*np.nonzero(bad)):
                if np.linalg.norm(prev[p_, f_]) > 0.5:
                    U[p_, f_] = prev[p_, f_]
                    continue
                good_f = np.flatnonzero(~bad[p_])
                if good_f.size:
                    U[p_, f_] = U[p_, good_f[np.argmin(np.abs(good_f - f_))]]
                elif np.isfinite(rays[pa_idx[p_], f_]).all():
                    U[p_, f_] = rays[pa_idx[p_], f_]
                else:
                    U[p_, f_] = (1.0, 0.0)
        return dist, U

    def _obs_normals(X, prev):
        dist = np.full((A, O, N), np.inf)
        U = np.zeros((A, O, N, 2))
        for o_, (c, r_o, am, _) in enumerate(obs_c):
            D = X - c[:, None, :]                        # (N,A,2)
            dd = np.linalg.norm(D, axis=2).T             # (A,N)
            uu = np.transpose(D / np.maximum(dd.T, 1e-12)[..., None], (1, 0, 2))
            bad = dd < 1e-4
            for a_, f_ in zip(*np.nonzero(bad)):
                uu[a_, f_] = prev[a_, o_, f_] if np.linalg.norm(prev[a_, o_, f_]) > 0.5 else (1.0, 0.0)
            dist[:, o_, :] = np.where(am[None, :], dd, np.inf)
            U[:, o_] = uu
        return dist, U

    def _assemble():
        ab = ab0.copy()
        rhs = rhs0.copy()
        if act_pair.any():
            p_, f_ = np.nonzero(act_pair)
            u = nrm_pair[p_, f_]
            ia = (f_ * A + pa_idx[p_]) * 2
            ib = (f_ * A + pb_idx[p_]) * 2
            uxx, uyy, uxy = rho * u[:, 0] ** 2, rho * u[:, 1] ** 2, rho * u[:, 0] * u[:, 1]
            for base in (ia, ib):
                np.add.at(ab[0], base, uxx)
                np.add.at(ab[0], base + 1, uyy)
                np.add.at(ab[1], base, uxy)
            # cross block (rows ib+c, cols ia+d): -rho u_c u_d
            for c_ in range(2):
                for d_ in range(2):
                    np.add.at(ab, ((ib + c_) - (ia + d_), ia + d_), -rho * u[:, c_] * u[:, d_])
            g = rho * d_target
            np.add.at(rhs, ia, g * u[:, 0])
            np.add.at(rhs, ia + 1, g * u[:, 1])
            np.add.at(rhs, ib, -g * u[:, 0])
            np.add.at(rhs, ib + 1, -g * u[:, 1])
        if O and act_obs.any():
            a_, o_, f_ = np.nonzero(act_obs)
            u = nrm_obs[a_, o_, f_]
            ia = (f_ * A + a_) * 2
            np.add.at(ab[0], ia, rho * u[:, 0] ** 2)
            np.add.at(ab[0], ia + 1, rho * u[:, 1] ** 2)
            np.add.at(ab[1], ia, rho * u[:, 0] * u[:, 1])
            cvec = np.stack([obs_c[o][0][f] for o, f in zip(o_, f_)]) if o_.size else np.zeros((0, 2))
            rsum = np.array([radii[a] + obs_c[o][1] for a, o in zip(a_, o_)]) + 1e-4
            tgt = (u * cvec).sum(1) + rsum
            np.add.at(rhs, ia, rho * tgt * u[:, 0])
            np.add.at(rhs, ia + 1, rho * tgt * u[:, 1])
        return ab, rhs

    X = _solve(ab0, rhs0)
    X_free = X.copy()
    iters = 0
    max_viol = 0.0
    hist = []
    for it in range(int(max_iters)):
        iters = it + 1
        dist_p, U_p = _pair_normals(X, nrm_pair)
        changed = 0
        if P:
            # release: multiplier estimate -rho*(u_old^T D - d_t) < 0  <=> residual > 0
            D = np.transpose(X[:, pa_idx, :] - X[:, pb_idx, :], (1, 0, 2))
            resid = (nrm_pair * D).sum(-1) - d_target
            rel = act_pair & (resid > 1e-6)
            add = (~act_pair) & (dist_p < d_target - 1e-9)
            changed += int(rel.sum() + add.sum())
            act_pair[rel] = False
            act_pair[add] = True
        if O:
            dist_o, U_o = _obs_normals(X, nrm_obs)
            rsum_ao = radii[:, None, None] + np.array([c[1] for c in obs_c])[None, :, None]
            if act_obs.any():
                cen = np.stack([c[0] for c in obs_c])        # (O,N,2)
                Dv = X.transpose(1, 0, 2)[:, None, :, :] - cen[None, :, :, :]
                resid_o = (nrm_obs * Dv).sum(-1) - (rsum_ao + 1e-4)
            else:
                resid_o = np.zeros((A, O, N))
            rel_o = act_obs & (resid_o > 1e-6)
            add_o = (~act_obs) & (dist_o < rsum_ao + 1e-4 - 1e-9)
            changed += int(rel_o.sum() + add_o.sum())
            act_obs[rel_o] = False
            act_obs[add_o] = True
        # violation of the true (non-linear) constraints at current X
        v_pair = float(np.max(d_min - dist_p)) if P else -np.inf
        v_obs = float(np.max(rsum_ao - dist_o)) if O else -np.inf
        max_viol = max(v_pair, v_obs, 0.0)
        # normal drift of active constraints. Only TIGHT ones (true distance within 5 mm of the
        # bound) matter for optimality; slack-but-active ones (misaligned half-space, true distance
        # already larger) are feasible/conservative and are re-linearised with damping (normal
        # averaging) to stop tangential orbiting in weakly observed stretches.
        ndrift = 0.0
        worst = None
        if act_pair.any():
            dr = np.where(act_pair & (dist_p < d_target + 0.005), np.linalg.norm(U_p - nrm_pair, axis=2), 0.0)
            pi_, fi_ = np.unravel_index(int(np.argmax(dr)), dr.shape)
            ndrift = float(dr[pi_, fi_])
            worst = ("pair", int(pa_idx[pi_]), int(pb_idx[pi_]), int(fi_), round(float(dist_p[pi_, fi_]), 4))
            slack = act_pair & (dist_p >= d_target + 0.005) & (np.linalg.norm(nrm_pair, axis=2) > 0.5)
            if slack.any():
                avg = U_p[slack] + nrm_pair[slack]
                U_p[slack] = avg / np.maximum(np.linalg.norm(avg, axis=1, keepdims=True), 1e-12)
        if O and act_obs.any():
            tight_o = act_obs & (dist_o < rsum_ao + 1e-4 + 0.005)
            if tight_o.any():
                ndrift = max(ndrift, float(np.max(np.linalg.norm((U_o - nrm_obs)[tight_o], axis=1))))
        hist.append({"iter": iters, "changed": changed, "max_violation_m": max_viol,
                     "active_pairs": int(act_pair.sum()), "active_obs": int(act_obs.sum()),
                     "normal_drift": ndrift, "worst_drift": worst})
        if verbose:
            print("[qp]", hist[-1])
        if changed == 0 and max_viol < tol_m and ndrift < 5e-3:
            break
        nrm_pair[:] = U_p
        if O:
            nrm_obs[:] = U_o
        ab, rhs = _assemble()
        X = _solve(ab, rhs)

    # final metrics on returned X
    dist_p, _ = _pair_normals(X, nrm_pair)
    min_pair = float(dist_p.min()) if P else float("inf")
    if O:
        dist_o, _ = _obs_normals(X, nrm_obs)
        rsum_ao = radii[:, None, None] + np.array([c[1] for c in obs_c])[None, :, None]
        clear = dist_o - rsum_ao
        min_clear = float(clear[np.isfinite(clear)].min()) if np.isfinite(clear).any() else float("inf")
    else:
        min_clear = float("inf")
    max_viol = max(0.0, (d_min - min_pair) if P else 0.0, -min_clear if O else 0.0)
    paths = np.transpose(X, (1, 0, 2)).copy()
    dev = np.linalg.norm(paths - obs_all, axis=2)
    return {
        "paths": paths,
        "paths_unconstrained": np.transpose(X_free, (1, 0, 2)).copy(),
        "iterations": iters,
        "max_violation_m": max_viol,
        "min_pair_dist_m": min_pair,
        "min_obstacle_clearance_m": min_clear,
        "solve_ms": float(np.mean(solve_times)),
        "solve_ms_total": float(np.sum(solve_times)),
        "wall_ms_total": (time.perf_counter() - t_all) * 1000.0,
        "n_solves": len(solve_times),
        "max_acc": max(second_diff_max(paths[a]) for a in range(A)),
        "max_obs_dev_m": float(np.max(np.where(obs_ok, dev, 0.0))),
        "backend": backend_used,
        "kd": kd,
        "n_vars": n,
        "history": hist,
        "converged": bool(max_viol < tol_m),
    }


# ----------------------------------------------------------------------------------------------
# 3. Camera projection + off-screen / occlusion gap filling
# ----------------------------------------------------------------------------------------------
def _euler_xyz_to_matrix(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx  # Blender 'XYZ' euler


def camera_matrix_from_frame(cf):
    """cam-to-world 4x4 from a camera_frames entry ('matrix' preferred, else loc + XYZ euler)."""
    if cf.get("matrix") is not None:
        M = np.asarray(cf["matrix"], dtype=float)
        if M.shape != (4, 4):
            raise ValueError("camera frame 'matrix' must be 4x4")
        return M
    M = np.eye(4)
    M[:3, :3] = _euler_xyz_to_matrix(*[float(v) for v in cf["euler"]])
    M[:3, 3] = np.asarray(cf["loc"], dtype=float)
    return M


def projection_matrices_from_camera_track(doc, width=None, height=None):
    """{frame:int -> (3,4) P} with [u w, v w, w]^T = P [X,1]^T, w = depth in front of camera (>0).
    Blender camera looks along local -Z, +Y up; pixel v grows downward; horizontal sensor fit
    (f_px = focal_mm / sensor_width_mm * W) when W >= H, vertical fit (sensor along H) otherwise.
    Optional per-frame / doc-level 'shift_x', 'shift_y' (Blender lens shift, fraction of max(W,H))."""
    W = int(width or doc["width"])
    H = int(height or doc["height"])
    out = {}
    for fk, cf in doc["camera_frames"].items():
        M = camera_matrix_from_frame(cf)
        Minv = np.linalg.inv(M)
        focal = float(cf.get("focal_mm", doc.get("focal_mm", 35.0)))
        sensor = float(cf.get("sensor_width_mm", doc.get("sensor_width_mm", 36.0)))
        f_px = focal / sensor * float(max(W, H))
        sx = float(cf.get("shift_x", doc.get("shift_x", 0.0))) * max(W, H)
        sy = float(cf.get("shift_y", doc.get("shift_y", 0.0))) * max(W, H)
        K = np.array([[f_px, 0.0, W / 2.0 + sx], [0.0, -f_px, H / 2.0 - sy], [0.0, 0.0, 1.0]])
        flip = np.diag([1.0, 1.0, -1.0])
        out[int(fk)] = K @ flip @ Minv[:3, :]
    return out


def project_points(P, xyz):
    """Project (M,3) or (3,) world points. Returns (u, v, w); w <= 0 means behind the camera."""
    X = np.atleast_2d(np.asarray(xyz, dtype=float))
    h = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1) @ np.asarray(P, dtype=float).T
    w = h[:, 2]
    ws = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return h[:, 0] / ws, h[:, 1] / ws, w


def _outside_by_px(P, xyz, W, H):
    """Signed pixel distance outside the image rectangle (>0 outside, <0 inside). Behind camera
    -> +1e6 (always offscreen)."""
    u, v, w = project_points(P, xyz)
    out = np.maximum.reduce([-u, u - W, -v, v - H])
    return np.where(w <= 1e-6, 1e6, out)


def fill_track_gaps_spline(frames, xyz, observed_mask, cam_proj=None, img_w=None, img_h=None,
                           border_frac=0.04, margin_px=40.0, max_extrap=60, bbox_centers=None,
                           vel_window=8, vel_model="linear_accel", lookahead_frames=3, decay_tau=None,
                           exit_window="auto", smooth_sigma=1.5):
    """Fill unobserved frames of a world track (N,3).

    Gap classes: 'occlusion' (boundary bbox centre away from borders), 'offscreen_exit',
    'offscreen_reentry', 'offscreen_exit_reentry' (boundary centre within border_frac of an edge,
    or its observed pixel velocity carries it out of the image within lookahead_frames).
    Interior gaps: cubic Hermite with end velocities from a robust (Theil-Sen) local linear fit over
    up to `vel_window` observed frames -> C1 at both ends. Leading / trailing gaps: damped
    constant-velocity extrapolation x0 + v tau (1 - exp(-k/tau)), capped at max_extrap frames, then hold.
    Frustum constraint (offscreen gaps only, needs cam_proj {frame: 3x4} + img_w/img_h): samples that
    project inside the image expanded by margin_px are pushed outward (camera-right axis toward the
    exit side for left/right borders; camera forward axis for bottom/top) by bisection until they
    are >= the required margin outside; the push field is smoothed (upper envelope) and tapered so
    the gap ends stay C1.
    exit_window: 'auto' -> near each border endpoint the required outside-margin ramps linearly from
    the observed endpoint's pixel position to +margin_px at the observed exit/entry pixel speed (the
    only way to stay C1 when the last observed centre is still inside the frame); 0 -> strict:
    every gap sample must be >= margin_px outside (C1 may break at the gap ends); int k>0 -> like
    auto but the edge window is capped at k frames (auto cap = 12).
    bbox_centers (N,2) optional observed pixel centres used for classification (else projection).
    Returns dict(xyz, filled_mask, gaps=[report...])."""
    fr = np.asarray(frames, dtype=int).reshape(-1)
    X = np.asarray(xyz, dtype=float).copy()
    obs = np.asarray(observed_mask, dtype=bool).reshape(-1)
    N = fr.size
    if X.shape != (N, 3):
        raise ValueError("fill_track_gaps_spline: xyz must be (N,3)")
    if np.any(np.diff(fr) != 1):
        raise ValueError("fill_track_gaps_spline: frames must be consecutive integers")
    if not obs.any():
        raise ValueError("fill_track_gaps_spline: no observed frames")
    if not np.isfinite(X[obs]).all():
        raise ValueError("fill_track_gaps_spline: observed samples contain NaN")
    have_cam = cam_proj is not None
    if have_cam and (img_w is None or img_h is None):
        raise ValueError("fill_track_gaps_spline: cam_proj requires img_w and img_h")
    if have_cam:
        missing = [int(f) for f in fr if int(f) not in cam_proj]
        if missing:
            raise ValueError(f"fill_track_gaps_spline: cam_proj missing frames e.g. {missing[:5]}")
    W = float(img_w) if img_w else None
    H = float(img_h) if img_h else None
    tau = float(decay_tau) if decay_tau else max(1.0, max_extrap / 3.0)

    def _px(i):
        if bbox_centers is not None:
            c = np.asarray(bbox_centers[i], dtype=float)
            if np.isfinite(c).all():
                return c
        if have_cam:
            u, v, wz = project_points(cam_proj[int(fr[i])], X[i])
            if wz[0] > 1e-6:
                return np.array([u[0], v[0]])
        return None

    def _border_side(i_edge, direction):
        """Border the gap endpoint i_edge is near / heading through. direction=+1: gap after the
        endpoint (exit), -1: gap before it (re-entry). Near = within border_frac of an edge, OR the
        observed pixel velocity extrapolated `lookahead_frames` into the gap leaves the image."""
        px = _px(i_edge)
        if px is None or W is None:
            return None
        bx, by = border_frac * W, border_frac * H
        d = {"left": px[0] - 0.0, "right": W - px[0], "top": px[1] - 0.0, "bottom": H - px[1]}
        lim = {"left": bx, "right": bx, "top": by, "bottom": by}
        near = [(d[k], k) for k in d if d[k] <= lim[k]]
        if near:
            return min(near)[1]
        j = i_edge - direction  # observed neighbour inside the run
        if lookahead_frames > 0 and 0 <= j < N and obs[j]:
            pn = _px(j)
            if pn is not None:
                pe = px + (px - pn) * float(lookahead_frames)
                dd = {"left": -pe[0], "right": pe[0] - W, "top": -pe[1], "bottom": pe[1] - H}
                outk = [(dd[k], k) for k in dd if dd[k] > 0.0]
                if outk:
                    return max(outk)[1]
        return None

    def _vel_at(i_edge, direction):
        """End velocity from the observed run adjacent to i_edge (direction -1: run before, +1: after).
        Robust local linear fit (Theil-Sen) of position; with vel_model='linear_accel' (default) the
        velocity itself is fitted by a robust line (Theil-Sen on first differences) and evaluated at
        the endpoint, removing the half-window lag of a plain linear fit under acceleration."""
        idx = [i_edge]
        j = i_edge + direction
        while 0 <= j < N and obs[j] and len(idx) < vel_window:
            idx.append(j)
            j += direction
        idx = sorted(idx)
        t = fr[idx].astype(float)
        v_lin = _theil_sen_slope(t, X[idx])
        if vel_model == "linear" or len(idx) < 4:
            return np.asarray(v_lin, dtype=float)
        if vel_model != "linear_accel":
            raise ValueError(f"fill_track_gaps_spline: unknown vel_model {vel_model!r}")
        d1 = np.diff(X[idx], axis=0) / np.diff(t)[:, None]
        tm = 0.5 * (t[1:] + t[:-1])
        acc = _theil_sen_slope(tm, d1)
        te = float(fr[i_edge])
        return np.median(d1 - acc[None, :] * (tm - te)[:, None], axis=0)

    filled = ~obs
    reports = []
    for (g0, g1) in _runs(~obs):
        a = g0 - 1  # last observed before gap
        b = g1 + 1  # first observed after gap
        lead, trail = a < 0, b >= N
        side_a = _border_side(a, +1) if not lead else None
        side_b = _border_side(b, -1) if not trail else None
        if lead:
            gtype = "offscreen_reentry" if side_b else "occlusion"
        elif trail:
            gtype = "offscreen_exit" if side_a else "occlusion"
        elif side_a and side_b:
            gtype = "offscreen_exit_reentry"
        elif side_a:
            gtype = "offscreen_exit"
        elif side_b:
            gtype = "offscreen_reentry"
        else:
            gtype = "occlusion"
        rep = {"start_frame": int(fr[g0]), "end_frame": int(fr[g1]), "length": int(g1 - g0 + 1),
               "type": gtype, "exit_side": side_a, "reentry_side": side_b,
               "classified_with_camera": bool(have_cam or bbox_centers is not None)}
        # ----- base fill -----
        if not lead and not trail:
            va = _vel_at(a, -1)
            vb = _vel_at(b, +1)
            T = float(fr[b] - fr[a])
            t = (fr[g0:g1 + 1] - fr[a]) / T
            h00 = 2 * t ** 3 - 3 * t ** 2 + 1
            h10 = t ** 3 - 2 * t ** 2 + t
            h01 = -2 * t ** 3 + 3 * t ** 2
            h11 = t ** 3 - t ** 2
            X[g0:g1 + 1] = (h00[:, None] * X[a] + h10[:, None] * (va * T) + h01[:, None] * X[b]
                            + h11[:, None] * (vb * T))
            rep["method"] = "cubic_hermite"
            rep["v_start"] = np.asarray(va).tolist()
            rep["v_end"] = np.asarray(vb).tolist()
        elif lead and trail:
            raise ValueError("fill_track_gaps_spline: whole track unobserved")
        else:
            if trail:
                v = _vel_at(a, -1)
                k = np.minimum(fr[g0:g1 + 1] - fr[a], max_extrap).astype(float)
                X[g0:g1 + 1] = X[a] + v[None, :] * (tau * (1.0 - np.exp(-k / tau)))[:, None]
            else:
                v = _vel_at(b, +1)
                k = np.minimum(fr[b] - fr[g0:g1 + 1], max_extrap).astype(float)
                X[g0:g1 + 1] = X[b] - v[None, :] * (tau * (1.0 - np.exp(-k / tau)))[:, None]
            rep["method"] = "damped_const_velocity"
            rep["v_edge"] = np.asarray(v).tolist()
            rep["hold_after_frames"] = int(max_extrap)
        # ----- frustum constraint for offscreen gaps -----
        rep["n_pushed"] = 0
        rep["max_push_m"] = 0.0
        if gtype.startswith("offscreen") and have_cam:
            idx = np.arange(g0, g1 + 1)
            req = np.full(idx.size, float(margin_px))
            # exit / entry windows
            win_info = {}
            for edge, side, direction in ((a, side_a, +1), (b, side_b, -1)):
                if side is None or exit_window == 0 or not (0 <= edge < N):
                    continue
                P_e = cam_proj[int(fr[edge])]
                ob_e = float(_outside_by_px(P_e, X[edge], W, H)[0])
                # observed pixel speed toward the outside, from the observed run
                nb_i = edge - direction
                if 0 <= nb_i < N and obs[nb_i]:
                    ob_n = float(_outside_by_px(cam_proj[int(fr[nb_i])], X[nb_i], W, H)[0])
                    spd = max(ob_e - ob_n, 1e-3)
                else:
                    spd = 1e-3
                need = float(margin_px) - ob_e
                # required outward progress: half the observed exit pixel speed (natural deceleration
                # is tolerated, no push while the base fill keeps moving out), but the window never
                # exceeds max_win frames (a stalled actor is pushed out within max_win frames)
                max_win = int(exit_window) if (exit_window != "auto" and int(exit_window) > 0) else 12
                spd_req = max(0.5 * spd, need / float(max_win)) if need > 0 else spd
                nwin = int(min(idx.size, max(1, math.ceil(need / spd_req)))) if need > 0 else 0
                win_info["exit" if direction > 0 else "reentry"] = nwin
                for k_ in range(nwin):
                    j = k_ if direction > 0 else idx.size - 1 - k_
                    req[j] = min(req[j], ob_e + spd_req * (k_ + 1))
            rep["edge_windows"] = win_info
            push = np.zeros(idx.size)
            dirs = np.zeros((idx.size, 3))
            for j, i in enumerate(idx):
                P_i = cam_proj[int(fr[i])]
                ob = float(_outside_by_px(P_i, X[i], W, H)[0])
                # direction: camera right (left/right) or camera forward (top/bottom), horizontal
                side = side_a if (side_a is not None and (side_b is None or j < idx.size / 2)) else side_b
                # camera axes from P: right = world dir with d(u w)=1, d(v w)=0, d(w)=0;
                # forward = gradient of depth w (third row of P[:, :3])
                cam_r = np.linalg.solve(P_i[:, :3], np.array([1.0, 0.0, 0.0]))
                cam_f = np.asarray(P_i[2, :3], dtype=float).copy()
                if side in ("left", "right"):
                    d = cam_r.copy()
                    d[2] = 0.0
                    d /= max(np.linalg.norm(d), 1e-12)
                    if side == "left":
                        d = -d
                else:
                    d = cam_f.copy()
                    d[2] = 0.0
                    d /= max(np.linalg.norm(d), 1e-12)
                    if side == "bottom":
                        d = -d
                dirs[j] = d
                if ob >= req[j]:
                    continue
                lo, hi = 0.0, 1.0
                while float(_outside_by_px(P_i, X[i] + hi * d, W, H)[0]) < req[j]:
                    hi *= 2.0
                    if hi > 1e4:
                        raise RuntimeError("fill_track_gaps_spline: frustum push did not converge")
                for _it in range(48):
                    mid = 0.5 * (lo + hi)
                    if float(_outside_by_px(P_i, X[i] + mid * d, W, H)[0]) >= req[j]:
                        hi = mid
                    else:
                        lo = mid
                push[j] = hi * 1.0005
            if push.max() > 0.0:
                # smooth upper envelope of the push magnitude, pinned to 0 at the observed gap ends
                ext = np.concatenate([[0.0], push, [0.0]])
                s = ext.copy()
                for _ in range(20):
                    s = np.maximum(ext, _gauss_smooth(s, smooth_sigma))
                    s[0] = s[-1] = 0.0
                s = s[1:-1]
                X[idx] = X[idx] + s[:, None] * dirs
                # verify / final exact enforcement
                for j, i in enumerate(idx):
                    P_i = cam_proj[int(fr[i])]
                    if float(_outside_by_px(P_i, X[i], W, H)[0]) < req[j] - 1e-6:
                        lo, hi = 0.0, 1.0
                        while float(_outside_by_px(P_i, X[i] + hi * dirs[j], W, H)[0]) < req[j]:
                            hi *= 2.0
                        for _it in range(48):
                            mid = 0.5 * (lo + hi)
                            if float(_outside_by_px(P_i, X[i] + mid * dirs[j], W, H)[0]) >= req[j]:
                                hi = mid
                            else:
                                lo = mid
                        X[i] = X[i] + hi * 1.0005 * dirs[j]
                        s[j] += hi
                rep["n_pushed"] = int((push > 0).sum())
                rep["max_push_m"] = round(float(s.max()), 4)
            obp = np.array([float(_outside_by_px(cam_proj[int(fr[i])], X[i], W, H)[0]) for i in idx])
            rep["min_outside_px"] = round(float(obp.min()), 2)
            rep["n_samples_outside_margin"] = int((obp >= margin_px - 1e-6).sum())
        elif gtype == "occlusion" and have_cam:
            obp = np.array([float(_outside_by_px(cam_proj[int(fr[i])], X[i], W, H)[0])
                            for i in range(g0, g1 + 1)])
            rep["min_outside_px"] = round(float(obp.min()), 2)
        # C1 report at the gap ends: discrete velocity mismatch, observed velocity linearly
        # extrapolated one step (exact for constant-acceleration motion)
        def _vm(i_in, i_gap, i_far):
            if not (0 <= i_far < N):
                return None
            step = i_far - i_in
            v_obs = X[i_in] - X[i_far]
            i_far2 = i_far + step
            if 0 <= i_far2 < N and obs[i_far2]:
                v_obs = 2.0 * v_obs - (X[i_far] - X[i_far2])
            v_fill = X[i_gap] - X[i_in]
            nv = float(np.linalg.norm(v_obs))
            return round(float(np.linalg.norm(v_fill - v_obs) / max(nv, 1e-9)), 4)
        rep["vel_mismatch_start"] = _vm(a, g0, a - 1) if not lead else None
        rep["vel_mismatch_end"] = _vm(b, g1, b + 1) if not trail else None
        reports.append(rep)
    return {"xyz": X, "filled_mask": filled, "gaps": reports}
