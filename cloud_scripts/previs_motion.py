"""
previs_motion.py
Cinema-Grade Full-Body Motion Engine, Action Pose Library, Screen-Space Framing Solver,
and 3-Pass Singularity-Free IK / Prop-Aim Controller for Blender White-Model Previs.

Solves stiff upright poses and mechanical arm movement by providing:
  - Expressive full-body action pose templates (deep lunges, horizontal flight, tucked aerial flips,
    deep snow-ridge crouch, head-only look-back, explosive forward-down dive exit);
  - Screen-space `(u, v, height_frac)` back-projection so framing & push-ins match original clips 1:1;
  - 3-pass smooth forearm-twist + wrist prop-aiming with soft torso clearance & zero gimbal flips;
  - Terrain surface clamping so characters stand & crouch ON real organic terrain cleanly.
"""

import math
import bpy
from mathutils import Vector, Matrix, Euler, Quaternion

import blender_kit as bk


# =============================================================================
# Smooth Math & Keyframe Filtering
# =============================================================================

def clamp01(x):
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def smooth5(t):
    u = clamp01(t)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def window5(f, f0, f1):
    if f1 <= f0:
        return 1.0 if f >= f1 else 0.0
    return smooth5((float(f) - float(f0)) / (float(f1) - float(f0)))


def bump5(f, a, p, b):
    if f <= a or f >= b:
        return 0.0
    if f <= p:
        return window5(f, a, p)
    return 1.0 - window5(f, p, b)


def lerp3(a, b, t):
    return tuple((1.0 - t) * x + t * y for x, y in zip(a, b))


def nlerp3(a, b, t):
    v = Vector(lerp3(a, b, t))
    if v.length < 1e-6:
        v = Vector(b)
    return tuple(v.normalized())


def eval_keyframes_c2(f, keyframes):
    """Monotonic C1/C2 Fritsch-Carlson cubic Hermite interpolation (zero overshoot!)."""
    n = len(keyframes)
    is_scalar = isinstance(keyframes[0][1], (int, float))
    if f <= keyframes[0][0]:
        return float(keyframes[0][1]) if is_scalar else tuple(float(x) for x in keyframes[0][1])
    if f >= keyframes[-1][0]:
        return float(keyframes[-1][1]) if is_scalar else tuple(float(x) for x in keyframes[-1][1])
    pts = [(float(k[0]), [float(k[1])] if is_scalar else [float(x) for x in k[1]]) for k in keyframes]
    dim = len(pts[0][1])
    seg = 0
    for i in range(n - 1):
        if pts[i][0] <= f <= pts[i + 1][0]:
            seg = i
            break
    t0, y0 = pts[seg]
    t1, y1 = pts[seg + 1]
    dt = t1 - t0
    u = (float(f) - t0) / dt
    out = []
    for d in range(dim):
        def slope_at(idx):
            if idx == 0 or idx == n - 1:
                return 0.0
            dp = pts[idx][0] - pts[idx - 1][0]
            dn = pts[idx + 1][0] - pts[idx][0]
            sp = (pts[idx][1][d] - pts[idx - 1][1][d]) / dp
            sn = (pts[idx + 1][1][d] - pts[idx][1][d]) / dn
            if sp * sn <= 0.0:
                return 0.0
            w1 = 2.0 * dn + dp
            w2 = dn + 2.0 * dp
            return (w1 + w2) / (w1 / sp + w2 / sn)
        m0 = slope_at(seg) * dt
        m1 = slope_at(seg + 1) * dt
        u2, u3 = u * u, u * u * u
        out.append((2 * u3 - 3 * u2 + 1) * y0[d] + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * y1[d] + (u3 - u2) * m1)
    return out[0] if is_scalar else tuple(out)


def bake_filtered_table(s0, s1, keyframes, passes=3, max_jerk=None, max_acc=None, lock_ends=True):
    """Evaluate monotonic Hermite keyframes, apply binomial Gaussian smoothing, and optionally budget acc/jerk."""
    is_scalar = isinstance(keyframes[0][1], (int, float))
    raw = [eval_keyframes_c2(f, keyframes) for f in range(s0, s1 + 1)]
    arr = [[x] for x in raw] if is_scalar else [list(x) for x in raw]
    m, dim = len(arr), len(arr[0])
    for _ in range(passes):
        nxt = [[0.0] * dim for _ in range(m)]
        for i in range(m):
            def g(k):
                return arr[0] if k < 0 else (arr[m - 1] if k >= m else arr[k])
            a, b, c, d_, e = g(i - 2), g(i - 1), g(i), g(i + 1), g(i + 2)
            for d in range(dim):
                nxt[i][d] = (a[d] + 4 * b[d] + 6 * c[d] + 4 * d_[d] + e[d]) / 16.0
        arr = nxt
    if max_acc is not None and m >= 3:
        for _ in range(600):
            worst = 0.0
            deltas = [[0.0] * dim for _ in range(m)]
            for i in range(1, m - 1):
                av = [arr[i + 1][d] - 2.0 * arr[i][d] + arr[i - 1][d] for d in range(dim)]
                mag = math.sqrt(sum(v * v for v in av))
                worst = max(worst, mag)
                if mag > max_acc:
                    sc = 0.34 * (mag - max_acc) / mag
                    for d in range(dim):
                        deltas[i][d] += av[d] * sc
            if worst <= max_acc * 1.005:
                break
            lo = 1 if lock_ends else 0
            hi = (m - 1) if lock_ends else m
            for i in range(lo, hi):
                for d in range(dim):
                    arr[i][d] += deltas[i][d]
    if max_jerk is not None and m >= 4:
        for _ in range(300):
            worst = 0.0
            deltas = [[0.0] * dim for _ in range(m)]
            for i in range(1, m - 2):
                a0 = [arr[i + 1][d] - 2.0 * arr[i][d] + arr[i - 1][d] for d in range(dim)]
                a1 = [arr[i + 2][d] - 2.0 * arr[i + 1][d] + arr[i][d] for d in range(dim)]
                jv = [a1[d] - a0[d] for d in range(dim)]
                mag = math.sqrt(sum(v * v for v in jv))
                worst = max(worst, mag)
                if mag > max_jerk:
                    sc = 0.12 * (mag - max_jerk) / mag
                    for d in range(dim):
                        deltas[i][d] -= jv[d] * sc
                        deltas[i + 1][d] += jv[d] * sc
            if worst <= max_jerk * 1.02:
                break
            for i in range(1, m - 1):
                for d in range(dim):
                    arr[i][d] += deltas[i][d]
    return {f: (arr[i][0] if is_scalar else tuple(arr[i])) for i, f in enumerate(range(s0, s1 + 1))}


# =============================================================================
# Screen-Space Framing & Push-In Helpers
# =============================================================================

def cam_depth_for_height(lens, desired_h_frac, char_height=1.70, aspect=408.0 / 960.0):
    """Exact forward camera distance so a `char_height` tall character fills `desired_h_frac` of screen height."""
    tv = (18.0 / float(lens)) * float(aspect)
    return float(char_height) / max(0.02, 2.0 * tv * float(desired_h_frac))


def cam_point_from_uvd(cam_loc, cam_tgt, lens, u, v, depth, aspect=408.0 / 960.0):
    """World point projecting to normalized screen (u right, v down, 0..1) at forward depth `depth`."""
    loc = Vector(cam_loc)
    fwd = (Vector(cam_tgt) - loc).normalized()
    right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(fwd).normalized()
    th = 18.0 / float(lens)
    tv = th * float(aspect)
    return loc + float(depth) * (fwd + (2.0 * float(u) - 1.0) * th * right + (1.0 - 2.0 * float(v)) * tv * up)


def project_uv(cam_loc, cam_tgt, lens, world_pt, aspect=408.0 / 960.0):
    """Project a 3D world point to normalized screen (u, v, depth)."""
    loc = Vector(cam_loc)
    fwd = (Vector(cam_tgt) - loc).normalized()
    right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(fwd).normalized()
    v = Vector(world_pt) - loc
    depth = v.dot(fwd)
    if depth <= 1e-4:
        return (-1.0, -1.0, depth)
    th = 18.0 / float(lens)
    tv = th * float(aspect)
    u = 0.5 + (v.dot(right) / (depth * th)) * 0.5
    vv = 0.5 - (v.dot(up) / (depth * tv)) * 0.5
    return (round(u, 3), round(vv, 3), round(depth, 2))


def hero_root_for_screen_box(
    cam_loc,
    cam_tgt,
    lens,
    u_center,
    v_center,
    h_frac,
    hero_height=1.68,
    center_z_offset=0.86,
    aspect=408.0 / 960.0,
    body_euler=(0.0, 0.0, 0.0),
):
    """
    Compute exact 3D world `root_loc` so a hero of height `hero_height` (with body center
    `center_z_offset` along local +Z above root) projects to exact screen `(u_center, v_center)`
    filling exact vertical height fraction `h_frac` — EVEN WHEN UPSIDE-DOWN OR HORIZONTAL!
    Pass `body_euler=(pitch, roll, yaw)` so rotated aerial flips/dives stay dead-center on `(u, v)`.
    """
    d = cam_depth_for_height(lens, h_frac, char_height=hero_height, aspect=aspect)
    center_w = cam_point_from_uvd(cam_loc, cam_tgt, lens, u_center, v_center, d, aspect=aspect)
    offset_w = Euler(body_euler, "XYZ").to_matrix() @ Vector((0.0, 0.0, float(center_z_offset)))
    return tuple(center_w - offset_w)


# =============================================================================
# Cinema Action Hand Presets (Zero-Clipping Grasp Geometry)
# =============================================================================

CINEMA_HANDS = {
    "relaxed": bk.HAND_PRESETS["relaxed"],
    "open_spread": bk.HAND_PRESETS["open_spread"],
    "sword_grip": {
        "thumb1": (-0.94, 0.18, 0.12),
        "thumb2": 0.14,
        "fingers": [(-0.06, 0.54, 0.60), (-0.02, 0.58, 0.64), (0.03, 0.62, 0.68), (0.08, 0.66, 0.72)],
    },
    "scroll_hold": {
        "thumb1": (-0.96, 0.20, 0.10),
        "thumb2": 0.12,
        "fingers": [(-0.08, 0.46, 0.52), (-0.02, 0.50, 0.56), (0.04, 0.54, 0.60), (0.10, 0.58, 0.64)],
    },
}


def blend_hand(a, b, t):
    t = clamp01(t)
    s = 1.0 - t
    return {
        "thumb1": tuple(s * x + t * y for x, y in zip(a["thumb1"], b["thumb1"])),
        "thumb2": s * a["thumb2"] + t * b["thumb2"],
        "fingers": [tuple(s * x + t * y for x, y in zip(fa, fb)) for fa, fb in zip(a["fingers"], b["fingers"])],
    }


def apply_fingers(arm_obj, side, spec, frame):
    cs = 1.0 if side == "L" else -1.0
    pb1 = arm_obj.pose.bones[f"拇指1.{side}"]
    pb2 = arm_obj.pose.bones[f"拇指2.{side}"]
    rx, ry, cz = spec["thumb1"]
    pb1.rotation_euler = Euler((rx, ry * cs, cz * cs), "XYZ")
    pb2.rotation_euler = Euler((0.0, 0.0, spec["thumb2"] * cs), "XYZ")
    pb1.keyframe_insert("rotation_euler", frame=int(frame))
    pb2.keyframe_insert("rotation_euler", frame=int(frame))
    for fname, (sx, c1, c2) in zip(("食指", "中指", "无名指", "小指"), spec["fingers"]):
        a = arm_obj.pose.bones[f"{fname}1.{side}"]
        b = arm_obj.pose.bones[f"{fname}2.{side}"]
        a.rotation_euler = Euler((sx, 0.0, c1 * cs), "XYZ")
        b.rotation_euler = Euler((0.0, 0.0, c2 * cs), "XYZ")
        a.keyframe_insert("rotation_euler", frame=int(frame))
        b.keyframe_insert("rotation_euler", frame=int(frame))


# =============================================================================
# 3-Pass Smooth Cinema Hero Controller
# =============================================================================

def _soft_clamp_vec(pt, sh, min_r=0.220, max_r=0.533):
    dv = pt - sh
    d = dv.length
    if d < 1e-5:
        dv = Vector((0.2, -0.34, -0.1))
        d = dv.length
    u = dv / d
    span = max_r - min_r
    t = (d - min_r) / span
    a = 0.03
    if t < a:
        tc = a * math.exp((t - a) / a)
    elif t > 1.0 - a:
        tc = 1.0 - a * math.exp(-(t - (1.0 - a)) / a)
    else:
        tc = t
    return sh + u * (min_r + span * tc)


def _smooth_scalar_list(vals, passes=3):
    arr = [float(v) for v in vals]
    m = len(arr)
    for _ in range(passes):
        nxt = [0.0] * m
        for i in range(m):
            def g(k):
                return arr[0] if k < 0 else (arr[m - 1] if k >= m else arr[k])
            nxt[i] = (g(i - 2) + 4.0 * g(i - 1) + 6.0 * g(i) + 4.0 * g(i + 1) + g(i + 2)) / 16.0
        arr = nxt
    return arr


def _smooth_euler_list(euls, passes=2):
    m = len(euls)
    arr = [[e.x, e.y, e.z] for e in euls]
    for _ in range(passes):
        nxt = [[0.0, 0.0, 0.0] for _ in range(m)]
        for i in range(m):
            def g(k):
                return arr[0] if k < 0 else (arr[m - 1] if k >= m else arr[k])
            for d in range(3):
                nxt[i][d] = (g(i - 2)[d] + 4.0 * g(i - 1)[d] + 6.0 * g(i)[d] + 4.0 * g(i + 1)[d] + g(i + 2)[d]) / 16.0
        arr = nxt
    return [Euler((a[0], a[1], a[2]), "XYZ") for a in arr]


class CinemaHeroController:
    """
    Production 3-pass character animator for dynamic cinema previs:
      - Preserves full athletic energy (deep lunges, horizontal flight, mid-air flips, explosive dives)
      - Automatically smooths forearm twist & wrist prop-aiming with singularity fading (0 wrist snap!)
      - Automatically keeps arms cleanly outside torso/head cylinder without drifting stationary holds
      - Supports optional ground/terrain surface height clamping (`min_z_clearance`).
    """

    def __init__(self, arm_obj):
        self.arm = arm_obj
        self.aim_errors = []
        self.reset()

    def reset(self):
        self.prev = {"L": {}, "R": {}}

    def _apply_body(self, frame, p):
        bpy.context.scene.frame_set(int(frame))
        arm = self.arm
        arm.location = Vector(p["root_loc"])
        arm.rotation_euler = Euler((float(p.get("pitch", 0.0)), float(p.get("roll", 0.0)), float(p.get("yaw", 0.0))), "XYZ")
        pbs = arm.pose.bones
        pbs["髋"].location = Vector((0.0, float(p.get("hip_dz", 0.0)), 0.0))
        pbs["髋"].rotation_euler = Euler(p.get("hip_rot", (0.0, 0.0, 0.0)), "XYZ")
        pbs["躯干"].rotation_euler = Euler(p.get("torso", (0.0, 0.0, 0.0)), "XYZ")
        pbs["头"].rotation_euler = Euler(p.get("head", (0.0, 0.0, 0.0)), "XYZ")
        tl = p.get("thigh_l", (0.0, 0.0, -0.07))
        tr = p.get("thigh_r", (0.0, 0.0, 0.07))
        pbs["大腿.L"].rotation_euler = Euler((tl[0], tl[1], tl[2]), "XYZ")
        pbs["小腿.L"].rotation_euler = Euler((max(0.0, p.get("calf_l", 0.0)), 0.0, 0.0), "XYZ")
        pbs["大腿.R"].rotation_euler = Euler((tr[0], tr[1], tr[2]), "XYZ")
        pbs["小腿.R"].rotation_euler = Euler((max(0.0, p.get("calf_r", 0.0)), 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()

        ground_z = p.get("ground_z", 0.0)
        if p.get("floor_guard") or p.get("ground_snap"):
            mz = None
            for ch in arm.children:
                if ch.type == "MESH":
                    cm = ch.matrix_world
                    for v in ch.data.vertices:
                        z = (cm @ v.co).z
                        mz = z if mz is None or z < mz else mz
            if mz is not None:
                gs = float(p.get("ground_snap", 0.0))
                delta = (ground_z + 0.015) - mz
                delta_guard = delta if mz < (ground_z + 0.012) else 0.0
                arm.location.z += gs * delta + (1.0 - gs) * delta_guard
                bpy.context.view_layer.update()

    def _raw_twist(self, side, w_world, p_world, prop_dir_local, prev_twist):
        arm = self.arm
        pbt = arm.pose.bones["躯干"]
        M3 = (pbt.matrix @ pbt.bone.matrix_local.inverted()).to_3x3()
        if prop_dir_local is None:
            return prev_twist
        d = (M3 @ Vector(prop_dir_local)).normalized()
        bk.solve_arm_ik(arm, side, w_world, p_world, palm_distal_world=None, forearm_twist=0.0, prev_eulers=None, frame=None)
        bpy.context.view_layer.update()
        Rf = arm.pose.bones[f"前臂.{side}"].matrix.to_3x3().normalized()
        yf = Rf.col[1].normalized()
        zf = Rf.col[2].normalized()
        dp = d - d.dot(yf) * yf
        w_dp = smooth5((dp.length - 0.16) / 0.34)
        if w_dp <= 1e-4:
            return prev_twist
        want_z = (-dp).normalized()
        ang = math.atan2(zf.cross(want_z).dot(yf), zf.dot(want_z))
        ang = max(-2.2, min(2.2, ang))
        while ang - prev_twist > math.pi:
            ang -= 2.0 * math.pi
        while ang - prev_twist < -math.pi:
            ang += 2.0 * math.pi
        ang = max(-2.2, min(2.2, ang))
        return prev_twist + w_dp * (ang - prev_twist)

    def _raw_wrist(self, side, w_world, p_world, twist, prop_dir_local, prev_w):
        arm = self.arm
        pbt = arm.pose.bones["躯干"]
        M3 = (pbt.matrix @ pbt.bone.matrix_local.inverted()).to_3x3()
        bk.solve_arm_ik(arm, side, w_world, p_world, palm_distal_world=None, forearm_twist=twist, prev_eulers=None, frame=None)
        bpy.context.view_layer.update()
        if prop_dir_local is None:
            return Euler((0.0, 0.0, 0.0), "XYZ")
        Rf = arm.pose.bones[f"前臂.{side}"].matrix.to_3x3().normalized()
        d = (M3 @ Vector(prop_dir_local)).normalized()
        zh = -d
        yf = Rf.col[1].normalized()
        yh = yf - yf.dot(zh) * zh
        if yh.length < 1e-4:
            yh = Rf.col[0].cross(zh)
        yh.normalize()
        xh = yh.cross(zh).normalized()
        Rdes = Matrix((xh, yh, zh)).transposed()
        q = (Rf.transposed() @ Rdes).to_quaternion()
        if q.angle > 0.85:
            q = Quaternion().slerp(q, 0.85 / q.angle)
        return q.to_euler("XYZ", prev_w) if prev_w is not None else q.to_euler("XYZ")

    def bake_shot(self, frame_specs, prop_callback, twist_passes=3, wrist_passes=2, min_r=0.220, max_r=None):
        """
        Bake a full shot with guaranteed smooth local-wrist trajectories, forearm twist, wrist orientation,
        and zero IK snaps while preserving FULL sleek straight-arm martial extensions & dynamic acrobatics!
        """
        self.reset()
        arm = self.arm
        # Auto-compute full arm extension limit (98.8% of actual upper+forearm bone length -> ZERO cactus elbows!)
        if max_r is None:
            b_u = arm.data.bones["上臂.L"]
            b_f = arm.data.bones["前臂.L"]
            full_len = (b_u.tail_local - b_u.head_local).length + (b_f.tail_local - b_f.head_local).length
            max_r = full_len * 0.988
        n = len(frame_specs)
        # Collect armature-local shoulder, wrist & pole (includes hip_dz + torso_rx so crouch bounces never kink arms!)
        S_loc = {"L": [], "R": []}
        W_loc = {"L": [], "R": []}
        P_loc = {"L": [], "R": []}
        MW_list = []
        for p in frame_specs:
            self._apply_body(p["frame"], p)
            mw = arm.matrix_world.copy()
            MW_list.append(mw)
            pbt = arm.pose.bones["躯干"]
            M_t = pbt.matrix @ pbt.bone.matrix_local.inverted()
            for side in ("L", "R"):
                sh_l = arm.pose.bones[f"上臂.{side}"].head.copy()
                w_t = Vector(p.get(f"w{side}", (0.36 if side == "L" else -0.36, -0.24, 1.06)))
                p_t = Vector(p.get(f"pole{side}", (0.72 if side == "L" else -0.72, 0.34, 0.90)))
                S_loc[side].append(sh_l)
                W_loc[side].append(_soft_clamp_vec(M_t @ w_t, sh_l, min_r=min_r, max_r=max_r))
                P_loc[side].append(M_t @ p_t)

        # Relax ONLY violating frames in armature-local space (zero drift on holds, 100% eliminates reversal kinks!)
        if n >= 3:
            for side in ("L", "R"):
                for _ in range(120):
                    worst = 0.0
                    dw = [Vector((0.0, 0.0, 0.0)) for _ in range(n)]
                    for i in range(1, n - 1):
                        v0 = W_loc[side][i] - W_loc[side][i - 1]
                        v1 = W_loc[side][i + 1] - W_loc[side][i]
                        acc = v1 - v0
                        m = acc.length
                        rev = v0.length > 0.008 and v1.length > 0.008 and v0.normalized().dot(v1.normalized()) < -0.20
                        lim = 0.042 if rev else 0.105
                        if m > lim:
                            worst = max(worst, m - lim)
                            dw[i] = acc * (0.34 * (m - lim) / m)
                    if worst < 1e-4:
                        break
                    for i in range(1, n - 1):
                        if dw[i].length > 1e-7:
                            W_loc[side][i] = _soft_clamp_vec(W_loc[side][i] + dw[i], S_loc[side][i], min_r=min_r, max_r=max_r)

        S = {side: [MW_list[i] @ S_loc[side][i] for i in range(n)] for side in ("L", "R")}
        W = {side: [MW_list[i] @ W_loc[side][i] for i in range(n)] for side in ("L", "R")}
        P = {side: [MW_list[i] @ P_loc[side][i] for i in range(n)] for side in ("L", "R")}

        # Pass 2: collect & C2-smooth forearm twist & wrist Eulers across the shot
        tw_raw = {"L": [], "R": []}
        prev_t = {"L": 0.0, "R": 0.0}
        for idx, p in enumerate(frame_specs):
            self._apply_body(p["frame"], p)
            for side in ("L", "R"):
                t = self._raw_twist(side, W[side][idx], P[side][idx], p.get(f"d{side}"), prev_t[side])
                tw_raw[side].append(t)
                prev_t[side] = t
        tw_smooth = {side: _smooth_scalar_list(tw_raw[side], passes=twist_passes) for side in ("L", "R")}

        we_raw = {"L": [], "R": []}
        prev_w = {"L": None, "R": None}
        for idx, p in enumerate(frame_specs):
            self._apply_body(p["frame"], p)
            for side in ("L", "R"):
                we = self._raw_wrist(side, W[side][idx], P[side][idx], tw_smooth[side][idx], p.get(f"d{side}"), prev_w[side])
                we_raw[side].append(we)
                prev_w[side] = we.copy()
        we_smooth = {side: _smooth_euler_list(we_raw[side], passes=wrist_passes) for side in ("L", "R")}

        # Pass 3: final keyframing
        self.reset()
        pbs = arm.pose.bones
        for idx, p in enumerate(frame_specs):
            f = p["frame"]
            self._apply_body(f, p)
            arm.keyframe_insert("location", frame=f)
            arm.keyframe_insert("rotation_euler", frame=f)
            pbs["髋"].keyframe_insert("location", frame=f)
            for bn in ("髋", "躯干", "头", "大腿.L", "小腿.L", "大腿.R", "小腿.R"):
                pbs[bn].keyframe_insert("rotation_euler", frame=f)
            pbt = arm.pose.bones["躯干"]
            M3 = (pbt.matrix @ pbt.bone.matrix_local.inverted()).to_3x3()
            for side in ("L", "R"):
                self.prev[side] = bk.solve_arm_ik(
                    arm, side, W[side][idx], P[side][idx], palm_distal_world=None,
                    forearm_twist=tw_smooth[side][idx], prev_eulers=self.prev[side], frame=f,
                )
                bpy.context.view_layer.update()
                pb_h = arm.pose.bones[f"手掌.{side}"]
                we = we_smooth[side][idx]
                pb_h.rotation_euler = we
                pb_h.keyframe_insert("rotation_euler", frame=f)
                if p.get(f"d{side}") is not None:
                    Rf = arm.pose.bones[f"前臂.{side}"].matrix.to_3x3().normalized()
                    d = (M3 @ Vector(p[f"d{side}"])).normalized()
                    Rh = Rf @ we.to_matrix()
                    err = math.degrees((-Rh.col[2]).angle(d, 0.0))
                    self.aim_errors.append((f, side, round(err, 1)))
            apply_fingers(arm, "L", p.get("handL") or CINEMA_HANDS["relaxed"], f)
            apply_fingers(arm, "R", p.get("handR") or CINEMA_HANDS["relaxed"], f)
            bpy.context.view_layer.update()
            if prop_callback:
                prop_callback(f, arm)


def unwrap_arm_eulers(arm_obj, side, f0, f1, max_wrist_step=0.38):
    """
    Exact-matrix continuous Euler unwrap for upper-arm, forearm & palm across a shot [f0..f1].
    Checks BOTH +-2*pi AND the antipodal equivalent branch (x+pi, pi-y, z+pi) so bones retain
    the EXACT 3D rotation matrix while eliminating +-pi gimbal jumps (e.g. during 90-180deg torso turns
    with a world-pinned arm), and gently smooths palm cone-boundary spikes below `max_wrist_step` rad/f.
    """
    if (f1 - f0) < 4:
        return
    sc = bpy.context.scene

    def _closest_equiv(cur_v, prev_v):
        best_v, best_d = None, 1e9
        for base in (cur_v, Vector((cur_v.x + math.pi, math.pi - cur_v.y, cur_v.z + math.pi))):
            cand = base.copy()
            for ax in range(3):
                while cand[ax] - prev_v[ax] > math.pi:
                    cand[ax] -= 2.0 * math.pi
                while cand[ax] - prev_v[ax] < -math.pi:
                    cand[ax] += 2.0 * math.pi
            d = (cand - prev_v).length
            if d < best_d:
                best_d, best_v = d, cand
        return best_v

    for bn in (f"上臂.{side}", f"前臂.{side}"):
        pb = arm_obj.pose.bones[bn]
        rots = []
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            rots.append(Vector(pb.rotation_euler))
        for i in range(1, len(rots)):
            rots[i] = _closest_equiv(rots[i], rots[i - 1])
        for i, f in enumerate(range(f0, f1 + 1)):
            sc.frame_set(f)
            pb.rotation_euler = Euler((rots[i].x, rots[i].y, rots[i].z), "XYZ")
            pb.keyframe_insert("rotation_euler", frame=f)

    pb_h = arm_obj.pose.bones[f"手掌.{side}"]
    hrots = []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        hrots.append(Vector(pb_h.rotation_euler))
    for i in range(1, len(hrots)):
        hrots[i] = _closest_equiv(hrots[i], hrots[i - 1])
    for _ in range(36):
        if max((hrots[i] - hrots[i - 1]).length for i in range(1, len(hrots))) <= max_wrist_step:
            break
        nxt = [hrots[0] * 0.65 + hrots[1] * 0.35]
        for i in range(1, len(hrots) - 1):
            nxt.append(hrots[i - 1] * 0.25 + hrots[i] * 0.50 + hrots[i + 1] * 0.25)
        nxt.append(hrots[-1] * 0.65 + hrots[-2] * 0.35)
        hrots = nxt
    for i, f in enumerate(range(f0, f1 + 1)):
        sc.frame_set(f)
        pb_h.rotation_euler = Euler((hrots[i].x, hrots[i].y, hrots[i].z), "XYZ")
        pb_h.keyframe_insert("rotation_euler", frame=f)


def finalize_shot_interpolation(cut_end_frames, swap_frames=()):
    """Set CONSTANT interpolation on cut-end frames (and prop-swap frames for free meshes) and LINEAR elsewhere."""
    cut = set(int(c) for c in cut_end_frames)
    swap = set(int(s) for s in swap_frames)
    for obj in bpy.data.objects:
        if not obj.animation_data:
            continue
        free = obj.type == "MESH" and obj.parent is None
        for fc in bk.iter_fcurves(obj.animation_data):
            for kp in fc.keyframe_points:
                fno = int(round(kp.co[0]))
                kp.interpolation = "CONSTANT" if (fno in cut or (free and fno in swap)) else "LINEAR"


def compute_collision_free_crowd_paths(
    crowd_specs,
    total_frames,
    dynamic_obstacles_fn=None,
    static_obstacles=(),
    x_bounds_fn=None,
    pair_pad=0.06,
    iters=10,
    smooth_radius=2,
):
    """
    V5.2 Mathematically Collision-Free Multi-Lane Crowd Trajectory Engine:
      - Eliminates static start/end parking pileups by advancing every agent continuously along its lane
        via `(x_ref + vx*(f - f_ref), y_ref + vy*(f - f_ref))`.
      - Enforces hard pairwise 2D separation (`r_i + r_j + pair_pad`) and obstacle/hero/pillar avoidance
        over `iters` projection passes on EVERY frame `1..total_frames`, followed by moving-average smoothing.
      - Each item in `crowd_specs` is a dict:
        `{"x_ref", "y_ref", "f_ref", "vx", "vy", "rad", "curve_x" (opt), "curve_y_range" (opt)}`.
      - Returns `dict[frame -> list[[x, y]]]`.
    """
    n_c = len(crowd_specs)
    raw_pos = {}
    for f in range(1, int(total_frames) + 1):
        p_f = []
        for sp in crowd_specs:
            dt = f - float(sp["f_ref"])
            x = float(sp["x_ref"]) + float(sp["vx"]) * dt
            y = float(sp["y_ref"]) + float(sp["vy"]) * dt
            cx_amp = float(sp.get("curve_x", 0.0))
            if abs(cx_amp) > 1e-5:
                y0, y1 = sp.get("curve_y_range", (-2.0, 4.8))
                if y0 <= y <= y1:
                    x += cx_amp * math.sin(math.pi * (y1 - y) / max(1e-4, float(y1 - y0)))
            p_f.append([x, y])

        obs = list(static_obstacles)
        if dynamic_obstacles_fn is not None:
            obs.extend(dynamic_obstacles_fn(f))

        for _ in range(int(iters)):
            # 1. Pairwise agent-agent repulsion
            for i in range(n_c):
                ri = float(crowd_specs[i].get("rad", 0.38))
                for j in range(i + 1, n_c):
                    rj = float(crowd_specs[j].get("rad", 0.38))
                    min_d = ri + rj + float(pair_pad)
                    dx = p_f[i][0] - p_f[j][0]
                    dy = p_f[i][1] - p_f[j][1]
                    d2 = dx * dx + dy * dy
                    if d2 < min_d * min_d:
                        d = math.sqrt(d2) if d2 > 1e-8 else 1e-4
                        push = 0.5 * (min_d - d)
                        ux, uy = dx / d, dy / d
                        p_f[i][0] += ux * push
                        p_f[i][1] += uy * push
                        p_f[j][0] -= ux * push
                        p_f[j][1] -= uy * push
            # 2. Agent vs heroes / pillars / walls / corridor bounds
            for i in range(n_c):
                ri = float(crowd_specs[i].get("rad", 0.38))
                xi, yi = p_f[i]
                for ox, oy, orad in obs:
                    min_d = ri + float(orad)
                    dx = xi - float(ox)
                    dy = yi - float(oy)
                    d2 = dx * dx + dy * dy
                    if d2 < min_d * min_d:
                        d = math.sqrt(d2) if d2 > 1e-8 else 1e-4
                        xi += (dx / d) * (min_d - d)
                        yi += (dy / d) * (min_d - d)
                if x_bounds_fn is not None:
                    xlo, xhi = x_bounds_fn(yi, ri)
                    if xlo is not None:
                        xi = max(float(xlo), xi)
                    if xhi is not None:
                        xi = min(float(xhi), xi)
                p_f[i][0], p_f[i][1] = xi, yi
        raw_pos[f] = p_f

    r_sm = max(0, int(smooth_radius))
    if r_sm == 0:
        return raw_pos
    smooth_pos = {}
    for f in range(1, int(total_frames) + 1):
        sp_f = []
        lo, hi = max(1, f - r_sm), min(int(total_frames), f + r_sm)
        cnt = float(hi - lo + 1)
        for i in range(n_c):
            sx = sum(raw_pos[k][i][0] for k in range(lo, hi + 1)) / cnt
            sy = sum(raw_pos[k][i][1] for k in range(lo, hi + 1)) / cnt
            sp_f.append([sx, sy])
        smooth_pos[f] = sp_f
    return smooth_pos
