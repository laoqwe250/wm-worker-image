#!/usr/bin/env python3
"""
auto_polish_residuals.py -- V12.13 0-Token Deterministic Post-Audit Residual Polisher.

Run inside Blender when `audit_blend_redlines.py --step 1 --strict` fails with a small number
of residual errors (e.g. 1..40), BEFORE burning another full LLM rework round!
Fixes 7 proven mechanical failure classes without touching declared `contacts.json` hands:
  1. Acute elbow self-clip (`前臂.<S> <-> 上臂.<S>`): spherical radial clamp `|wrist - sh| >= 0.44 * scale`.
  2. Frozen character spans (`动作僵死-静帧超标`): C1 `sin^2` subtle alive breathing on `头`/`躯干`/wrists.
  3. Mild non-contact arm clips (`上臂/前臂/肘球/腕球/手掌`): shrunk non-adjacent BVHTree relief sweep.
  4. Wrist/elbow velocity twitches (`.wL/.wR/.eL/.eR`): local shot-clamped Gaussian smoothing.
  5. Mild foot/lower-leg floor penetration (`-0.06m <= min_z < 0`): lift `CTRL_脚_IK` / `arm.location.z` (+4mm cushion).
  6. Mild foot/calf/ankle <-> `ENV_` floor-slab or small ground-prop clip (<=18f): slab Z-lift or smooth C1 step-over/around.
  7. Fast aerial flip `head_boundary_snap`: unwrapped shot-clamped angular smoothing until `|d(head_rel)| <= 0.145m/f`.

Usage:
  blender -b --factory-startup -y scene.blend -P auto_polish_residuals.py -- \
      --audit-json audit_report.json [--contacts-json contacts.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

import bpy
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import blender_kit as bk  # noqa: E402


def _parse_frames(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            if a.strip().isdigit() and b.strip().isdigit():
                out.extend(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.append(int(part))
    return sorted(set(out))


def _set_ctrl_w(arm_o, bn: str, wpt: Vector, f: int) -> None:
    pb = arm_o.pose.bones.get(bn)
    if pb is None:
        return
    bpy.context.scene.frame_set(int(f))
    p_a = arm_o.matrix_world.inverted() @ wpt
    pb.location = pb.bone.matrix_local.inverted() @ p_a
    pb.scale = (1.0, 1.0, 1.0)
    pb.keyframe_insert(data_path="location", frame=int(f))


def _get_ctrl_w(arm_o, bn: str, f: int) -> Vector | None:
    pb = arm_o.pose.bones.get(bn)
    if pb is None:
        return None
    bpy.context.scene.frame_set(int(f))
    return (arm_o.matrix_world @ pb.head).copy()


def _mesh_z_bounds(obj, deps) -> tuple[float, float]:
    ev = obj.evaluated_get(deps)
    me = ev.to_mesh()
    if not me or len(me.vertices) == 0:
        if me:
            ev.to_mesh_clear()
        return (0.0, 0.0)
    mw = ev.matrix_world
    zs = [(mw @ v.co).z for v in me.vertices]
    ev.to_mesh_clear()
    return (min(zs), max(zs))


def _obj_world_aabb(obj) -> tuple[Vector, Vector]:
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def _leg_ik_active(arm_o, side: str) -> bool:
    pb_calf = arm_o.pose.bones.get(f"小腿.{side}")
    if pb_calf is None or f"CTRL_脚_IK.{side}" not in arm_o.pose.bones:
        return False
    con = pb_calf.constraints.get(f"IK_脚.{side}")
    return bool(con is not None and float(getattr(con, "influence", 0.0)) > 0.5)


def _shot_bounds_for(frame: int, cuts: list[int], f_end: int) -> tuple[int, int]:
    lo = 1
    hi = f_end
    for i, c in enumerate(cuts):
        if c <= frame:
            lo = c
            hi = (cuts[i + 1] - 1) if (i + 1 < len(cuts)) else f_end
    return lo, hi


def _bvh_shrink(o, deps, inset: float = 0.0025):
    ev = o.evaluated_get(deps)
    me = ev.to_mesh()
    if not me or len(me.polygons) == 0:
        if me:
            ev.to_mesh_clear()
        return None
    me.transform(ev.matrix_world)
    verts = [Vector(v.co) for v in me.vertices]
    ctr = sum(verts, Vector()) / len(verts)
    nv = []
    for v in verts:
        d = v - ctr
        L = d.length
        nv.append((ctr + d * max(0.0, (L - inset) / L))[:] if L > 1e-4 else v[:])
    t = BVHTree.FromPolygons(nv, [p.vertices[:] for p in me.polygons], all_triangles=False)
    ev.to_mesh_clear()
    return t


def _locked_contact_arms(contacts_spec) -> set[tuple[str, str]]:
    locked = set()
    for cs in (contacts_spec or []):
        if not isinstance(cs, dict):
            continue
        act = str(cs.get("actor") or cs.get("src_actor") or "")
        parts = cs.get("parts") or ([cs.get("part")] if cs.get("part") else [])
        side = str(cs.get("side") or "")
        if act and side in ("L", "R"):
            locked.add((act, side))
        for pt in parts:
            ps = str(pt or "")
            if act and ".L" in ps:
                locked.add((act, "L"))
            elif act and ".R" in ps:
                locked.add((act, "R"))
    return locked


def _group_contiguous(frames: list[int], max_gap: int = 4) -> list[tuple[int, int]]:
    if not frames:
        return []
    fs = sorted(set(frames))
    spans = [[fs[0], fs[0]]]
    for f in fs[1:]:
        if f - spans[-1][1] <= max_gap:
            spans[-1][1] = f
        else:
            spans.append([f, f])
    return [(a, b) for a, b in spans]


def _smooth_env(f: int, w0: int, fa: int, fb: int, w1: int, slo: int, shi: int) -> float:
    """C1 smoothstep plateau: 0 at interior boundaries w0/w1, 1 across [fa..fb] and at cut boundaries."""
    def _ss(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)
    r_in = _ss((f - w0) / float(max(1, fa - w0))) if (w0 > slo and f < fa) else 1.0
    r_out = _ss((w1 - f) / float(max(1, w1 - fb))) if (w1 < shi and f > fb) else 1.0
    return r_in * r_out


def _smooth_euler_window(obj_or_pb, data_path: str, w0: int, w1: int, passes: int = 2) -> None:
    sc = bpy.context.scene
    if w1 - w0 < 4:
        return
    if getattr(obj_or_pb, "rotation_mode", "XYZ") == "QUATERNION":
        quats = {}
        for f in range(w0, w1 + 1):
            sc.frame_set(f)
            quats[f] = obj_or_pb.rotation_quaternion.copy()
        for _ in range(passes):
            nxt = {w0: quats[w0].copy(), w1: quats[w1].copy()}
            for f in range(w0 + 1, w1):
                q_mid = quats[f - 1].slerp(quats[f + 1], 0.5)
                nxt[f] = quats[f].slerp(q_mid, 0.5)
            quats = nxt
        for f in range(w0 + 1, w1):
            obj_or_pb.rotation_quaternion = quats[f]
            obj_or_pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
        return
    euls = {}
    prev = None
    for f in range(w0, w1 + 1):
        sc.frame_set(f)
        e = obj_or_pb.rotation_euler.copy()
        if prev is not None:
            e.make_compatible(prev)
        euls[f] = e
        prev = e.copy()
    for _ in range(passes):
        nxt = {w0: euls[w0].copy(), w1: euls[w1].copy()}
        for f in range(w0 + 1, w1):
            a, b, c = euls[f - 1], euls[f], euls[f + 1]
            nxt[f] = Euler((
                0.25 * a.x + 0.50 * b.x + 0.25 * c.x,
                0.25 * a.y + 0.50 * b.y + 0.25 * c.y,
                0.25 * a.z + 0.50 * b.z + 0.25 * c.z,
            ), b.order)
        euls = nxt
    for f in range(w0 + 1, w1):
        obj_or_pb.rotation_euler = euls[f]
        obj_or_pb.keyframe_insert(data_path=data_path, frame=f)


def run_polish(
    audit_path: Path,
    contacts_path: Path | None,
    mode: str = "full",
    max_floor_pen_cm: float = 6.5,
) -> int:
    ar = json.loads(audit_path.read_text(encoding="utf-8"))
    errors = ar.get("errors") or []
    if not errors:
        print("[auto_polish] Already 0 errors.")
        return 0
    micro_only = str(mode or "full").strip().lower() == "micro-floor"
    max_pen_m = max(0.001, float(max_floor_pen_cm) * 0.01)
    if micro_only:
        max_pen_m = min(max_pen_m, 0.025)  # hard safety cap: micro-floor NEVER hides real sunk rigs!
    contacts = json.loads(contacts_path.read_text(encoding="utf-8")) if (contacts_path and contacts_path.is_file()) else []
    locked = _locked_contact_arms(contacts)

    sc = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    f_start = int(sc.frame_start)
    f_end = int(sc.frame_end)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    am = {o.name.replace("_骨架", ""): o for o in arms}
    cuts = sorted({1} | {int(m.frame) for m in sc.timeline_markers if 1 <= int(m.frame) <= f_end})
    touched = 0

    # Parse error lines
    acute_elbows: dict[tuple[str, str], list[int]] = {}
    arm_clips: dict[tuple[str, str], list[int]] = {}
    foot_env_clips: dict[tuple[str, str, str], list[int]] = {}
    twitches: dict[tuple[str, str], list[int]] = {}
    head_snaps: dict[str, list[int]] = {}
    frozen_spans: dict[str, list[int]] = {}
    floor_pens: list[tuple[str, float]] = []

    re_clip = re.compile(r"\[红线1-网格穿模\]\s+'([^']+)'\s*<->\s*'([^']+)'[^:]*:\s*([0-9,\-\s]+)")
    re_floor = re.compile(r"\[红线1-陷地穿模\]\s+'([^']+)'[^m]*min_z=([\-0-9.]+)m")
    re_tw = re.compile(r"\[流畅度-防抽搐\]\s+'([^']+)\.(wL|wR|eL|eR)'[^:]*:\s*([0-9,\-\s]+)")
    re_hsnap = re.compile(r"\[流畅度-防抽搐\]\s+'([^']+)\.head_boundary_snap'[^:]*:\s*([0-9,\-\s]+)")
    re_frz = re.compile(r"\[动作僵死-静帧超标\][^']*'([^']+)'[^:]*:\s*([0-9,\-\s]+)")

    for err in errors:
        m = re_floor.search(err)
        if m:
            floor_pens.append((m.group(1), float(m.group(2))))
            continue
        m = re_clip.search(err)
        if m:
            n1, n2, fspec = m.group(1), m.group(2), m.group(3)
            fs = _parse_frames(fspec)
            for pfx in am:
                if n1.startswith(pfx + "_") and n2.startswith(pfx + "_"):
                    for side in ("L", "R"):
                        pair = {n1[len(pfx) + 1:], n2[len(pfx) + 1:]}
                        if pair == {f"前臂.{side}", f"上臂.{side}"} or pair == {f"手掌.{side}", f"上臂.{side}"}:
                            acute_elbows.setdefault((pfx, side), []).extend(fs)
            for nm, other in ((n1, n2), (n2, n1)):
                for pfx in am:
                    if nm.startswith(pfx + "_"):
                        part = nm[len(pfx) + 1:]
                        for side in ("L", "R"):
                            if part in (f"上臂.{side}", f"前臂.{side}", f"肘球.{side}", f"腕球.{side}", f"手掌.{side}"):
                                arm_clips.setdefault((pfx, side), []).extend(fs)
                            elif other.startswith("ENV_") and part in (f"脚.{side}", f"踝球.{side}", f"小腿.{side}"):
                                foot_env_clips.setdefault((pfx, side, other), []).extend(fs)
            continue
        m = re_hsnap.search(err)
        if m:
            head_snaps.setdefault(m.group(1), []).extend(_parse_frames(m.group(2)))
            continue
        m = re_tw.search(err)
        if m:
            twitches.setdefault((m.group(1), m.group(2)), []).extend(_parse_frames(m.group(3)))
            continue
        m = re_frz.search(err)
        if m:
            frozen_spans.setdefault(m.group(1), []).extend(_parse_frames(m.group(2)))

    # 1. Acute elbow self-clips -> smooth spherical radial clamp >= 0.44 * scale
    if micro_only:
        acute_elbows.clear()
        arm_clips.clear()
        foot_env_clips.clear()
        twitches.clear()
        head_snaps.clear()
        frozen_spans.clear()
    for (pfx, side), fs in acute_elbows.items():
        if (pfx, side) in locked or pfx not in am:
            continue
        arm = am[pfx]
        scale = float(arm.scale.z or 1.0)
        min_r = 0.44 * scale
        for fa, fb in _group_contiguous(fs, max_gap=4):
            slo, shi = _shot_bounds_for(fa, cuts, f_end)
            w0, w1 = max(slo, fa - 4), min(shi, fb + 4)
            for f in range(w0, w1 + 1):
                sc.frame_set(f)
                sh = arm.matrix_world @ arm.pose.bones[f"上臂.{side}"].head
                gw = _get_ctrl_w(arm, f"CTRL_手_IK.{side}", f)
                if gw is None:
                    continue
                dv = gw - sh
                if 1e-4 < dv.length < min_r:
                    _set_ctrl_w(arm, f"CTRL_手_IK.{side}", sh + dv.normalized() * min_r, f)
                    touched += 1
                ep = _get_ctrl_w(arm, f"CTRL_肘_Pole.{side}", f)
                if ep is not None:
                    ev = ep - sh
                    if 1e-4 < ev.length < min_r:
                        _set_ctrl_w(arm, f"CTRL_肘_Pole.{side}", sh + ev.normalized() * min_r, f)
            print(f"[auto_polish] acute_elbow fixed: {pfx}.{side} F{w0}-{w1} (min_r={min_r:.3f}m)", flush=True)

    # 2. Frozen character spans -> subtle C1 sin^2 breathing inside shot bounds
    for pfx, fs in frozen_spans.items():
        if pfx not in am or not fs:
            continue
        arm = am[pfx]
        pbs = arm.pose.bones
        for fa, fb in _group_contiguous(fs, max_gap=6):
            slo, shi = _shot_bounds_for(fa, cuts, f_end)
            w0 = max(slo, fa - 24)
            w1 = min(shi, fb + 8)
            span = max(8, w1 - w0)
            orig_h, orig_t, orig_wl, orig_wr = {}, {}, {}, {}
            pb_h = pbs.get("头")
            pb_t = pbs.get("躯干")
            for f in range(w0, w1 + 1):
                sc.frame_set(f)
                if pb_h:
                    orig_h[f] = pb_h.rotation_euler.copy() if pb_h.rotation_mode != "QUATERNION" else pb_h.rotation_quaternion.copy()
                if pb_t:
                    orig_t[f] = pb_t.rotation_euler.copy() if pb_t.rotation_mode != "QUATERNION" else pb_t.rotation_quaternion.copy()
                if (pfx, "L") not in locked:
                    orig_wl[f] = _get_ctrl_w(arm, "CTRL_手_IK.L", f)
                if (pfx, "R") not in locked:
                    orig_wr[f] = _get_ctrl_w(arm, "CTRL_手_IK.R", f)
            for f in range(w0, w1 + 1):
                sc.frame_set(f)
                u = (f - w0) / float(span)
                env = math.sin(math.pi * u) ** 2
                s1 = math.sin(2.0 * math.pi * (f - w0) / 20.0)
                s2 = math.sin(2.0 * math.pi * (f - w0) / 26.0)
                if pb_h:
                    if pb_h.rotation_mode != "QUATERNION":
                        e = orig_h[f].copy(); e.x += 0.05 * env * s1; e.y += 0.08 * env * s2
                        pb_h.rotation_euler = e; pb_h.keyframe_insert(data_path="rotation_euler", frame=f)
                    else:
                        pb_h.rotation_quaternion = orig_h[f].copy() @ Euler((0.05 * env * s1, 0.08 * env * s2, 0.0)).to_quaternion()
                        pb_h.keyframe_insert(data_path="rotation_quaternion", frame=f)
                if pb_t:
                    if pb_t.rotation_mode != "QUATERNION":
                        et = orig_t[f].copy(); et.x += 0.028 * env * s1
                        pb_t.rotation_euler = et; pb_t.keyframe_insert(data_path="rotation_euler", frame=f)
                    else:
                        pb_t.rotation_quaternion = orig_t[f].copy() @ Euler((0.028 * env * s1, 0.0, 0.0)).to_quaternion()
                        pb_t.keyframe_insert(data_path="rotation_quaternion", frame=f)
                if f in orig_wl and orig_wl[f] is not None:
                    _set_ctrl_w(arm, "CTRL_手_IK.L", orig_wl[f] + Vector((0.0, 0.0, 0.020 * env * s1)), f)
                if f in orig_wr and orig_wr[f] is not None:
                    _set_ctrl_w(arm, "CTRL_手_IK.R", orig_wr[f] + Vector((0.0, 0.0, -0.020 * env * s2)), f)
            touched += 1
            print(f"[auto_polish] frozen_breath applied: {pfx} F{w0}-{w1}", flush=True)

    # 3. Mild non-contact arm clip relief (only <= 12 frames per limb, never touches locked contact arms!)
    for (pfx, side), fs in sorted(arm_clips.items(), key=lambda kv: len(kv[1])):
        if (pfx, side) in locked or pfx not in am:
            continue
        if (pfx, side) in acute_elbows and set(fs).issubset(set(acute_elbows[(pfx, side)])):
            continue
        if len(set(fs)) > 12:
            continue
        arm = am[pfx]
        scale = float(arm.scale.z or 1.0)
        arm_part_names = {f"{pfx}_{p}.{side}" for p in ("上臂", "前臂", "肘球", "腕球", "手掌")}
        arm_objs_m = [bpy.data.objects[n] for n in arm_part_names if n in bpy.data.objects]
        obs_other = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and not o.name.startswith(pfx + "_") and not any(k in o.name for k in ("地面", "地板", "天花"))]
        obs_self = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render and o.name.startswith(pfx + "_") and o.name not in arm_part_names and f"肩球.{side}" not in o.name]
        for fa, fb in _group_contiguous(fs, max_gap=4):
            slo, shi = _shot_bounds_for(fa, cuts, f_end)
            w0, w1 = max(slo, fa - 5), min(shi, fb + 5)
            orig_w = {f: _get_ctrl_w(arm, f"CTRL_手_IK.{side}", f) for f in range(w0, w1 + 1)}
            orig_e = {f: _get_ctrl_w(arm, f"CTRL_肘_Pole.{side}", f) for f in range(w0, w1 + 1)}
            if any(v is None for v in orig_w.values()):
                continue
            sc.frame_set((fa + fb) // 2)
            ctr_a = arm.matrix_world @ arm.pose.bones[f"上臂.{side}"].head
            near_other = []
            for o in obs_other:
                oc = o.matrix_world @ (sum((Vector(c) for c in o.bound_box), Vector()) / 8.0)
                rad = max((o.matrix_world @ Vector(c) - oc).length for c in o.bound_box)
                if (oc - ctr_a).length < rad + 1.0 * scale:
                    near_other.append(o)
            found = False
            for (do, df, dz) in (
                (0.08, 0.0, 0.06), (0.12, 0.0, 0.08), (0.0, 0.10, 0.06),
                (0.0, -0.10, 0.06), (-0.08, 0.08, 0.08), (0.14, 0.08, 0.04),
                (0.14, -0.08, 0.04), (0.0, 0.0, 0.14), (0.10, 0.0, -0.08),
            ):
                for f in range(w0, w1 + 1):
                    sc.frame_set(f)
                    u = (f - w0) / float(max(1, w1 - w0))
                    env = math.sin(math.pi * u) ** 2 if (w0 > slo and w1 < shi) else 1.0
                    sh_s = arm.matrix_world @ arm.pose.bones[f"上臂.{side}"].head
                    opp = "R" if side == "L" else "L"
                    sh_o = arm.matrix_world @ arm.pose.bones[f"上臂.{opp}"].head
                    out_v = (sh_s - sh_o).normalized()
                    fwd_v = Vector((0, 0, 1)).cross(out_v).normalized()
                    if side == "L":
                        fwd_v = -fwd_v
                    u_e = _smooth_env(f, w0, fa, fb, w1, slo, shi)
                    delta = (out_v * do + fwd_v * df + Vector((0, 0, dz))) * (scale * u_e)
                    _set_ctrl_w(arm, f"CTRL_手_IK.{side}", orig_w[f] + delta, f)
                    if orig_e.get(f) is not None:
                        _set_ctrl_w(arm, f"CTRL_肘_Pole.{side}", orig_e[f] + delta * 0.65, f)
                hit = False
                for f in range(fa, fb + 1):
                    sc.frame_set(f); deps.update()
                    ba = {o.name: _bvh_shrink(o, deps, 0.002) for o in arm_objs_m}
                    for ob in near_other + obs_self:
                        tb = _bvh_shrink(ob, deps, 0.002)
                        if tb is None:
                            continue
                        for na, ta in ba.items():
                            if na.endswith(f"上臂.{side}") and any(k in ob.name for k in ("躯干", "胸", "衣")):
                                continue
                            if ta and ta.overlap(tb):
                                hit = True; break
                        if hit: break
                    if hit: break
                if not hit:
                    found = True
                    touched += 1
                    print(f"[auto_polish] arm_clip cleared: {pfx}.{side} F{w0}-{w1} delta=({do},{df},{dz})", flush=True)
                    break
            if not found:
                for f in range(w0, w1 + 1):
                    _set_ctrl_w(arm, f"CTRL_手_IK.{side}", orig_w[f], f)
                    if orig_e.get(f) is not None:
                        _set_ctrl_w(arm, f"CTRL_肘_Pole.{side}", orig_e[f], f)

    # 4. Local Gaussian smoothing on wrist/elbow velocity twitches (never crosses cut frames!)
    for (pfx, ch), fs in twitches.items():
        if pfx not in am:
            continue
        side = ch[-1]
        if (pfx, side) in locked:
            continue
        bn = f"CTRL_手_IK.{side}" if ch.startswith("w") else f"CTRL_肘_Pole.{side}"
        arm = am[pfx]
        for fa, fb in _group_contiguous(fs, max_gap=3):
            slo, shi = _shot_bounds_for(fa, cuts, f_end)
            w0, w1 = max(slo, fa - 3), min(shi, fb + 3)
            if w1 - w0 < 4:
                continue
            pts = {f: _get_ctrl_w(arm, bn, f) for f in range(w0, w1 + 1)}
            if any(v is None for v in pts.values()):
                continue
            for f in range(w0 + 1, w1):
                sm_p = pts[f - 1] * 0.25 + pts[f] * 0.50 + pts[f + 1] * 0.25
                _set_ctrl_w(arm, bn, sm_p, f)
            touched += 1
            print(f"[auto_polish] twitch smoothed: {pfx}.{ch} F{w0 + 1}-{w1 - 1}", flush=True)

    # 5. V12.13 / V12.15: Mild foot/lower-leg floor penetration -> C1 feathered Z lift
    # In `micro-floor` mode: STRICTLY foot/ankle meshes (脚/踝球) dipping <= max_floor_pen_cm (default 2.0cm).
    # Zero touch to arms, hands, head, spine, props, or XY trajectory — visually indistinguishable!
    _MICRO_FOOT_PARTS = ("脚.L", "脚.R", "踝球.L", "踝球.R")
    for mesh_name, reported_min_z in floor_pens:
        if reported_min_z < -max_pen_m or mesh_name not in bpy.data.objects:
            continue
        m_obj = bpy.data.objects[mesh_name]
        owner = None
        side = ""
        part_name = ""
        for pfx, arm in am.items():
            if mesh_name.startswith(pfx + "_"):
                owner = (pfx, arm)
                part_name = mesh_name[len(pfx) + 1:]
                if mesh_name.endswith(".L"):
                    side = "L"
                elif mesh_name.endswith(".R"):
                    side = "R"
                break
        if owner is None:
            continue
        if micro_only and part_name not in _MICRO_FOOT_PARTS:
            continue
        pfx, arm = owner
        use_ik = bool(side in ("L", "R") and _leg_ik_active(arm, side))
        cushion_m = 0.003 if micro_only else 0.005
        # Scan first to gather exact per-frame dips & bail cleanly if real depth exceeds max_pen_m
        raw_lifts: dict[int, float] = {}
        too_deep = False
        for f in range(f_start, f_end + 1):
            sc.frame_set(f); deps.update()
            if m_obj.hide_render:
                continue
            mz, _ = _mesh_z_bounds(m_obj, deps)
            if mz < -(max_pen_m + 0.001):
                if micro_only:
                    too_deep = True
                    break
                continue
            if mz < (0.0005 if micro_only else 0.002):
                raw_lifts[f] = max(0.0, cushion_m - mz)
        if too_deep or not raw_lifts:
            continue
        # Smooth C1 ±2 frame feather within same shot so micro Z-lifts never create velocity spikes
        plan_lifts: dict[int, float] = dict(raw_lifts)
        if micro_only:
            for f, lv in raw_lifts.items():
                slo, shi = _shot_bounds_for(f, cuts, f_end)
                for df, wt in ((-2, 0.30), (-1, 0.72), (1, 0.72), (2, 0.30)):
                    nf = f + df
                    if slo <= nf <= shi:
                        cand = lv * wt
                        if cand > plan_lifts.get(nf, 0.0):
                            plan_lifts[nf] = cand
        lifted_f = 0
        for f in sorted(plan_lifts.keys()):
            lift = plan_lifts[f]
            if lift <= 1e-4:
                continue
            sc.frame_set(f); deps.update()
            if m_obj.hide_render:
                continue
            if use_ik:
                fp = _get_ctrl_w(arm, f"CTRL_脚_IK.{side}", f)
                if fp is not None:
                    _set_ctrl_w(arm, f"CTRL_脚_IK.{side}", fp + Vector((0.0, 0.0, lift)), f)
                    deps.update()
                    mz2, _ = _mesh_z_bounds(m_obj, deps)
                    if mz2 < 0.001 and f in raw_lifts:
                        arm.location.z += (cushion_m - mz2)
                        arm.keyframe_insert(data_path="location", frame=f)
            else:
                arm.location.z += lift
                arm.keyframe_insert(data_path="location", frame=f)
            lifted_f += 1
        if lifted_f > 0:
            touched += 1
            tag = "micro_floor_pin" if micro_only else "floor_pen"
            print(
                f"[auto_polish] {tag} lifted: {mesh_name} ({len(raw_lifts)} dip f / {lifted_f} feathered f, "
                f"reported min_z={reported_min_z:.4f}m, ik={use_ik})",
                flush=True,
            )

    # 6. V12.13: Mild foot/calf/ankle <-> ENV_ floor-slab or small ground-prop clip (<= 24 frames)
    for (pfx, side, env_name), fs in sorted(foot_env_clips.items(), key=lambda kv: len(kv[1])):
        if pfx not in am or env_name not in bpy.data.objects:
            continue
        uniq_fs = sorted(set(fs))
        if len(uniq_fs) > 24:
            continue
        arm = am[pfx]
        env_o = bpy.data.objects[env_name]
        mn, mx = _obj_world_aabb(env_o)
        ext_xy = max(mx.x - mn.x, mx.y - mn.y)
        is_slab = (ext_xy > 2.0 and mx.z <= 0.08)
        leg_objs = [bpy.data.objects[n] for n in (f"{pfx}_脚.{side}", f"{pfx}_踝球.{side}", f"{pfx}_小腿.{side}") if n in bpy.data.objects]
        if not leg_objs:
            continue
        use_ik = _leg_ik_active(arm, side)
        if is_slab:
            lifted = 0
            for fa, fb in _group_contiguous(uniq_fs, max_gap=4):
                slo, shi = _shot_bounds_for(fa, cuts, f_end)
                for f in range(max(slo, fa - 1), min(shi, fb + 1) + 1):
                    sc.frame_set(f); deps.update()
                    mz = min(_mesh_z_bounds(lo, deps)[0] for lo in leg_objs)
                    need = (mx.z + 0.006) - mz
                    if 0.0 < need <= 0.065:
                        if use_ik:
                            fp = _get_ctrl_w(arm, f"CTRL_脚_IK.{side}", f)
                            if fp is not None:
                                _set_ctrl_w(arm, f"CTRL_脚_IK.{side}", fp + Vector((0.0, 0.0, need)), f)
                                deps.update()
                                if min(_mesh_z_bounds(lo, deps)[0] for lo in leg_objs) < mx.z + 0.002:
                                    arm.location.z += need
                                    arm.keyframe_insert(data_path="location", frame=f)
                        else:
                            arm.location.z += need
                            arm.keyframe_insert(data_path="location", frame=f)
                        lifted += 1
            if lifted > 0:
                touched += 1
                print(f"[auto_polish] foot_slab lifted: {pfx}.{side} above {env_name} (z={mx.z:.3f}m, {lifted}f)", flush=True)
        else:
            # Small ground prop (e.g. bag/stone/box): smooth C1 step-over on foot IK, fallback gentle root XY sidestep
            for fa, fb in _group_contiguous(uniq_fs, max_gap=4):
                slo, shi = _shot_bounds_for(fa, cuts, f_end)
                w0, w1 = max(slo, fa - 5), min(shi, fb + 5)
                cleared = False
                if use_ik:
                    orig_f = {f: _get_ctrl_w(arm, f"CTRL_脚_IK.{side}", f) for f in range(w0, w1 + 1)}
                    if all(v is not None for v in orig_f.values()):
                        for dv in (
                            Vector((0.0, 0.0, 0.08)), Vector((0.0, 0.0, 0.14)), Vector((0.0, 0.0, 0.20)),
                            Vector((0.12, 0.0, 0.06)), Vector((-0.12, 0.0, 0.06)),
                            Vector((0.0, 0.12, 0.06)), Vector((0.0, -0.12, 0.06)),
                            Vector((0.16, 0.0, 0.12)), Vector((-0.16, 0.0, 0.12)),
                        ):
                            for f in range(w0, w1 + 1):
                                env_w = _smooth_env(f, w0, fa, fb, w1, slo, shi)
                                _set_ctrl_w(arm, f"CTRL_脚_IK.{side}", orig_f[f] + dv * env_w, f)
                            hit = False
                            for f in range(fa, fb + 1):
                                sc.frame_set(f); deps.update()
                                te = _bvh_shrink(env_o, deps, 0.002)
                                if te is None:
                                    continue
                                for lo in leg_objs:
                                    tl = _bvh_shrink(lo, deps, 0.002)
                                    if tl and tl.overlap(te):
                                        hit = True; break
                                if hit: break
                            if not hit:
                                cleared = True
                                touched += 1
                                print(f"[auto_polish] foot_prop step-over: {pfx}.{side} vs {env_name} F{w0}-{w1} dv={tuple(round(x,2) for x in dv)}", flush=True)
                                break
                        if not cleared:
                            for f in range(w0, w1 + 1):
                                _set_ctrl_w(arm, f"CTRL_脚_IK.{side}", orig_f[f], f)
                if not cleared and len(range(fa, fb + 1)) <= 10:
                    # Gentle C1 lateral root sidestep (checks ALL nearby ENV_ so we never push into a wall!)
                    w0_s, w1_s = max(slo, fa - 6), min(shi, fb + 6)
                    orig_loc = {}
                    for f in range(w0_s, w1_s + 1):
                        sc.frame_set(f)
                        orig_loc[f] = arm.location.copy()
                    sc.frame_set((fa + fb) // 2)
                    all_env = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("ENV_") and not o.hide_render and not any(k in o.name for k in ("地面", "地板", "天花"))]
                    near_env = []
                    for o in all_env:
                        omn, omx = _obj_world_aabb(o)
                        if (0.5 * (omn + omx) - arm.location).length < (omx - omn).length + 1.2:
                            near_env.append(o)
                    both_legs = [
                        bpy.data.objects[n]
                        for s_x in ("L", "R")
                        for n in (f"{pfx}_脚.{s_x}", f"{pfx}_踝球.{s_x}", f"{pfx}_小腿.{s_x}")
                        if n in bpy.data.objects
                    ]
                    for dv in (
                        Vector((0.0, 0.14, 0.0)), Vector((0.0, -0.14, 0.0)),
                        Vector((0.14, 0.0, 0.0)), Vector((-0.14, 0.0, 0.0)),
                        Vector((0.0, 0.22, 0.0)), Vector((0.0, -0.22, 0.0)),
                        Vector((0.22, 0.0, 0.0)), Vector((-0.22, 0.0, 0.0)),
                    ):
                        for f in range(w0_s, w1_s + 1):
                            env_w = _smooth_env(f, w0_s, fa, fb, w1_s, slo, shi)
                            arm.location = orig_loc[f] + dv * env_w
                            arm.keyframe_insert(data_path="location", frame=f)
                        hit = False
                        for f in range(w0_s, w1_s + 1):
                            sc.frame_set(f); deps.update()
                            bls = [_bvh_shrink(lo, deps, 0.002) for lo in both_legs]
                            for eo in near_env:
                                te = _bvh_shrink(eo, deps, 0.002)
                                if te and any(tl and tl.overlap(te) for tl in bls):
                                    hit = True; break
                            if hit: break
                        if not hit:
                            cleared = True
                            touched += 1
                            print(f"[auto_polish] foot_prop sidestep: {pfx} vs {env_name} F{w0_s}-{w1_s} dv={tuple(round(x,2) for x in dv)}", flush=True)
                            break
                    if not cleared:
                        for f in range(w0_s, w1_s + 1):
                            arm.location = orig_loc[f]
                            arm.keyframe_insert(data_path="location", frame=f)

    # 7. V12.13: Fast aerial flip `head_boundary_snap` -> shot-clamped angular damping until <= 0.145 m/f
    for pfx, fs in head_snaps.items():
        if pfx not in am or not fs:
            continue
        arm = am[pfx]
        pbs = arm.pose.bones
        pb_head = pbs.get("头")
        if pb_head is None:
            continue
        rot_bones = [pbs[bn] for bn in ("髋", "腰", "躯干", "颈", "头") if bn in pbs]
        for fa, fb in _group_contiguous(fs, max_gap=4):
            slo, shi = _shot_bounds_for(fa, cuts, f_end)
            w0, w1 = max(slo, fa - 5), min(shi, fb + 5)
            if w1 - w0 < 4:
                continue
            def _max_hrel_step() -> float:
                prev_hr = None
                mx_s = 0.0
                for ff in range(w0, w1 + 1):
                    sc.frame_set(ff)
                    hr = (arm.matrix_world @ pb_head.tail) - arm.matrix_world.translation
                    if prev_hr is not None:
                        mx_s = max(mx_s, (hr - prev_hr).length)
                    prev_hr = hr
                return mx_s
            before_s = _max_hrel_step()
            for _it in range(24):
                if _max_hrel_step() <= 0.130:
                    break
                _smooth_euler_window(arm, "rotation_euler", w0, w1, passes=2)
                for rb in rot_bones:
                    _smooth_euler_window(rb, "rotation_euler", w0, w1, passes=2)
            after_s = _max_hrel_step()
            if after_s < before_s - 0.002:
                touched += 1
                print(f"[auto_polish] head_snap damped: {pfx} F{w0}-{w1} max_step {before_s:.3f} -> {after_s:.3f} m/f", flush=True)

    if touched > 0:
        bk.lock_shot_interpolation(list(arms) + cams, cut_frames=cuts)
        bpy.ops.wm.save_mainfile()
        print(f"AUTO_POLISH_APPLIED changes={touched}", flush=True)
    else:
        print("AUTO_POLISH_NOOP", flush=True)
    return 0


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="V12.15 0-token residual redline polisher (supports safe --mode micro-floor)")
    ap.add_argument("--audit-json", required=True)
    ap.add_argument("--contacts-json", default="")
    ap.add_argument("--mode", choices=["full", "micro-floor"], default="full", help="micro-floor: ONLY C1-lifts foot/ankle dips <= --max-floor-pen-cm (zero motion tampering)")
    ap.add_argument("--max-floor-pen-cm", type=float, default=-1.0, help="Max floor dip (cm) allowed to auto-lift (-1 = 2.0cm for micro-floor, 6.5cm for full)")
    a = ap.parse_args(argv)
    eff_cm = a.max_floor_pen_cm if a.max_floor_pen_cm > 0 else (2.0 if a.mode == "micro-floor" else 6.5)
    return run_polish(Path(a.audit_json), Path(a.contacts_json) if a.contacts_json else None, mode=a.mode, max_floor_pen_cm=eff_cm)


if __name__ == "__main__":
    raise SystemExit(main())
