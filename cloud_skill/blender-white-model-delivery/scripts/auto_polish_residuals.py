#!/usr/bin/env python3
"""
auto_polish_residuals.py -- V12.12 0-Token Deterministic Post-Audit Residual Polisher.

Run inside Blender when `audit_blend_redlines.py --step 1 --strict` fails with a small number
of residual errors (e.g. 1..40), BEFORE burning another full LLM rework round!
Fixes 4 proven mechanical failure classes without touching declared `contacts.json` hands:
  1. Acute elbow self-clip (`前臂.<S> <-> 上臂.<S>`): spherical radial clamp `|wrist - sh| >= 0.44 * scale`.
  2. Frozen character spans (`动作僵死-静帧超标`): C1 `sin^2` subtle alive breathing on `头`/`躯干`/wrists.
  3. Wrist/elbow velocity twitches (`流畅度-防抽搐` `.wL/.wR/.eL/.eR`): local shot-clamped Gaussian smoothing.
  4. Residual non-contact arm clips (`上臂/前臂/肘球/腕球/手掌`): shrunk non-adjacent BVHTree relief sweep.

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
        part = str(cs.get("part") or cs.get("src_mesh") or cs.get("bone") or "")
        side = str(cs.get("side") or "")
        if not side:
            if ".L" in part:
                side = "L"
            elif ".R" in part:
                side = "R"
        if act and side in ("L", "R"):
            locked.add((act, side))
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


def run_polish(audit_path: Path, contacts_path: Path | None) -> int:
    ar = json.loads(audit_path.read_text(encoding="utf-8"))
    errors = ar.get("errors") or []
    if not errors:
        print("[auto_polish] Already 0 errors.")
        return 0
    contacts = json.loads(contacts_path.read_text(encoding="utf-8")) if (contacts_path and contacts_path.is_file()) else []
    locked = _locked_contact_arms(contacts)

    sc = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    f_end = int(sc.frame_end)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    cams = [o for o in bpy.data.objects if o.type == "CAMERA"]
    am = {o.name.replace("_骨架", ""): o for o in arms}
    cuts = sorted({1} | {int(m.frame) for m in sc.timeline_markers if 1 <= int(m.frame) <= f_end})
    touched = 0

    # Parse error lines
    acute_elbows: dict[tuple[str, str], list[int]] = {}
    arm_clips: dict[tuple[str, str], list[int]] = {}
    twitches: dict[tuple[str, str], list[int]] = {}
    frozen_spans: dict[str, list[int]] = {}

    re_clip = re.compile(r"\[红线1-网格穿模\]\s+'([^']+)'\s*<->\s*'([^']+)'[^:]*:\s*([0-9,\-\s]+)")
    re_tw = re.compile(r"\[流畅度-防抽搐\]\s+'([^']+)\.(wL|wR|eL|eR)'[^:]*:\s*([0-9,\-\s]+)")
    re_frz = re.compile(r"\[动作僵死-静帧超标\][^\']*'([^']+)'[^:]*:\s*([0-9,\-\s]+)")

    for err in errors:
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
            for nm in (n1, n2):
                for pfx in am:
                    if nm.startswith(pfx + "_"):
                        part = nm[len(pfx) + 1:]
                        for side in ("L", "R"):
                            if part in (f"上臂.{side}", f"前臂.{side}", f"肘球.{side}", f"腕球.{side}", f"手掌.{side}"):
                                arm_clips.setdefault((pfx, side), []).extend(fs)
            continue
        m = re_tw.search(err)
        if m:
            twitches.setdefault((m.group(1), m.group(2)), []).extend(_parse_frames(m.group(3)))
            continue
        m = re_frz.search(err)
        if m:
            frozen_spans.setdefault(m.group(1), []).extend(_parse_frames(m.group(2)))

    # 1. Acute elbow self-clips -> smooth spherical radial clamp >= 0.44 * scale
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

    # 3. Mild non-contact arm clip relief (only <= 10 frames per limb, never touches locked contact arms!)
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
            # Small C1 sin^2 offset sweep preserving original motion feel!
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
                    delta = (out_v * do + fwd_v * df + Vector((0, 0, dz))) * (scale * env)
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
                # Restore original cleanly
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

    if touched > 0:
        bk.lock_shot_interpolation(list(arms) + cams, cut_frames=cuts)
        bpy.ops.wm.save_mainfile()
        print(f"AUTO_POLISH_APPLIED changes={touched}", flush=True)
    else:
        print("AUTO_POLISH_NOOP", flush=True)
    return 0


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="V12.12 0-token residual redline polisher")
    ap.add_argument("--audit-json", required=True)
    ap.add_argument("--contacts-json", default="")
    a = ap.parse_args(argv)
    return run_polish(Path(a.audit_json), Path(a.contacts_json) if a.contacts_json else None)


if __name__ == "__main__":
    raise SystemExit(main())
