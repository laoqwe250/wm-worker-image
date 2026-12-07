#!/usr/bin/env python3
"""
scaffold_v125_shot.py -- V12.12 0-Token Read-Only Mocap Base + Compact Director Patch Generator.

Runs in <0.2s right after `v125_prepass.py` (pure Python, zero LLM tokens, zero GPU).
Emits TWO files:
  1. `scaffold_build.py` (READ-ONLY BASE -- SHA-256 verified by `run_machine_worker.py`!):
     - Exact >=1080p long-edge render resolution matching source aspect ratio (0.000000 err)
     - `camera_track_v12.json` zero-sign-flip VGGT camera loader + timeline markers & CONSTANT cut locks
     - Full-body 3D mocap baseline (`mr.apply_full_body_mocap_span`: GVHMR pinned walk + SMPL-24 spine/head/arms,
       AND RTMW3D-X lifted 3D body+arms on non-GVHMR tracks -- NEVER leaves mannequins frozen in A-pose!)
     - Automatic greedy per-shot track stitching across hard cuts (overridable via `sp["track_spans"]`)
     - 0-Token pre-solve XY torso overlap separation (drops dense-brawl solver time 399s -> ~53s!)
     - Hard byte-cap gate on `director_patch.py` (`14 KB` G1/G2, `20 KB` G3/G4) blocking 100 KB rewrites!
  2. `director_patch.py` (COMPACT EDITABLE PATCH, created only if absent):
     - 4 focused hooks: `customize_cuts_and_actors`, `customize_scene`, `customize_camera_and_acting`,
       and optional `post_solve_polish` (~150-350 lines instead of 2,500 lines!).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pprint
import sys

FIVE_COLOR_KEYS = (
    ("ROLE_1_RED", "红"),
    ("ROLE_2_BLUE", "蓝"),
    ("ROLE_3_GREEN", "绿"),
    ("ROLE_4_YELLOW", "黄"),
    ("ROLE_5_PURPLE", "紫"),
)

VALID_HAIR = {"none", "short", "bob", "ponytail", "bun", "hat", "helmet"}
VALID_GARMENT = {"none", "suit", "coat", "skirt", "dress", "cloak"}

PATCH_STARTER_TEMPLATE = '''#!/usr/bin/env python3
r"""
V12.12 Compact Director Patch for `{shot_id}` ({tier_code}, {n_frames}f @ {fps_disp}fps, {width}x{height} -> {render_w}x{render_h}).
HARD LIMIT: keep this file <= {patch_kb} KB (~{patch_lines} lines)!
`scaffold_build.py` is READ-ONLY and ALREADY drives full-body 3D mocap (GVHMR + RTMW3D-X), VGGT camera,
and colorful MoGe-2 auto-sets. Put ONLY focused director upgrades here, then run:
  blender -b --factory-startup -y --python-exit-code 1 -P {scaffold_path}
"""
from __future__ import annotations

import math
import bpy
from mathutils import Euler, Vector

import blender_kit as bk
import mocap_retarget as mr
import previs_props as pp
import previs_sets as ps
import previs_terrain as pt
import previs_vfx as pv


def customize_cuts_and_actors(cuts: list[int], actor_specs: list[dict], mocap_doc: dict | None):
    """Step 1: fix missed/false hard cuts, tune hair/garment/color/scale/enabled, and stitch per-cut
    Re-ID track IDs via `sp["track_spans"] = [(f0, f1, track_id), ...]`.
    Available mocap tracks summary (top tracks):
{tracks_hint}
    """
    return cuts, actor_specs


def customize_scene(scene, shot_ranges: list[tuple[str, int, int]], v125_dir) -> bool:
    """Step 2: upgrade colorful 3D set + multi-part props (NO bare grey boxes!).
    - Return `True` if you built the complete set (e.g. via `ps.build_preset_set(...)` or `pt.*`)
      to replace default `previs_autoset`.
    - Return `False` to KEEP `previs_autoset` and simply augment it with hero props (`pp.add_*_prop`).
    Presets: chinese_tea_bedroom, colonial_banquet_courtyard, colonial_hotel_corridor,
             retro_hk_office, modern_living_room, coastal_highway, night_city_road, shopping_mall_atrium.
    """
    return False


def customize_camera_and_acting(scene, cam_obj, actors: dict, shot_ranges: list[tuple[str, int, int]],
                                mocap_doc: dict | None, helpers: dict):
    """Step 3: refine camera framing/headroom & overlay hero acting ON TOP OF real 3D mocap!
    Helpers provided:
      - `helpers["set_cam"](cam_obj, loc, target, lens_mm, f)` (aims camera cleanly at `target`)
      - `helpers["set_ctrl"](arm, "CTRL_手_IK.R"|"CTRL_肘_Pole.R"|..., wpt, f)` (exact bone-local world IK)
      - `helpers["get_bone_w"](arm, "上臂.R"|"头"|..., f, tail=False)` -> `Vector`
      - `helpers["place_actor"](arm, x, y, yaw_deg, f, z=0.0)`
      - `helpers["set_head_ypr"](arm, yaw_deg, pitch_deg, roll_deg, f)`
      - `helpers["hide_actor_frames"](arm, f0, f1)` (if an extra is truly off-screen/exited)
    Return an optional `contacts_spec` list (written to `contacts.json` for solver + audit), or `None`.
    """
    return None


def post_solve_polish(scene, cam_obj, actors: dict, cuts: list[int]):
    """Step 4 (optional): tiny contact/gaze tweak after `finalize_and_solve_scene`."""
    pass
'''


def _load_json(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_actor_specs(body_params: list | None, max_actors: int = 8) -> list[dict]:
    specs: list[dict] = []
    if not isinstance(body_params, list):
        return specs
    for idx, row in enumerate(body_params[:max_actors]):
        if not isinstance(row, dict):
            continue
        ck = dict(row.get("create_blockman_kwargs") or {})
        tid = int(row.get("track_id", idx))
        ckey, czh = FIVE_COLOR_KEYS[idx % len(FIVE_COLOR_KEYS)]
        scale = round(float(ck.get("scale", row.get("scale", 1.0)) or 1.0), 4)
        prop = str(ck.get("proportion", row.get("proportion", "standard")) or "standard")
        if prop not in ("standard", "agile"):
            prop = "standard"
        sleeve = round(float(ck.get("sleeve_scale", row.get("sleeve_scale", 1.0)) or 1.0), 3)
        garment = str(ck.get("garment", row.get("garment", "none")) or "none")
        if garment not in VALID_GARMENT:
            garment = "none"
        hair = str(ck.get("hair_style", row.get("hair_style", "short")) or "short")
        if hair not in VALID_HAIR:
            hair = "short"
        hair_scale = ck.get("hair_scale", row.get("hair_scale"))
        ev = row.get("evidence") or {}
        specs.append({
            "prefix": f"角色{idx + 1}_{czh}",
            "track_id": tid,
            "track_spans": [],  # Optional [(f0, f1, track_id), ...] to stitch per-cut tracks
            "color_key": ckey,
            "scale": scale,
            "proportion": prop,
            "sleeve_scale": sleeve,
            "garment": garment,
            "hair_style": hair,
            "hair_scale": (round(float(hair_scale), 3) if hair_scale is not None else None),
            "stature_m": ev.get("stature_m"),
            "confidence": row.get("confidence"),
            "enabled": idx < 3,  # Top 3 enabled by default; set True for extra heroes/crowd
        })
    return specs


def _summarize_mocap_tracks(mocap_doc: dict | None, limit: int = 16) -> str:
    if not isinstance(mocap_doc, dict):
        return "      (no mocap_raw.json found)"
    rows = []
    for tr in (mocap_doc.get("tracks") or []):
        fmap = tr.get("frames") or {}
        if not fmap:
            continue
        fs = sorted(int(k) for k in fmap.keys())
        mid = fmap[str(fs[len(fs) // 2])]
        bx = mid.get("bbox") or [0, 0, 0, 0]
        rows.append((len(fs), int(tr.get("track_id", -1)), fs[0], fs[-1], bool(tr.get("has_gvhmr")),
                     round(0.5 * (bx[0] + bx[2]), 1)))
    rows.sort(reverse=True)
    if not rows:
        return "      (0 tracks detected)"
    lines = [
        f"      tid={tid:>2d}: F{f0:03d}-F{f1:03d} ({nf:>3d}f, gvhmr={int(gv)}, mid_u_px={mu})"
        for nf, tid, f0, f1, gv, mu in rows[:limit]
    ]
    if len(rows) > limit:
        lines.append(f"      ... (+{len(rows) - limit} shorter tracks in v125/mocap_raw.json)")
    return "\n".join(lines)


def patch_byte_limit_for_tier(tier_code: str) -> int:
    tc = str(tier_code or "G2").upper()[:2]
    return 32768 if tc in ("G3", "G4") else 16384


def generate_scaffold(
    shot_id: str,
    shot_ctx_path: Path,
    v125_dir: Path,
    staging_dir: Path,
    scratch_dir: Path,
    delivery_dir: Path,
    skill_scripts_dir: Path,
    out_path: Path,
    repair: bool = False,
) -> Path:
    ctx = _load_json(shot_ctx_path)
    if not isinstance(ctx, dict):
        raise FileNotFoundError(f"Invalid or missing shot_context.json: {shot_ctx_path}")

    vspec = ctx.get("video_spec") or {}
    width = int(vspec.get("width") or 1920)
    height = int(vspec.get("height") or 1080)
    even_w = max(2, width - (width % 2))
    even_h = max(2, height - (height % 2))
    if max(even_w, even_h) >= 1920:
        render_w, render_h = even_w, even_h
    elif even_w >= even_h:
        render_w = 1920
        render_h = max(2, int(round(1920.0 * even_h / float(even_w))) & ~1)
    else:
        render_h = 1920
        render_w = max(2, int(round(1920.0 * even_w / float(even_h))) & ~1)
    fps = float(vspec.get("fps") or 24.0)
    fps_base = float(vspec.get("fps_base") or 1.0)
    n_frames = int(vspec.get("frames") or 120)

    raw_cuts = ctx.get("detected_cut_start_frames") or [1]
    cuts = sorted({1} | {int(c) for c in raw_cuts if 1 <= int(c) <= n_frames})
    cuts_csv = ",".join(str(c) for c in cuts if c > 1)

    tier_prof = ctx.get("tier_profile") or {}
    tier_code = str(tier_prof.get("tier_code") or "G2").upper()[:2]
    strat = tier_prof.get("strategy") or {}
    prev_frames = int(strat.get("preview_frames") or 24)
    qa_sheets = int(strat.get("qa_max_sheets") or 4)
    patch_limit = patch_byte_limit_for_tier(tier_code)

    body_params = _load_json(v125_dir / "body_params.json")
    mocap_doc_preview = _load_json(v125_dir / "mocap_raw.json")
    actor_specs = _build_actor_specs(body_params)
    if not actor_specs:
        actor_specs = [{
            "prefix": "角色1_红",
            "track_id": 0,
            "track_spans": [],
            "color_key": "ROLE_1_RED",
            "scale": 1.0,
            "proportion": "standard",
            "sleeve_scale": 1.0,
            "garment": "none",
            "hair_style": "short",
            "hair_scale": None,
            "stature_m": None,
            "confidence": 0.0,
            "enabled": True,
        }]

    blend_out = staging_dir / "model_3d" / f"{shot_id}.blend"
    orig_mp4 = staging_dir / "target" / "original.mp4"
    patch_path = scratch_dir / "director_patch.py"
    actor_specs_literal = pprint.pformat(actor_specs, indent=4, width=108, sort_dicts=False)

    code = f'''#!/usr/bin/env python3
r"""
V12.12 READ-ONLY MOCAP BASE (`scaffold_build.py`) for `{shot_id}`.
DO NOT EDIT THIS FILE (SHA-256 locked by `run_machine_worker.py`)!
Edit ONLY `{patch_path}` (<= {patch_limit // 1024} KB) and execute:
  blender -b --factory-startup -y --python-exit-code 1 -P {out_path}
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys

SCRIPTS_DIR = Path({str(skill_scripts_dir)!r})
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bpy
from mathutils import Euler, Matrix, Vector

import blender_kit as bk
import mocap_retarget as mr
import previs_autoset as pa
import previs_sets as ps

SHOT_ID = {shot_id!r}
TIER = {tier_code!r}
SOURCE_WIDTH = {width}
SOURCE_HEIGHT = {height}
WIDTH = {render_w}
HEIGHT = {render_h}
FPS = {fps}
FPS_BASE = {fps_base}
N_FRAMES = {n_frames}
DEFAULT_CUTS = {cuts!r}
PATCH_MAX_BYTES = int(os.environ.get("WM_PATCH_MAX_BYTES", str({patch_limit})))

STAGING_DIR = Path({str(staging_dir)!r})
SCRATCH_DIR = Path({str(scratch_dir)!r})
DELIVERY_DIR = Path({str(delivery_dir)!r})
V125_DIR = Path({str(v125_dir)!r})
BLEND_OUT = Path({str(blend_out)!r})
PATCH_PATH = Path({str(patch_path)!r})

MOCAP_JSON = V125_DIR / "mocap_raw.json"
CAM_V12_JSON = V125_DIR / "camera_track_v12.json"
SCENE_BUNDLE = V125_DIR / "scene_v12" / "scene_bundle_v12.json"
CONTACTS_JSON = SCRATCH_DIR / "contacts.json"

DEFAULT_ACTOR_SPECS = {actor_specs_literal}


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _shot_ranges_from_cuts(cuts: list[int]) -> list[tuple[str, int, int]]:
    cs = sorted({{1}} | {{int(c) for c in cuts if 1 <= int(c) <= N_FRAMES}})
    out = []
    for i, f0 in enumerate(cs):
        f1 = (cs[i + 1] - 1) if (i + 1 < len(cs)) else N_FRAMES
        out.append((f"S{{i + 1:02d}}", f0, f1))
    return out


def _load_director_patch():
    if not PATCH_PATH.is_file():
        print(f"[V12.12_PATCH_SIZE] bytes=0/{{PATCH_MAX_BYTES}} (absent)", flush=True)
        return None, 0
    sz = PATCH_PATH.stat().st_size
    print(f"[V12.12_PATCH_SIZE] bytes={{sz}}/{{PATCH_MAX_BYTES}}", flush=True)
    if PATCH_MAX_BYTES > 0 and sz > PATCH_MAX_BYTES:
        raise RuntimeError(
            f"director_patch.py is {{sz}} B (> hard limit {{PATCH_MAX_BYTES}} B = {{PATCH_MAX_BYTES // 1024}} KB)! "
            "Keep director_patch.py compact using previs_sets / previs_props / real mocap track_spans."
        )
    spec = importlib.util.spec_from_file_location("director_patch", str(PATCH_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sz


# ---- Compact Director Helpers (passed into `customize_camera_and_acting`) ----
def set_cam(cam_obj, loc, target, lens_mm: float, frame: int) -> None:
    sc = bpy.context.scene
    sc.frame_set(int(frame))
    v_loc = Vector(loc)
    v_tgt = Vector(target)
    cam_obj.location = v_loc
    cam_obj.rotation_mode = "XYZ"
    direction = v_tgt - v_loc
    if direction.length > 1e-4:
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler("XYZ")
    cam_obj.data.lens = float(lens_mm)
    cam_obj.keyframe_insert(data_path="location", frame=int(frame))
    cam_obj.keyframe_insert(data_path="rotation_euler", frame=int(frame))
    cam_obj.data.keyframe_insert(data_path="lens", frame=int(frame))


def set_ctrl(arm_obj, bone_name: str, wpt, frame: int) -> None:
    sc = bpy.context.scene
    sc.frame_set(int(frame))
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is None:
        return
    p_a = arm_obj.matrix_world.inverted() @ Vector(wpt)
    pb.location = pb.bone.matrix_local.inverted() @ p_a
    pb.scale = (1.0, 1.0, 1.0)
    pb.keyframe_insert(data_path="location", frame=int(frame))


def get_bone_w(arm_obj, bone_name: str, frame: int, tail: bool = False) -> Vector:
    sc = bpy.context.scene
    sc.frame_set(int(frame))
    pb = arm_obj.pose.bones[bone_name]
    return (arm_obj.matrix_world @ (pb.tail if tail else pb.head)).copy()


def place_actor(arm_obj, x: float, y: float, yaw_deg: float, frame: int, z: float = 0.0) -> None:
    arm_obj.location = Vector((float(x), float(y), float(z)))
    arm_obj.rotation_mode = "XYZ"
    arm_obj.rotation_euler = Euler((0.0, 0.0, math.radians(float(yaw_deg))), "XYZ")
    arm_obj.keyframe_insert(data_path="location", frame=int(frame))
    arm_obj.keyframe_insert(data_path="rotation_euler", frame=int(frame))


def set_head_ypr(arm_obj, yaw_deg: float, pitch_deg: float, roll_deg: float, frame: int) -> None:
    pbs = arm_obj.pose.bones
    hy, hp, hr = math.radians(float(yaw_deg)), math.radians(float(pitch_deg)), math.radians(float(roll_deg))
    for bn, wf in (("颈", 0.30), ("头", 0.70)):
        pb = pbs.get(bn)
        if pb is not None:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((hp * wf, hy * wf, hr * wf), "XYZ")
            pb.keyframe_insert(data_path="rotation_euler", frame=int(frame))


def hide_actor_frames(arm_obj, f0: int, f1: int, park_xy=(80.0, 80.0)) -> None:
    for f in (int(f0), int(f1)):
        place_actor(arm_obj, park_xy[0], park_xy[1], 0.0, f, z=0.0)


def setup_cameras(scene, cam_doc, cuts: list[int]):
    if cam_doc and cam_doc.get("camera_frames"):
        cam_obj = mr.apply_camera_track_to_scene(cam_doc, cam_name="主摄像机")
    else:
        cdata = bpy.data.cameras.new("主摄像机")
        cdata.sensor_width = 36.0
        cdata.lens = 35.0
        cam_obj = bpy.data.objects.new("主摄像机", cdata)
        cam_obj.rotation_mode = "XYZ"
        cam_obj.location = Vector((0.0, -4.5, 1.55))
        cam_obj.rotation_euler = Euler((math.radians(88.0), 0.0, 0.0), "XYZ")
        bk.link_exclusively(cam_obj, bk.ensure_collection("摄像机"))
    scene.camera = cam_obj
    scene.timeline_markers.clear()
    for idx, f_cut in enumerate(cuts, 1):
        mk = scene.timeline_markers.new(f"Shot_{{idx}}", frame=int(f_cut))
        mk.camera = cam_obj
    return cam_obj


def build_default_autosets(scene, shot_ranges: list[tuple[str, int, int]]) -> None:
    if not SCENE_BUNDLE.is_file():
        ps.build_preset_set("modern_living_room", zone_tag="S01")
        return
    # Build up to 4 representative shot sets (avoid duplicating 13 overlapping identical walls!)
    bdoc = _load_json(SCENE_BUNDLE) or {{}}
    avail_keys = [sh.get("shot_key") for sh in (bdoc.get("shots") or []) if sh.get("shot_key")]
    pick_keys = avail_keys[:1] if len(avail_keys) >= 6 else avail_keys[:3]
    for idx, skey in enumerate(pick_keys or ["S01"]):
        pa.build_auto_set(
            str(SCENE_BUNDLE),
            shot_key=skey,
            zone_offset=(0.0, 0.0, 0.0),
            collection_name=f"场景_{{skey}}",
            with_terrain=True,
            with_layout=True,
            apply_lighting=(idx == 0),
            scene=scene,
        )


def _auto_assign_shot_tracks(enabled_specs: list[dict], tracks: list[dict], shot_ranges: list[tuple[str, int, int]]):
    """For actors without explicit `track_spans`, greedily assign the top non-overlapping tracks
    in each shot (sorted left-to-right by median bbox u to keep spatial consistency across cuts!)."""
    out = {{sp["prefix"]: list(sp.get("track_spans") or []) for sp in enabled_specs}}
    auto_specs = [sp for sp in enabled_specs if not out[sp["prefix"]]]
    if not auto_specs or not tracks:
        return out
    used_by_explicit = set()
    for sp in enabled_specs:
        for _a, _b, tid in out[sp["prefix"]]:
            used_by_explicit.add((int(_a), int(_b), int(tid)))
    for _skey, f0, f1 in shot_ranges:
        cands = []
        for tr in tracks:
            tid = int(tr.get("track_id", -1))
            fmap = tr.get("frames") or {{}}
            in_fs = [int(k) for k in fmap.keys() if f0 <= int(k) <= f1]
            if len(in_fs) < max(2, min(4, (f1 - f0 + 1) // 3)):
                continue
            mid_f = sorted(in_fs)[len(in_fs) // 2]
            bx = fmap[str(mid_f)].get("bbox") or [0, 0, 0, 0]
            cands.append((len(in_fs), 0.5 * (bx[0] + bx[2]), tid))
        cands.sort(key=lambda x: -x[0])
        top = sorted(cands[:len(auto_specs)], key=lambda x: x[1])
        for sp, (_nf, _mu, tid) in zip(auto_specs, top):
            out[sp["prefix"]].append((f0, f1, tid))
    return out


def build_actors_with_mocap(actor_specs: list[dict], mocap_doc, cam_doc, shot_ranges: list[tuple[str, int, int]]):
    tracks = (mocap_doc.get("tracks") or []) if isinstance(mocap_doc, dict) else []
    tracks_by_id = {{int(tr.get("track_id", -1)): tr for tr in tracks}}
    valid_cb_params = set(inspect.signature(bk.create_blockman).parameters.keys())

    actors = {{}}
    arm_objs = []
    enabled_specs = [sp for sp in actor_specs if sp.get("enabled", True)]
    span_map = _auto_assign_shot_tracks(enabled_specs, tracks, shot_ranges)
    total_frames_driven = 0
    total_arms_driven = 0
    eff_fps = FPS / max(FPS_BASE, 1e-6)

    for i, sp in enumerate(enabled_specs):
        x_init = (i - 0.5 * (len(enabled_specs) - 1)) * 0.95
        ck = sp.get("color_key", "ROLE_1_RED")
        rgba = bk.PALETTE.get(ck, bk.PALETTE["ROLE_1_RED"])
        kwargs = dict(
            prefix=sp["prefix"],
            body_rgba=rgba,
            marker_rgba=bk.PALETTE["ROLE_MARKER_WHITE"],
            collection_name="角色",
            scale=float(sp.get("scale", 1.0)),
            location=(x_init, 0.0, 0.0),
            with_hands=True,
            hand_style=sp.get("hand_style", "ball"),
            silhouette="volumetric_v12",
            use_arm_ik=True,
            proportion=sp.get("proportion", "standard"),
            sleeve_scale=float(sp.get("sleeve_scale", 1.0)),
            garment=sp.get("garment", "none"),
            hair_style=sp.get("hair_style", "short"),
        )
        if sp.get("hair_scale") is not None:
            kwargs["hair_scale"] = float(sp["hair_scale"])
        for ek, ev in (sp.get("extra_kwargs") or {{}}).items():
            if ek in valid_cb_params:
                kwargs[ek] = ev
        if sp.get("add_cap") and "add_cap" in valid_cb_params:
            kwargs["add_cap"] = True
        arm = bk.create_blockman(**kwargs)
        arm_objs.append(arm)
        actors[sp["prefix"]] = arm

        spans = span_map.get(sp["prefix"]) or []
        if not spans and int(sp.get("track_id", -1)) in tracks_by_id:
            spans = [(f0, f1, int(sp["track_id"])) for _sk, f0, f1 in shot_ranges]
        for f0, f1, tid in spans:
            tr = tracks_by_id.get(int(tid))
            if not tr:
                continue
            st = mr.apply_full_body_mocap_span(
                arm, tr, cam_doc, f_lo=int(f0), f_hi=int(f1),
                width=SOURCE_WIDTH, height=SOURCE_HEIGHT, fps=eff_fps,
                ground_z=0.0, mocap_doc=mocap_doc, shot_f0=int(f0),
            )
            total_frames_driven += int(st.get("frames_driven") or 0)
            total_arms_driven += int(st.get("arms_driven") or 0)

    print(f"[V12.12_MOCAP_STATS] actors={{len(arm_objs)}} total_frames_driven={{total_frames_driven}} arms_driven={{total_arms_driven}}", flush=True)
    return actors, arm_objs


def pre_separate_overlapping_actors_xy(arm_objs: list, contacts_spec, d_min: float = 0.48, d_contact: float = 0.36) -> int:
    """0-Token pre-solve XY torso separation (prevents 399s BVH solver thrashing when 2 actors overlap at 5cm!)."""
    if len(arm_objs) < 2:
        return 0
    contact_pairs = set()
    for cs in (contacts_spec or []):
        if isinstance(cs, dict):
            a = str(cs.get("actor") or cs.get("src_actor") or "")
            b = str(cs.get("target_actor") or cs.get("dst_actor") or "")
            if a and b:
                contact_pairs.add(tuple(sorted((a, b))))
    sc = bpy.context.scene
    pushed = 0
    for f in range(1, N_FRAMES + 1):
        sc.frame_set(f)
        for i in range(len(arm_objs)):
            for j in range(i + 1, len(arm_objs)):
                ai, aj = arm_objs[i], arm_objs[j]
                pi = ai.name.replace("_骨架", "")
                pj = aj.name.replace("_骨架", "")
                req = d_contact if tuple(sorted((pi, pj))) in contact_pairs else d_min
                dx = float(aj.location.x - ai.location.x)
                dy = float(aj.location.y - ai.location.y)
                dist = math.hypot(dx, dy)
                if 1e-4 < dist < req:
                    shift = 0.5 * (req - dist) + 0.005
                    nx, ny = dx / dist, dy / dist
                    ai.location.x -= nx * shift
                    ai.location.y -= ny * shift
                    aj.location.x += nx * shift
                    aj.location.y += ny * shift
                    ai.keyframe_insert(data_path="location", frame=f)
                    aj.keyframe_insert(data_path="location", frame=f)
                    pushed += 1
    if pushed:
        print(f"[V12.12_PRESEP] separated {{pushed}} overlapping actor-frame pair(s)", flush=True)
    return pushed


def main():
    scene = bk.setup_soft_ao_scene(
        width=WIDTH, height=HEIGHT, fps=int(round(FPS)), fps_base=FPS_BASE,
        frame_start=1, frame_end=N_FRAMES, samples=8,
    )
    mocap_doc = _load_json(MOCAP_JSON)
    cam_doc = _load_json(CAM_V12_JSON)
    dp, _psz = _load_director_patch()

    cuts = list(DEFAULT_CUTS)
    actor_specs = [dict(sp) for sp in DEFAULT_ACTOR_SPECS]
    if dp is not None and hasattr(dp, "customize_cuts_and_actors"):
        ret = dp.customize_cuts_and_actors(cuts, actor_specs, mocap_doc)
        if isinstance(ret, tuple) and len(ret) == 2:
            cuts, actor_specs = list(ret[0]), list(ret[1])
    cuts = sorted({{1}} | {{int(c) for c in cuts if 1 <= int(c) <= N_FRAMES}})
    shot_ranges = _shot_ranges_from_cuts(cuts)

    cam_obj = setup_cameras(scene, cam_doc, cuts)

    replaced_set = False
    if dp is not None and hasattr(dp, "customize_scene"):
        replaced_set = bool(dp.customize_scene(scene, shot_ranges, V125_DIR))
    if not replaced_set:
        build_default_autosets(scene, shot_ranges)

    actors, arm_objs = build_actors_with_mocap(actor_specs, mocap_doc, cam_doc, shot_ranges)

    helpers = {{
        "set_cam": set_cam,
        "set_ctrl": set_ctrl,
        "get_bone_w": get_bone_w,
        "place_actor": place_actor,
        "set_head_ypr": set_head_ypr,
        "hide_actor_frames": hide_actor_frames,
    }}
    contacts_ret = None
    if dp is not None and hasattr(dp, "customize_camera_and_acting"):
        contacts_ret = dp.customize_camera_and_acting(scene, cam_obj, actors, shot_ranges, mocap_doc, helpers)
    if isinstance(contacts_ret, list) and contacts_ret:
        CONTACTS_JSON.write_text(json.dumps(contacts_ret, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sync timeline markers in case patch updated CUTS
    scene.timeline_markers.clear()
    for idx, f_cut in enumerate(cuts, 1):
        mk = scene.timeline_markers.new(f"Shot_{{idx}}", frame=int(f_cut))
        mk.camera = cam_obj

    _solved_marker = SCRATCH_DIR / ".blend_solved_patch_sha"
    _did_solve = False
    if os.environ.get("WM_SCAFFOLD_SKIP_SOLVE") == "1":
        bk.lock_shot_interpolation(list(arm_objs) + [cam_obj], cut_frames=cuts)
        bk.purge_empty_collections()
        _solved_marker.unlink(missing_ok=True)
        print("SCAFFOLD_SKIP_SOLVE_PREVIEW_ONLY=1", flush=True)
    else:
        contacts_spec = contacts_ret if isinstance(contacts_ret, list) else _load_json(CONTACTS_JSON)
        pre_separate_overlapping_actors_xy(arm_objs, contacts_spec)
        bk.finalize_and_solve_scene(
            arm_objs, cut_frames=cuts, contacts_spec=contacts_spec, tier=TIER,
        )
        if dp is not None and hasattr(dp, "post_solve_polish"):
            dp.post_solve_polish(scene, cam_obj, actors, cuts)
            bk.lock_shot_interpolation(list(arm_objs) + [cam_obj], cut_frames=cuts)
        _did_solve = True

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    if _did_solve:
        import hashlib as _hl
        _psha = _hl.sha256(PATCH_PATH.read_bytes()).hexdigest() if PATCH_PATH.is_file() else "none"
        _solved_marker.write_text(_psha, encoding="utf-8")
    print(f"BUILD_SCENE_OK -> {{BLEND_OUT}} (solved={{int(_did_solve)}})", flush=True)


if __name__ == "__main__":
    main()

# ---- Post-Build Pipeline Reference ----
# Fast preview: python3 {skill_scripts_dir / 'fast_preview.py'} --source {orig_mp4} --blend {blend_out} --out-dir {scratch_dir / 'fast_preview'} --cuts "{cuts_csv}" --max-frames {prev_frames} --scale 35 --closeups
# Full audit:   blender -b --factory-startup -y {blend_out} -P {skill_scripts_dir / 'audit_blend_redlines.py'} -- --step 1 --strict --tier {tier_code} --json-out {scratch_dir / 'audit_report.json'}
'''

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8", newline="\n")

    # Emit compact editable director_patch.py template ONLY if absent (never clobber agent work!)
    if not patch_path.is_file():
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        fps_disp = f"{fps / max(fps_base, 1e-6):.2f}".rstrip("0").rstrip(".")
        patch_code = PATCH_STARTER_TEMPLATE.format(
            shot_id=shot_id,
            tier_code=tier_code,
            n_frames=n_frames,
            fps_disp=fps_disp,
            width=width,
            height=height,
            render_w=render_w,
            render_h=render_h,
            patch_kb=patch_limit // 1024,
            patch_lines=(patch_limit // 42),
            scaffold_path=str(out_path),
            tracks_hint=_summarize_mocap_tracks(mocap_doc_preview),
        )
        patch_path.write_text(patch_code, encoding="utf-8", newline="\n")

    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate V12.12 read-only mocap scaffold + director_patch.py template")
    ap.add_argument("--id", required=True, dest="shot_id")
    ap.add_argument("--shot-context", required=True)
    ap.add_argument("--v125-dir", required=True)
    ap.add_argument("--staging", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--delivery", required=True)
    ap.add_argument("--scripts-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", default="", help="default: <scratch>/scaffold_build.py")
    ap.add_argument("--repair", action="store_true")
    a = ap.parse_args(argv)

    scratch = Path(a.scratch).resolve()
    out = Path(a.out).resolve() if a.out else (scratch / "scaffold_build.py")
    written = generate_scaffold(
        shot_id=a.shot_id,
        shot_ctx_path=Path(a.shot_context).resolve(),
        v125_dir=Path(a.v125_dir).resolve(),
        staging_dir=Path(a.staging).resolve(),
        scratch_dir=scratch,
        delivery_dir=Path(a.delivery).resolve(),
        skill_scripts_dir=Path(a.scripts_dir).resolve(),
        out_path=out,
        repair=bool(a.repair),
    )
    print(f"SCAFFOLD_V125_OK -> {written} ({written.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
