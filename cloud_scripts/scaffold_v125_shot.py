#!/usr/bin/env python3
"""
scaffold_v125_shot.py -- V12.5 0-Token Editable Blender Build-Script Generator.

Runs in <0.2s right after `v125_prepass.py` (pure Python, zero LLM tokens, zero GPU).
Emits an immediately runnable, clean, modular `<out>` script (`scaffold_build.py`) pre-wired with:
  - Exact video resolution, fps, frame range, and hard-cut boundaries from `shot_context.json`
  - Exact `bk.setup_soft_ao_scene(..., samples=8)` call
  - Exact `camera_track_v12.json` zero-sign-flip camera loader + timeline markers & CONSTANT cut locks
  - Per-shot modular set builders (`previs_autoset.build_auto_set`) with 1-line `previs_sets` / `previs_props` swap hints
  - Pre-populated `ACTOR_SPECS` from `body_params.json` (`silhouette="volumetric_v12"`, `hand_style="ball"`,
    five-color `PALETTE`, pure-white `ROLE_MARKER_WHITE` eyes/chest, inferred `scale`/`proportion`/`garment`/`hair_style`)
  - Exact `mocap_retarget.apply_pinned_walk_from_mocap_track(...)` (leg-proportion retargeting + foot-contact pinning)
  - Clear `choreograph_hero_interactions(...)` hook for custom director acting & C2 yellow handheld prop curves
  - Exact `bk.finalize_and_solve_scene(..., tier=TIER)` + save `.blend` + post-build CLI command cheat-sheet

ZERO quality restriction: never locks or dumbs down the scene. It simply removes ~350 lines of repetitive
boilerplate and API-lookup turns so the builder agent spends its token budget on visual fidelity
(hero sets/props, framing/cuts, high crossed arm-hooks, C2 cup/prop trajectories, gazes, and kinematics).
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
            "color_key": ckey,
            "scale": scale,
            "proportion": prop,
            "sleeve_scale": sleeve,
            "garment": garment,
            "hair_style": hair,
            "hair_scale": (round(float(hair_scale), 3) if hair_scale is not None else None),
            "stature_m": ev.get("stature_m"),
            "confidence": row.get("confidence"),
            "enabled": idx < 5,  # Top 5 enabled by default; flip True for extra crowd guests
        })
    return specs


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
    # V1.1 delivery redline requires white-model render resolution >= 1920 on long edge
    # preserving exact source aspect ratio (even ints), while export_scene_json receives native source WxH!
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

    body_params = _load_json(v125_dir / "body_params.json")
    actor_specs = _build_actor_specs(body_params)
    if not actor_specs:
        actor_specs = [{
            "prefix": "角色1_红",
            "track_id": 0,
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

    shot_ranges = []
    for i, f0 in enumerate(cuts):
        f1 = (cuts[i + 1] - 1) if (i + 1 < len(cuts)) else n_frames
        shot_ranges.append((f"S{i + 1:02d}", f0, f1))

    blend_out = staging_dir / "model_3d" / f"{shot_id}.blend"
    orig_mp4 = staging_dir / "target" / "original.mp4"
    repair_flag = " --repair" if repair else ""

    set_fn_blocks = []
    set_calls = []
    for skey, f0, f1 in shot_ranges:
        set_fn_blocks.append(
            f'''def build_set_{skey}(scene):
    """Colorful 3D set for {skey} (F{f0:03d}-F{f1:03d}).
    Default: MoGe-2 auto-set (palette + planes + terrain + layout + estimated lighting).
    DIRECTOR UPGRADE: swap/augment with `ps.build_preset_set("<preset>", zone_tag="{skey}")`
      (presets: chinese_tea_bedroom, colonial_banquet_courtyard, colonial_hotel_corridor,
       retro_hk_office, modern_living_room, coastal_highway, night_city_road, shopping_mall_atrium)
      and add hero multi-part props via `pp.add_*_prop(...)` (NO bare grey boxes!).
    """
    if SCENE_BUNDLE.is_file():
        return pa.build_auto_set(
            str(SCENE_BUNDLE),
            shot_key="{skey}",
            zone_offset=(0.0, 0.0, 0.0),
            collection_name="场景_{skey}",
            with_terrain=True,
            with_layout=True,
            apply_lighting=("{skey}" == "S01"),
            scene=scene,
        )
    # Fallback when scene_extract_v12 was partial/skipped: build a preset colorful set
    return ps.build_preset_set("modern_living_room", zone_tag="{skey}")
'''
        )
        set_calls.append(f"    build_set_{skey}(scene)")

    actor_specs_literal = pprint.pformat(actor_specs, indent=4, width=108, sort_dicts=False)
    shot_ranges_literal = pprint.pformat(shot_ranges, width=108)

    code = f'''#!/usr/bin/env python3
"""
AUTO-GENERATED V12.5 EDITABLE SCAFFOLD for `{shot_id}` (0 LLM tokens!).
Copy to `build_scene.py` and customize sets, hero props, framing/cuts, and character choreography.
DO NOT ship blindly without checking reference frames & `fast_preview.py`!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

SCRIPTS_DIR = Path({str(skill_scripts_dir)!r})
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bpy
from mathutils import Euler, Matrix, Vector

import blender_kit as bk
import mocap_retarget as mr
import path_solver_v12 as psv
import previs_autoset as pa
import previs_props as pp
import previs_sets as ps

# ---- Shot Constants (verified from shot_context.json) -------------------------------------------
SHOT_ID = {shot_id!r}
TIER = {tier_code!r}
SOURCE_WIDTH = {width}
SOURCE_HEIGHT = {height}
WIDTH = {render_w}   # >= 1080p long-edge render resolution matching source aspect ratio
HEIGHT = {render_h}
FPS = {fps}
FPS_BASE = {fps_base}
N_FRAMES = {n_frames}
CUTS = {cuts!r}  # 1-based shot start frames; add any missed dissolve/hard cuts after inspecting ref frames!
SHOT_RANGES = {shot_ranges_literal}

STAGING_DIR = Path({str(staging_dir)!r})
SCRATCH_DIR = Path({str(scratch_dir)!r})
DELIVERY_DIR = Path({str(delivery_dir)!r})
V125_DIR = Path({str(v125_dir)!r})
BLEND_OUT = Path({str(blend_out)!r})

MOCAP_JSON = V125_DIR / "mocap_raw.json"
CAM_V12_JSON = V125_DIR / "camera_track_v12.json"
SCENE_BUNDLE = V125_DIR / "scene_v12" / "scene_bundle_v12.json"
CONTACTS_JSON = SCRATCH_DIR / "contacts.json"  # Optional: write close-contact specs for G3/G4

# ---- Actor Table (evidence-based defaults from body_params.json; verify hair/garment/color!) ----
# Color Card Rule (IRON LAW):
#   - Eyes & Chest Patch MUST stay pure white (`bk.PALETTE["ROLE_MARKER_WHITE"]`)
#   - Handheld/front interactive props MUST be bright yellow (`bk.PALETTE["PROP_FRONT_YELLOW"]`)
#   - Every actor uses Red / Blue / Green / Yellow / Purple five-color palette.
ACTOR_SPECS = {actor_specs_literal}


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def setup_cameras(scene, cam_doc):
    """Build zero-sign-flip camera track from VGGT (`camera_track_v12.json`) + timeline markers."""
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
    for idx, f_cut in enumerate(CUTS, 1):
        mk = scene.timeline_markers.new(f"Shot_{{idx}}", frame=int(f_cut))
        mk.camera = cam_obj
    return cam_obj


{chr(10).join(set_fn_blocks)}

def build_actors(mocap_doc):
    """Instantiate V12.5 sculpted matte ball-hand mannequins + pinned mocap walk baseline."""
    tracks_by_id = {{}}
    if isinstance(mocap_doc, dict):
        for tr in mocap_doc.get("tracks") or []:
            tracks_by_id[int(tr.get("track_id", -1))] = tr

    actors = {{}}
    arm_objs = []
    enabled_specs = [sp for sp in ACTOR_SPECS if sp.get("enabled", True)]
    for i, sp in enumerate(enabled_specs):
        x_init = (i - 0.5 * (len(enabled_specs) - 1)) * 0.95
        kwargs = dict(
            prefix=sp["prefix"],
            body_rgba=bk.PALETTE[sp["color_key"]],
            marker_rgba=bk.PALETTE["ROLE_MARKER_WHITE"],
            collection_name="角色",
            scale=float(sp["scale"]),
            location=(x_init, 0.0, 0.0),
            with_hands=True,
            hand_style="ball",
            silhouette="volumetric_v12",
            use_arm_ik=True,
            proportion=sp.get("proportion", "standard"),
            sleeve_scale=float(sp.get("sleeve_scale", 1.0)),
            garment=sp.get("garment", "none"),
            hair_style=sp.get("hair_style", "short"),
        )
        if sp.get("hair_scale") is not None:
            kwargs["hair_scale"] = float(sp["hair_scale"])
        arm = bk.create_blockman(**kwargs)
        arm_objs.append(arm)
        actors[sp["prefix"]] = arm

        tr = tracks_by_id.get(int(sp["track_id"]))
        if tr and tr.get("has_gvhmr"):
            for _skey, f0, f1 in SHOT_RANGES:
                try:
                    mr.apply_pinned_walk_from_mocap_track(
                        arm, tr, f_lo=f0, f_hi=f1, fps=FPS / max(FPS_BASE, 1e-6),
                        ground_z=0.0, scale=float(sp["scale"]),
                        mocap_doc=mocap_doc, shot_f0=f0,
                    )
                except Exception as _walk_err:
                    print(f"[scaffold] {{sp['prefix']}} {{_skey}} pinned_walk note: {{_walk_err}}", flush=True)
    return actors, arm_objs


def choreograph_hero_interactions(scene, cam_obj, actors, mocap_doc):
    """DIRECTOR CHOREOGRAPHY HOOK -- put exact acting here!
    - Match 2D (u, v, h_frac) blocking, depth order, and head gazes (`头.rot_y`, NEVER >18 deg/f snap!)
    - Background crowd walking axis & density: check whether reference extras walk FRONT-TO-BACK in
      depth (-Y/+Y) vs LEFT-TO-RIGHT laterally (X); for banquet/exit crowds place >= 8-10 staggered
      passersby sweeping past heroes' shoulders (NEVER 2-3 distant slow figures!).
    - Guard J3 anti-wobble: NEVER map raw noisy 2D bbox height into root Y depth (use smooth
      monotonic travel or Savitzky-Golay filtering; >=3 accordion reversals >=8cm FAIL audit!).
    - High-contrast hero vs yellow prop: avoid ROLE_YELLOW on the hero holding a PROP_FRONT_YELLOW
      mug/cup/bowl when multiple actors are present (use ROLE_BLUE / RED / GREEN / PURPLE!).
    - Handheld props (HARD REDLINE V12.8 Guard K1+K2: moving OR stationary mid-air prop gap to ball
      hand MUST be <= 6.0mm; stationary un-held props MUST rest <= 2.5cm above table/floor!):
        * Soft/irregular carried prop (folded cloth, bag, rag, pretzel, bread): carve concave palm cradle FIRST!
            bk.carve_palm_cradle(prop_obj, cradle_center_local=(0, 0, -0.042),
                                 hand_radius_m=0.046, clearance_m=0.0012)
            bk.attach_prop_to_hand_frames(prop_obj, arm, side="R", f_start=1, f_end=N_FRAMES,
                                          local_dir=(0, 0, 1), clearance_m=0.0008)
        * Table pickup -> raise ALL THE WAY TO LIPS -> table putdown (V12.9 Guard L hard gate: NEVER guess mouth XYZ!):
            lm = bk.get_head_landmarks_world(arm)  # exact eye_world / mouth_world / chin_world (works upright & reclined!)
            pickup_w = bk.unproject_uv_to_world(cam_obj, u_ref, v_ref_topdown, depth_plane_y=table_y)
            bk.bind_prop_to_ball_hand_curve(arm, side="R", prop_obj=cup_obj, prop_poses=poses_dict,
                                            f_grasp=F_GRASP, f_release=F_RELEASE,
                                            grip_dir_local=(0.94, -0.22, 0.14), clearance_m=0.0008,
                                            approach_frames=14, retreat_frames=14,
                                            cap_approach_z=True, lock_approach_retreat=True)
      (Both helpers auto-lock the holding + approach/retreat arm frames so `finalize_and_solve_scene()` NEVER pushes them off!)
    - Linked arms (`真挽臂` -- keep linked arms clearly ABOVE bottom letterbox bar!):
        bk.apply_high_crossed_arm_hook(arm_a, side_a="L", arm_b=arm_b, side_b="R",
                                       f_start=F0, f_end=F1, gap_m=0.004,
                                       hook_lift_m=0.095, fwd_bias_m=0.065)
    - Reclining/prone poses: orient HORIZONTALLY/DIAGONALLY ALONG the bed length propped on elbow +
      bolster cushion (verify with `fast_preview.py --orbit-3d`!), NEVER plank perpendicular off bed edge!
    - Hard cuts: bind every cut via `scene.timeline_markers`, lock CONSTANT on cut-end frame, and
      ensure `f_cut -> f_cut+1` has ZERO entry jerk (Guard J1 hard gate!)
    - Tip for large crowds (>=6 actors): pass `active_prefixes=[hero_prefixes]` to `finalize_and_solve_scene()`
      to avoid wasting minutes IK-solving distant background passersby!
    """
    pass


def main():
    scene = bk.setup_soft_ao_scene(
        width=WIDTH,
        height=HEIGHT,
        fps=int(round(FPS)),
        fps_base=FPS_BASE,
        frame_start=1,
        frame_end=N_FRAMES,
        samples=8,
    )
    mocap_doc = _load_json(MOCAP_JSON)
    cam_doc = _load_json(CAM_V12_JSON)

    cam_obj = setup_cameras(scene, cam_doc)
{chr(10).join(set_calls)}
    actors, arm_objs = build_actors(mocap_doc)
    choreograph_hero_interactions(scene, cam_obj, actors, mocap_doc)

    import os as _os
    if _os.environ.get("WM_SCAFFOLD_SKIP_SOLVE") == "1":
        # V12.11: 0-Token initial 640p preview skips heavy BVH solve (94-240s -> ~5-8s!).
        # Full finalize_and_solve_scene() STILL runs unconditionally whenever build_scene.py is executed normally.
        bk.lock_shot_interpolation(list(arm_objs) + [cam_obj], cut_frames=CUTS)
        bk.purge_empty_collections()
        print("SCAFFOLD_SKIP_SOLVE_PREVIEW_ONLY=1", flush=True)
    else:
        contacts_spec = _load_json(CONTACTS_JSON)
        bk.finalize_and_solve_scene(
            arm_objs,
            cut_frames=CUTS,
            contacts_spec=contacts_spec,
            tier=TIER,
        )

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    print(f"BUILD_SCENE_OK -> {{BLEND_OUT}}", flush=True)


if __name__ == "__main__":
    main()

# ---- Post-Build Pipeline Cheat-Sheet (exact verified flags) -------------------------------------
# 1) Fast preview (~4s):
#    python3 {skill_scripts_dir / 'fast_preview.py'} --source {orig_mp4} --blend {blend_out} --out-dir {scratch_dir / 'fast_preview'} --cuts "{cuts_csv}" --max-frames {prev_frames} --scale 40 --closeups
# 2) Strict full-frame audits (step=1, invoked inside Blender):
#    blender -b --factory-startup -y {blend_out} -P {skill_scripts_dir / 'audit_alignment_2d.py'} -- --mocap {v125_dir / 'mocap_raw.json'} --out-json {scratch_dir / 'alignment_report.json'} --out-overlay {scratch_dir / 'alignment_overlay.jpg'} --step 1 --strict
#    blender -b --factory-startup -y {blend_out} -P {skill_scripts_dir / 'audit_blend_redlines.py'} -- --step 1 --strict --tier {tier_code} --json-out {scratch_dir / 'audit_report.json'}
# 3) Cloud V12.10 default (--auto-pack): STOP after step 2 outputs AUDIT_REDLINES_OK (error_count==0)!
#    run_machine_worker.py runs compose/export/pack/qa automatically with 0 LLM tokens & frees the account slot.
#    Only run these manually in local mode or when --no-auto-pack is passed:
#    python3 {skill_scripts_dir / 'compose_videos.py'} --blend {blend_out} --source {orig_mp4} --package-root {staging_dir} --comparison-mode vstack_2h
#    blender -b --factory-startup -y {blend_out} -P {skill_scripts_dir / 'export_scene_json.py'} -- --package-root {staging_dir} --id {shot_id} --source-width {width} --source-height {height}
#    python3 {skill_scripts_dir / 'build_and_check_package.py'} --staging {staging_dir} --output-dir {delivery_dir} --id {shot_id} --comparison-mode vstack_2h --verified-audit-json {scratch_dir / 'audit_report.json'}{repair_flag}
#    python3 {skill_scripts_dir / 'qa_compare_motion.py'} --comparison {delivery_dir / 'comparison.mp4'} --out-dir {scratch_dir / 'post_export_qa'} --cuts "{cuts_csv}" --max-sheets {qa_sheets} --skip-pose-align
'''

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8", newline="\n")
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate 0-token editable V12.5 Blender build scaffold")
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
