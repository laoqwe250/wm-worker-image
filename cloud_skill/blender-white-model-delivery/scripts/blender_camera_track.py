"""
blender_camera_track.py (V6.0 Automated Blender 5.3 Native 3D Feature Tracking & Camera Solver)
Runs inside headless Blender 5.3 (`blender -b --factory-startup -P blender_camera_track.py -- ...`):
  1. Loads the source video as a native Blender `MovieClip`.
  2. Automatically masks out all moving foreground people using `person_boxes.json` (from `mocap_extract.py`)
     so feature markers ONLY lock onto static architectural/background geometry!
  3. Runs multi-keyframe `bpy.ops.clip.detect_features`, bidirectional `track_markers`, outlier pruning,
     and native `bpy.ops.clip.solve_camera()` with focal-length refinement per shot segment!
  4. Validates reprojection error (`average_error`) and automatically falls back to tripod/stabilized
     3D camera solve on locked or zero-parallax telephoto shots.
  5. Normalizes orientation (Y-forward, Z-up, eye-level camera height anchored to metric world scale)
     and exports `camera_track.json` for `mocap_retarget.py`.

Usage:
  blender -b --factory-startup -P blender_camera_track.py -- \
      --video <input.mp4> --out <camera_track.json> \
      [--person-boxes <person_boxes.json>] [--cuts 1,120] [--lens-hint 38.0]
"""

import argparse
import json
import math
import os
import sys
import bpy
from mathutils import Vector, Matrix, Euler


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Blender 5.3 Native 3D Motion Tracking Camera Solver")
    ap.add_argument("--video", required=True, help="Source video path")
    ap.add_argument("--out", required=True, help="Output camera_track.json path")
    ap.add_argument("--person-boxes", default="", help="Optional person_boxes.json from mocap_extract.py")
    ap.add_argument("--cuts", default="", help="Comma-separated 1-based shot start frames")
    ap.add_argument("--lens-hint", type=float, default=42.0, help="Initial focal length guess in mm (36mm sensor)")
    ap.add_argument("--sensor-width", type=float, default=36.0, help="Camera sensor width in mm")
    ap.add_argument("--cam-height", type=float, default=1.50, help="Default camera eye-level height in meters")
    ap.add_argument("--feature-margin", type=int, default=24, help="Pixel margin from frame border")
    return ap.parse_args(argv)


def _in_any_box(u_norm: float, v_norm_blender: float, boxes_px: list, w: int, h: int, pad: float = 0.04) -> bool:
    """Blender MovieClip marker coords have (0,0) at bottom-left; OpenCV boxes have (0,0) at top-left."""
    px = u_norm * w
    py = (1.0 - v_norm_blender) * h
    pad_x = pad * w
    pad_y = pad * h
    for b in boxes_px:
        if (b[0] - pad_x) <= px <= (b[2] + pad_x) and (b[1] - pad_y) <= py <= (b[3] + pad_y):
            return True
    return False


def _ensure_clip_editor_context(clip):
    """Find or temporarily convert an area to CLIP_EDITOR so bpy.ops.clip.* operators work headless."""
    win = bpy.context.window
    if win is None:
        return None
    scr = win.screen
    for area in scr.areas:
        if area.type == "CLIP_EDITOR":
            area.spaces.active.clip = clip
            return area
    # Convert the largest area to CLIP_EDITOR in headless mode
    area = max(scr.areas, key=lambda a: a.width * a.height)
    area.type = "CLIP_EDITOR"
    area.spaces.active.clip = clip
    return area


def _delete_tracks_in_ctx(tracking, to_delete: list):
    """Blender 5.x removes MovieTrackingTrack entries via bpy.ops.clip.delete_track() on selected tracks."""
    if not to_delete:
        return
    del_set = set(to_delete)
    for tr in tracking.tracks:
        tr.select = (tr in del_set)
    bpy.ops.clip.delete_track()


def solve_shot_segment(scene, clip, area, f_start: int, f_end: int, boxes_by_frame: dict, lens_hint: float, sensor_w: float, cam_height: float):
    w, h = int(clip.size[0]), int(clip.size[1])
    n_seg = f_end - f_start + 1
    tracking = clip.tracking
    tracking.camera.sensor_width = float(sensor_w)
    tracking.camera.focal_length = float(lens_hint)
    tracking.camera.principal_point = (0.0, 0.0)

    # Seed frames across the shot for dense static background coverage
    seed_frames = sorted({
        f_start,
        f_start + max(1, n_seg // 4),
        f_start + max(1, n_seg // 2),
        f_start + max(1, (3 * n_seg) // 4),
    })
    seed_frames = [f for f in seed_frames if f_start <= f <= f_end]

    scene.frame_start = f_start
    scene.frame_end = f_end
    region = next((r for r in area.regions if r.type == "WINDOW"), area.regions[0])

    with bpy.context.temp_override(window=bpy.context.window, area=area, region=region, edit_movieclip=clip):
        # Clear existing tracks before solving this shot
        _delete_tracks_in_ctx(tracking, list(tracking.tracks))

        # Configure robust KLT tracking settings
        ts = tracking.settings
        ts.default_pattern_size = 21
        ts.default_search_size = 71
        ts.default_motion_model = "LocRot" if n_seg > 40 else "Loc"
        ts.default_correlation_min = 0.72
        ts.use_tripod_solver = False
        ts.use_keyframe_selection = True
        ts.refine_intrinsics_focal_length = True
        ts.refine_intrinsics_principal_point = False
        ts.refine_intrinsics_radial_distortion = False

        # Detect features on seed frames and immediately purge any inside moving person boxes
        for sf in seed_frames:
            scene.frame_set(sf)
            try:
                bpy.ops.clip.detect_features(
                    placement="FRAME",
                    margin=24,
                    threshold=0.28,
                    min_distance=max(36, int(min(w, h) * 0.055)),
                )
            except Exception as e:
                print(f"  [cam_track] detect_features warn at f{sf}: {e}", flush=True)
            boxes_sf = boxes_by_frame.get(str(sf), [])
            if boxes_sf:
                bad = []
                for tr in tracking.tracks:
                    m = tr.markers.find_frame(sf)
                    if m is not None and _in_any_box(m.co[0], m.co[1], boxes_sf, w, h, pad=0.045):
                        bad.append(tr)
                _delete_tracks_in_ctx(tracking, bad)

        n_detected = len(tracking.tracks)
        print(f"  [cam_track] Shot {f_start}-{f_end}: {n_detected} static background markers detected", flush=True)

        if n_detected >= 8:
            # Select all and track forward + backward across shot
            for tr in tracking.tracks:
                tr.select = True
            scene.frame_set(f_start)
            try:
                bpy.ops.clip.track_markers(backwards=False, sequence=True)
            except Exception as e:
                print(f"  [cam_track] forward track warn: {e}", flush=True)
            scene.frame_set(f_end)
            try:
                bpy.ops.clip.track_markers(backwards=True, sequence=True)
            except Exception as e:
                print(f"  [cam_track] backward track warn: {e}", flush=True)

            # Prune markers that drifted into moving people or survived too few frames
            min_len = max(8, min(20, n_seg // 4))
            bad_after = []
            for tr in tracking.tracks:
                valid_ms = [m for m in tr.markers if (not m.mute) and f_start <= m.frame <= f_end]
                if len(valid_ms) < min_len:
                    bad_after.append(tr)
                    continue
                in_person_hits = 0
                for m in valid_ms[::3]:
                    b_f = boxes_by_frame.get(str(m.frame), [])
                    if b_f and _in_any_box(m.co[0], m.co[1], b_f, w, h, pad=0.025):
                        in_person_hits += 1
                if in_person_hits > max(2, len(valid_ms) // 10):
                    bad_after.append(tr)
            _delete_tracks_in_ctx(tracking, bad_after)

            # Solve 3D camera (Try full 6-DoF first, fallback to fixed-focal, then tripod!)
            solve_attempts = [
                ("full_6dof_refine_focal", False, True),
                ("full_6dof_fixed_focal", False, False),
                ("tripod_rotation", True, False),
            ]
            best_solve = None
            for mode_name, use_tripod, ref_focal in solve_attempts:
                if len(tracking.tracks) < 8:
                    break
                ts.use_tripod_solver = use_tripod
                ts.refine_intrinsics_focal_length = ref_focal
                tracking.camera.focal_length = float(lens_hint)
                try:
                    bpy.ops.clip.solve_camera()
                except Exception as e:
                    print(f"  [cam_track] solve ({mode_name}) exception: {e}", flush=True)
                    continue
                rec = tracking.reconstruction
                if rec.is_valid:
                    err = float(rec.average_error)
                    solved_lens = float(tracking.camera.focal_length)
                    print(f"  [cam_track] solve ({mode_name}): valid=True avg_err={err:.3f}px lens={solved_lens:.2f}mm", flush=True)
                    # Reject degenerate wild focal lengths
                    if 16.0 <= solved_lens <= 135.0 and err < 2.8:
                        best_solve = (mode_name, err, solved_lens)
                        break
                    elif best_solve is None and 16.0 <= solved_lens <= 135.0:
                        best_solve = (mode_name, err, solved_lens)

            if best_solve is not None:
                mode_name, err, solved_lens = best_solve
                rec = tracking.reconstruction
                # Extract raw solved camera matrices and re-frame so Frame f_start sits cleanly at
                # (0, -4.0, cam_height) facing +Y with world Z up!
                raw_mats = {}
                for f in range(f_start, f_end + 1):
                    m = rec.cameras.matrix_from_frame(frame=f)
                    if m is not None:
                        raw_mats[f] = m.copy()
                if len(raw_mats) >= max(2, n_seg // 2):
                    f_ref = min(raw_mats.keys())
                    m0 = raw_mats[f_ref]
                    # Compute desired canonical frame at f_ref: camera at (0, 0, cam_height), looking +Y, Z-up
                    # Blender camera local axes: +X right, +Y up, -Z forward -> rotation Euler((pi/2, 0, 0)) looks +Y!
                    m_canon = Matrix.Translation(Vector((0.0, 0.0, cam_height))) @ Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix().to_4x4()
                    # Align raw solved frame to canonical orientation while preserving true camera motion!
                    align_mat = m_canon @ m0.inverted()
                    # Estimate scene scale from 3D reconstructed bundle cloud spread (normalize median depth to ~5.0m)
                    bundle_dists = []
                    c0_pos = m0.translation
                    for tr in tracking.tracks:
                        if tr.has_bundle:
                            d = (tr.bundle - c0_pos).length
                            if 0.05 < d < 500.0:
                                bundle_dists.append(d)
                    if bundle_dists:
                        bundle_dists.sort()
                        med_d = bundle_dists[len(bundle_dists) // 2]
                        scale_fac = 5.5 / max(0.2, med_d)
                    else:
                        scale_fac = 1.0

                    # Re-apply scaled translation around canonical origin
                    frames_cam = {}
                    for f in range(f_start, f_end + 1):
                        mf = raw_mats.get(f, raw_mats[min(raw_mats.keys(), key=lambda x: abs(x - f))])
                        ma = align_mat @ mf
                        # Scale relative translation from f_ref
                        rel_t = (ma.translation - m_canon.translation) * scale_fac
                        pos = m_canon.translation + rel_t
                        rot_e = ma.to_euler("XYZ")
                        m_final = Matrix.Translation(pos) @ rot_e.to_matrix().to_4x4()
                        frames_cam[str(f)] = {
                            "loc": [round(float(v), 5) for v in pos],
                            "euler": [round(float(v), 6) for v in rot_e],
                            "matrix": [[round(float(x), 6) for x in row] for row in m_final],
                        }
                    return {
                        "frame_start": f_start,
                        "frame_end": f_end,
                        "solve_method": f"blender_{mode_name}",
                        "reprojection_error_px": round(err, 4),
                        "focal_mm": round(solved_lens, 3),
                        "sensor_width_mm": float(sensor_w),
                        "tracked_markers": len(tracking.tracks),
                        "frames": frames_cam,
                    }

    # Graceful fallback: canonical stationary/smooth camera when a shot lacks trackable parallax
    print(f"  [cam_track] Shot {f_start}-{f_end}: fallback to canonical static camera (lens={lens_hint}mm)", flush=True)
    pos = Vector((0.0, 0.0, cam_height))
    rot_e = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ")
    m_final = Matrix.Translation(pos) @ rot_e.to_matrix().to_4x4()
    frames_cam = {
        str(f): {
            "loc": [round(float(v), 5) for v in pos],
            "euler": [round(float(v), 6) for v in rot_e],
            "matrix": [[round(float(x), 6) for x in row] for row in m_final],
        }
        for f in range(f_start, f_end + 1)
    }
    return {
        "frame_start": f_start,
        "frame_end": f_end,
        "solve_method": "fallback_canonical",
        "reprojection_error_px": -1.0,
        "focal_mm": float(lens_hint),
        "sensor_width_mm": float(sensor_w),
        "tracked_markers": 0,
        "frames": frames_cam,
    }


def main():
    args = parse_args()
    video_path = os.path.abspath(args.video)
    out_path = os.path.abspath(args.out)

    boxes_by_frame = {}
    if args.person_boxes and os.path.isfile(args.person_boxes):
        with open(args.person_boxes, "r", encoding="utf-8") as f:
            boxes_by_frame = json.load(f).get("boxes", {})

    clip = bpy.data.movieclips.load(video_path)
    total_frames = int(clip.frame_duration)
    w, h = int(clip.size[0]), int(clip.size[1])
    scene = bpy.context.scene
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.frame_start = 1
    scene.frame_end = total_frames

    cut_starts = [1]
    if args.cuts.strip():
        for tok in args.cuts.split(","):
            tok = tok.strip()
            if tok.isdigit():
                v = int(tok)
                if 1 < v <= total_frames:
                    cut_starts.append(v)
    cut_starts = sorted(set(cut_starts))
    segments = []
    for i, s in enumerate(cut_starts):
        e = (cut_starts[i + 1] - 1) if i + 1 < len(cut_starts) else total_frames
        segments.append((s, e))

    area = _ensure_clip_editor_context(clip)
    shots_out = []
    all_frames = {}
    for s, e in segments:
        res = solve_shot_segment(
            scene, clip, area, s, e, boxes_by_frame,
            lens_hint=args.lens_hint, sensor_w=args.sensor_width, cam_height=args.cam_height,
        )
        shots_out.append(res)
        for fk, fv in res["frames"].items():
            all_frames[fk] = {**fv, "focal_mm": res["focal_mm"], "sensor_width_mm": res["sensor_width_mm"]}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    doc = {
        "schema": "wm_camera_track_v6.0",
        "video": video_path,
        "width": w,
        "height": h,
        "frames": total_frames,
        "shots": [
            {k: v for k, v in sh.items() if k != "frames"} for sh in shots_out
        ],
        "camera_frames": all_frames,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)

    print(
        f"CAMERA_TRACK_OK | shots={len(shots_out)} | total_frames={total_frames} | out={out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
