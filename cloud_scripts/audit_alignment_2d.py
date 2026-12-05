"""
audit_alignment_2d.py (V7.0 Hard-Gate 3D-to-2D Pixel-Projection & Head-Pose Alignment Auditor)

Addresses the #1 failure mode of white-model production ("不出错 ≠ 对得上"):
Projects every hero's 3D Blender skeleton joints (head, shoulders, elbows, wrists, hips) and
3-axis head orientation (yaw, pitch, roll) into the active camera's exact 2D pixel space
(accounting for CinemaScope letterbox active_box!) and measures exact pixel/degree distance
against the real RTMW3D 2D keypoints (`mocap_raw.json`).

Hard Pass/Fail Thresholds (blocks packaging if exceeded under --strict):
  1. Head 2D pixel error:     mean <= 3.0% of frame width (~57.6 px @ 1920), p90 <= 4.5%
  2. Shoulder 2D pixel error: mean <= 4.0% of frame width (~76.8 px @ 1920)
  3. Wrist 2D pixel error:    mean <= 5.0% of frame width (~96.0 px @ 1920) (when visible & confident)
  4. 3-Axis Head Pose error:  mean |dyaw|, |dpitch|, |droll| <= 20 deg + positive direction match
  5. Head Motion Range check: if real actor's head spans >= 80 px across a shot, white-model head
     MUST span >= 55% of that motion (prevents static/over-smoothed heads!)
  6. Relative Height Order:   whenever GT actor A's head is >= 25 px higher than actor B, WM A must
     not be inverted below WM B by > 20 px!

Also renders `alignment_overlay.jpg` — a 4x4 visual overlay directly on top of the original video:
  - BRIGHT GREEN boxes & skeleton = Real Actor RTMW3D 2D keypoints
  - CYAN / MAGENTA circles & dashed skeleton = Projected 3D White-Model joints
  - YELLOW error vectors & exact numeric pixel/degree readouts per frame!

Usage (Mode 1 — inside Blender to audit + emit report + call overlay renderer):
  blender -b -y <model.blend> --python-exit-code 1 -P audit_alignment_2d.py -- \
      --mocap <mocap_raw.json> --video <original.mp4> \
      --hero-map '{"男主_蓝": {"1": 1, "198": 22}, "女主_红": {"1": 2, "198": 19}}' \
      --out-json <alignment_report.json> --out-overlay <alignment_overlay.jpg> --strict

Usage (Mode 2 — standalone system python3 to render overlay from an existing alignment_report.json):
  python3 audit_alignment_2d.py --render-overlay-only --video <original.mp4> \
      --in-json <alignment_report.json> --out-overlay <alignment_overlay.jpg>
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _parse_argv():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = argv[1:]
    ap = argparse.ArgumentParser(description="V7.0 3D-to-2D Pixel-Projection & Head-Pose Alignment Hard Gate")
    ap.add_argument("--mocap", default="", help="Path to mocap_raw.json")
    ap.add_argument("--video", default="", help="Path to original.mp4 (for overlay rendering)")
    ap.add_argument("--hero-map", default="", help="JSON string or file path mapping Blender actor prefix -> {shot_start_frame: track_id}")
    ap.add_argument("--out-json", default="", help="Output path for alignment_report.json")
    ap.add_argument("--out-overlay", default="", help="Output path for alignment_overlay.jpg")
    ap.add_argument("--head-max-pct", type=float, default=3.0, help="Max mean head 2D error as % of frame width (default 3.0%)")
    ap.add_argument("--head-p90-pct", type=float, default=4.5, help="Max p90 head 2D error as % of frame width (default 4.5%)")
    ap.add_argument("--shoulder-max-pct", type=float, default=4.0, help="Max mean shoulder 2D error as % of frame width (default 4.0%)")
    ap.add_argument("--wrist-max-pct", type=float, default=5.0, help="Max mean visible wrist 2D error as % of frame width (default 5.0%)")
    ap.add_argument("--angle-max-deg", type=float, default=20.0, help="Max mean head yaw/pitch/roll error in degrees (default 20 deg)")
    ap.add_argument("--step", type=int, default=1, help="Frame evaluation stride (default 1 = every frame)")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if any alignment threshold fails")
    ap.add_argument("--render-overlay-only", action="store_true", help="Standalone mode: draw overlay JPG from --in-json + --video")
    ap.add_argument("--in-json", default="", help="Input alignment_report.json for --render-overlay-only")
    return ap.parse_args(argv)


def extract_gt_head_ypr_deg(fd: dict):
    """
    Compute exact 3-axis head orientation (yaw, pitch, roll) in degrees from RTMW3D landmarks.
    NOTE: rtmlib.Wholebody3d `body_3d` / `face_3d` outputs MIXED units:
      - ch0 (x): image pixels (+X right)
      - ch1 (y): image pixels (+Y DOWN)
      - ch2 (z): root-relative metric depth in meters (-Z toward camera!)
    Returns (yaw_deg, pitch_deg, roll_deg):
      - yaw > 0: looking toward screen RIGHT (+X); yaw < 0: looking screen LEFT (-X)
      - pitch > 0: chin tilted DOWN (looking down); pitch < 0: chin tilted UP (looking up)
      - roll > 0: head tilted clockwise toward screen RIGHT (left eye lower than right eye)
    """
    b3 = fd["body_3d"]
    b2 = fd["body_2d"]
    sc = fd["body_conf"]
    face3 = fd.get("face_3d")

    nose_x, nose_y, nose_z = float(b3[0][0]), float(b3[0][1]), float(b3[0][2])
    le_x, le_y, le_z = float(b3[3][0]), float(b3[3][1]), float(b3[3][2])
    re_x, re_y, re_z = float(b3[4][0]), float(b3[4][1]), float(b3[4][2])
    em_x, em_y, em_z = 0.5 * (le_x + re_x), 0.5 * (le_y + re_y), 0.5 * (le_z + re_z)

    # Characteristic face scale in pixels (bridge-to-chin height or ear-to-ear span)
    if face3 and len(face3) >= 2:
        chin_x, chin_y, chin_z = float(face3[0][0]), float(face3[0][1]), float(face3[0][2])
        nb_x, nb_y, nb_z = float(face3[1][0]), float(face3[1][1]), float(face3[1][2])
        face_h_px = max(24.0, math.hypot(nb_x - chin_x, nb_y - chin_y))
    else:
        chin_z = nb_z = 0.0
        face_h_px = max(24.0, math.hypot(le_x - re_x, le_y - re_y) * 0.90)

    # 1. Yaw from horizontal nose offset relative to ear midpoint (normalized by face scale!)
    # Facing front: nose_x ≈ em_x (0°); 45° profile right: nose_x - em_x ≈ +0.78 * face_h_px
    dx_nose = nose_x - em_x
    yaw_deg = max(-62.0, min(62.0, math.degrees(math.atan2(dx_nose, face_h_px * 0.92))))

    # 2. Roll from 2D eye line (pixel-exact! l_eye=idx1 screen-right, r_eye=idx2 screen-left)
    dx_e2 = float(b2[1][0]) - float(b2[2][0])
    dy_e2 = float(b2[1][1]) - float(b2[2][1])
    if abs(dx_e2) > 4.0 and sc[1] >= 0.25 and sc[2] >= 0.25:
        roll_deg = max(-42.0, min(42.0, math.degrees(math.atan2(dy_e2, max(4.0, abs(dx_e2))))))
    else:
        roll_deg = max(-42.0, min(42.0, math.degrees(math.atan2(le_y - re_y, max(8.0, abs(le_x - re_x))))))

    # 3. Pitch: fuse vertical nose-vs-ear_mid pixel drop (+dy => looking DOWN) with metric bridge-vs-chin depth (-dz => forehead forward => looking DOWN)
    dy_nose = nose_y - em_y
    p_2d = math.degrees(math.atan2(dy_nose, face_h_px * 1.15))
    if face3 and len(face3) >= 2:
        # Forehead (nb_z) closer to camera than chin (chin_z) -> nb_z - chin_z < 0 -> looking DOWN (+pitch)
        p_3d = math.degrees(math.atan2(-(nb_z - chin_z), 0.085))
        pitch_deg = 0.65 * p_2d + 0.35 * p_3d
    else:
        pitch_deg = p_2d
    pitch_deg = max(-36.0, min(42.0, pitch_deg))

    return round(yaw_deg, 2), round(pitch_deg, 2), round(roll_deg, 2)


def extract_gt_head_center_2d(fd: dict):
    """Exact 2D pixel center of the actor's head (midpoint of eyes/ears/nose, matching Blender '头' bone midpoint)."""
    b2 = fd["body_2d"]
    sc = fd["body_conf"]
    pts = []
    weights = ((0, 0.20), (1, 0.25), (2, 0.25), (3, 0.15), (4, 0.15))
    wx = wy = wt = 0.0
    for idx, w in weights:
        if sc[idx] >= 0.25:
            wx += float(b2[idx][0]) * w
            wy += float(b2[idx][1]) * w
            wt += w
            pts.append(idx)
    if wt > 0.1:
        return [wx / wt, wy / wt], float(sum(sc[i] for i in pts) / len(pts))
    bx = fd["bbox"]
    return [0.5 * (bx[0] + bx[2]), bx[1] + 0.15 * (bx[3] - bx[1])], 0.2


def render_overlay_from_report(video_path: str, report_path: str, out_overlay: str):
    """Draws 4x4 alignment overlay sheet directly on original video frames (GREEN=GT, CYAN/MAGENTA=WM)."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
    per_frame = rep.get("per_frame_samples", {})
    if not per_frame:
        print("[audit_alignment_2d] WARN: No per_frame_samples in report; skipping overlay.", flush=True)
        return
    all_fs = sorted(int(k) for k in per_frame.keys())
    # Pick 16 evenly spaced frames across all shots (emphasizing worst frames + cut boundaries)
    if len(all_fs) <= 16:
        chosen = all_fs
    else:
        idxs = np.linspace(0, len(all_fs) - 1, 16)
        chosen = sorted({all_fs[int(round(ix))] for ix in idxs})

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for overlay: {video_path}")
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    want = set(chosen)
    max_f = max(chosen)
    frames_bgr = {}
    fi = 1
    while fi <= max_f:
        ok, fr = cap.read()
        if not ok:
            break
        if fi in want:
            frames_bgr[fi] = fr
        fi += 1
    cap.release()

    # CLAHE brighten dark footage for clear inspection
    def _brighten(bgr):
        lut = np.array([((i / 255.0) ** 0.42) * 255 for i in range(256)], dtype=np.uint8)
        g = cv2.LUT(bgr, lut)
        lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l2, a, b)), cv2.COLOR_LAB2BGR)

    lbox = rep.get("active_box", {"x": 0, "y": 0, "w": orig_w, "h": orig_h})
    ax, ay, aw, ah = int(lbox["x"]), int(lbox["y"]), int(lbox["w"]), int(lbox["h"])

    actor_colors = [
        (30, 230, 255),   # Bright Cyan (Man)
        (255, 70, 220),   # Bright Magenta (Woman)
        (90, 255, 200),   # Mint
        (255, 165, 40),   # Orange
    ]
    tw = 640
    th = max(200, int(round(tw * ah / float(max(1, aw)))))
    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 26)), (12, 12, 16))
    sdraw = ImageDraw.Draw(sheet)

    sx = tw / float(max(1, aw))
    sy = th / float(max(1, ah))

    def _map(pt):
        return (int(round((pt[0] - ax) * sx)), int(round((pt[1] - ay) * sy)))

    edges = (("head", "l_sh"), ("head", "r_sh"), ("l_sh", "r_sh"), ("l_sh", "l_elb"), ("l_elb", "l_wri"), ("r_sh", "r_elb"), ("r_elb", "r_wri"))

    for idx_t, fn in enumerate(chosen):
        if fn not in frames_bgr:
            continue
        bgr = _brighten(frames_bgr[fn])[ay:ay + ah, ax:ax + aw]
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
        idraw = ImageDraw.Draw(im)

        fdata = per_frame[str(fn)]
        summary_toks = []
        for ai, (aname, ad) in enumerate(sorted(fdata.items())):
            wm_col = actor_colors[ai % len(actor_colors)]
            gt_pts = ad.get("gt_2d", {})
            wm_pts = ad.get("wm_2d", {})

            # Draw GT skeleton (GREEN)
            for j1, j2 in edges:
                if j1 in gt_pts and j2 in gt_pts:
                    idraw.line([_map(gt_pts[j1]), _map(gt_pts[j2])], fill=(40, 255, 80), width=2)
            for jn, pt in gt_pts.items():
                px, py = _map(pt)
                r = 6 if jn == "head" else 4
                idraw.rectangle([px - r, py - r, px + r, py + r], outline=(40, 255, 80), width=2)

            # Draw WM skeleton (CYAN/MAGENTA) + Yellow error connectors
            for j1, j2 in edges:
                if j1 in wm_pts and j2 in wm_pts:
                    idraw.line([_map(wm_pts[j1]), _map(wm_pts[j2])], fill=wm_col, width=2)
            for jn, pt in wm_pts.items():
                px, py = _map(pt)
                r = 7 if jn == "head" else 4
                idraw.ellipse([px - r, py - r, px + r, py + r], outline=wm_col, width=2)
                if jn in gt_pts:
                    gx, gy = _map(gt_pts[jn])
                    if math.hypot(px - gx, py - gy) > 6:
                        idraw.line([(gx, gy), (px, py)], fill=(255, 240, 50), width=2)

            herr = ad.get("head_err_px")
            if herr is not None:
                short_n = aname.split("_")[0][:2]
                summary_toks.append(f"{short_n}:hd={herr:.0f}px")

        ox = (idx_t % cols) * tw
        oy = (idx_t // cols) * (th + 26)
        hdr = f"F{fn:03d} | " + " | ".join(summary_toks) + "  [GRN=Orig CYN/MAG=WM]"
        sdraw.text((ox + 6, oy + 4), hdr, fill=(240, 245, 255))
        sheet.paste(im, (ox, oy + 26))

    Path(out_overlay).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_overlay, quality=92)
    print(f"[audit_alignment_2d] Saved overlay sheet -> {out_overlay}", flush=True)


def run_blender_audit(args):
    import bpy
    from mathutils import Vector
    from bpy_extras.object_utils import world_to_camera_view

    mocap_doc = json.loads(Path(args.mocap).read_text(encoding="utf-8"))
    meta = mocap_doc["meta"]
    orig_w = int(meta["width"])
    orig_h = int(meta["height"])
    lbox = meta.get("active_box") or {"x": 0, "y": 0, "w": orig_w, "h": orig_h}
    ax, ay, aw, ah = int(lbox["x"]), int(lbox["y"]), int(lbox["w"]), int(lbox["h"])

    if os.path.isfile(args.hero_map):
        hero_map = json.loads(Path(args.hero_map).read_text(encoding="utf-8"))
    else:
        hero_map = json.loads(args.hero_map)

    tracks_by_id = {int(tr["track_id"]): tr for tr in mocap_doc["tracks"]}
    scene = bpy.context.scene
    f_lo, f_hi = int(scene.frame_start), int(scene.frame_end)
    markers = sorted([(int(m.frame), m.camera) for m in scene.timeline_markers if m.camera], key=lambda x: x[0])
    cut_starts = sorted({f_lo} | {mf for mf, _ in markers})

    def active_cam_for(f):
        cam = scene.camera
        for mf, mc in markers:
            if mf <= f:
                cam = mc
            else:
                break
        return cam

    def track_for_actor_frame(aname, f):
        smap = hero_map.get(aname, {})
        best_s = -1
        best_tid = None
        for sk, tid in smap.items():
            si = int(sk)
            if si <= f and si > best_s:
                best_s = si
                best_tid = int(tid) if tid is not None else None
        return tracks_by_id.get(best_tid) if best_tid is not None else None

    def proj_px(cam, pt_w):
        ndc = world_to_camera_view(scene, cam, pt_w)
        # ndc.x in [0..1] left->right, ndc.y in [0..1] bottom->top, ndc.z > 0 in front of camera
        px = ax + float(ndc.x) * aw
        py = ay + (1.0 - float(ndc.y)) * ah
        return [round(px, 1), round(py, 1)], float(ndc.z)

    def wm_head_ypr_deg(arm_obj, cam):
        pb_h = arm_obj.pose.bones.get("头")
        if pb_h is None:
            return 0.0, 0.0, 0.0, 1.0
        # Blender rig rest pose: head bone local +Y is UP, local +X is actor LEFT, local +Z is BACK (actor faces -Z in head local? Check!)
        # Empirically build world head axes from head bone matrix + actor front:
        # In create_blockman: head bone goes (0,0,neck_top) -> (0,0,head_top) with roll=0.
        # In Edit Mode along +Z with roll=0: bone +Y = world +Z (UP), bone +X = world +X (actor LEFT -> screen RIGHT when facing camera!), bone +Z = world -Y (FORWARD toward camera!).
        # Wait: let's verify! Cross(+X, +Y) = +Z -> Cross((1,0,0), (0,0,1)) = (0,-1,0) = FORWARD (-Y)!
        # So in head bone local coords: +X = actor LEFT, +Y = UP, +Z = FORWARD (out of face/eye visor)!
        mw_head = (arm_obj.matrix_world @ pb_h.matrix).to_3x3().normalized()
        h_left = (mw_head @ Vector((1.0, 0.0, 0.0))).normalized()   # points toward screen RIGHT when facing camera
        h_up = (mw_head @ Vector((0.0, 1.0, 0.0))).normalized()     # points UP
        h_fwd = (mw_head @ Vector((0.0, 0.0, 1.0))).normalized()    # points OUT OF FACE (eye visor)

        # Camera view basis: cam_right (+X), cam_up (+Y), cam_look (-Z into scene, so -cam_look = toward camera!)
        cm3 = cam.matrix_world.to_3x3().normalized()
        c_right = (cm3 @ Vector((1.0, 0.0, 0.0))).normalized()
        c_up = (cm3 @ Vector((0.0, 1.0, 0.0))).normalized()
        c_to_cam = (cm3 @ Vector((0.0, 0.0, 1.0))).normalized()  # Blender camera +Z points BACK toward camera!

        # Yaw: positive when face looks toward screen RIGHT (+c_right)
        facing_cam = float(h_fwd.dot(c_to_cam))
        yaw = math.degrees(math.atan2(h_fwd.dot(c_right), max(0.05, facing_cam)))
        # Pitch: positive when head tilts DOWN (h_up leans toward camera +c_to_cam)
        pitch = math.degrees(math.atan2(h_up.dot(c_to_cam), max(0.05, h_up.dot(c_up))))
        # Roll: positive when head tilts clockwise toward screen RIGHT (h_left dips DOWN, i.e., -h_left.dot(c_up) > 0!)
        roll = math.degrees(math.atan2(-h_left.dot(c_up), max(0.05, abs(h_left.dot(c_right)))))
        return round(yaw, 2), round(pitch, 2), round(roll, 2), round(facing_cam, 3)

    actor_objs = {}
    for aname in hero_map.keys():
        arm = bpy.data.objects.get(f"{aname}_骨架") or bpy.data.objects.get(aname)
        if arm is None:
            raise RuntimeError(f"Hero armature '{aname}' not found in .blend!")
        actor_objs[aname] = arm

    metrics = {
        aname: {
            "head_px": [], "shoulder_px": [], "elbow_px": [], "wrist_px": [], "hip_px": [],
            "dyaw": [], "dpitch": [], "droll": [],
            "gt_yaws": [], "wm_yaws": [], "gt_rolls": [], "wm_rolls": [], "gt_pitches": [], "wm_pitches": [],
            "per_shot_head_gt": {}, "per_shot_head_wm": {},
        }
        for aname in actor_objs
    }
    height_inversions = []
    per_frame_samples = {}
    sample_stride = max(1, (f_hi - f_lo + 1) // 32)

    for f in range(f_lo, f_hi + 1, max(1, int(args.step))):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        cam = active_cam_for(f)
        if cam is None:
            continue
        shot_id = str(max((c for c in cut_starts if c <= f), default=f_lo))
        frame_rec = {}
        head_y_gt = {}
        head_y_wm = {}

        for aname, arm in actor_objs.items():
            tr = track_for_actor_frame(aname, f)
            if tr is None:
                continue
            fd = tr["frames"].get(str(f))
            if fd is None:
                continue
            b2 = fd["body_2d"]
            sc = fd["body_conf"]
            mw = arm.matrix_world

            # Project Blender 3D joints -> exact 2D pixels
            wm_2d = {}
            gt_2d = {}

            pb_hd = arm.pose.bones["头"]
            hd_w = mw @ pb_hd.head.lerp(pb_hd.tail, 0.50)
            wm_hd_px, z_hd = proj_px(cam, hd_w)
            gt_hd_px, hd_c = extract_gt_head_center_2d(fd)
            wm_2d["head"] = wm_hd_px
            gt_2d["head"] = [round(gt_hd_px[0], 1), round(gt_hd_px[1], 1)]

            head_err = None
            if hd_c >= 0.25 and z_hd > 0.1:
                head_err = math.hypot(wm_hd_px[0] - gt_hd_px[0], wm_hd_px[1] - gt_hd_px[1])
                metrics[aname]["head_px"].append(head_err)
                metrics[aname]["per_shot_head_gt"].setdefault(shot_id, []).append(gt_hd_px)
                metrics[aname]["per_shot_head_wm"].setdefault(shot_id, []).append(wm_hd_px)
                head_y_gt[aname] = gt_hd_px[1]
                head_y_wm[aname] = wm_hd_px[1]

            # Shoulders, elbows, wrists, hips (only evaluate when inside active cinema frame & confident!)
            joint_defs = (
                ("l_sh", "上臂.L", "head", 5, "shoulder_px", 0.35),
                ("r_sh", "上臂.R", "head", 6, "shoulder_px", 0.35),
                ("l_elb", "上臂.L", "tail", 7, "elbow_px", 0.40),
                ("r_elb", "上臂.R", "tail", 8, "elbow_px", 0.40),
                ("l_wri", "前臂.L", "tail", 9, "wrist_px", 0.45),
                ("r_wri", "前臂.R", "tail", 10, "wrist_px", 0.45),
                ("l_hip", "大腿.L", "head", 11, "hip_px", 0.45),
                ("r_hip", "大腿.R", "head", 12, "hip_px", 0.45),
            )
            for jkey, bname, end, kidx, bucket, c_thr in joint_defs:
                pb = arm.pose.bones.get(bname)
                if pb is None:
                    continue
                pt_w = mw @ (pb.head if end == "head" else pb.tail)
                wpx, wz = proj_px(cam, pt_w)
                gx, gy = float(b2[kidx][0]), float(b2[kidx][1])
                in_active = (ax + 12 <= gx <= ax + aw - 12) and (ay + 12 <= gy <= ay + ah - 12)
                if wz > 0.1:
                    wm_2d[jkey] = wpx
                if sc[kidx] >= c_thr and in_active:
                    gt_2d[jkey] = [round(gx, 1), round(gy, 1)]
                    if wz > 0.1:
                        metrics[aname][bucket].append(math.hypot(wpx[0] - gx, wpx[1] - gy))

            # 3-Axis Head Orientation (evaluate only when actor's face is visible toward camera, not back-of-head!)
            gt_y, gt_p, gt_r = extract_gt_head_ypr_deg(fd)
            wm_y, wm_p, wm_r, wm_face_dot = wm_head_ypr_deg(arm, cam)
            face_visible = (
                wm_face_dot >= 0.15
                and sc[0] >= 0.42
                and sc[1] >= 0.35
                and sc[2] >= 0.35
            )
            if face_visible:
                metrics[aname]["dyaw"].append(abs(wm_y - gt_y))
                metrics[aname]["dpitch"].append(abs(wm_p - gt_p))
                metrics[aname]["droll"].append(abs(wm_r - gt_r))
                metrics[aname]["gt_yaws"].append(gt_y); metrics[aname]["wm_yaws"].append(wm_y)
                metrics[aname]["gt_pitches"].append(gt_p); metrics[aname]["wm_pitches"].append(wm_p)
                metrics[aname]["gt_rolls"].append(gt_r); metrics[aname]["wm_rolls"].append(wm_r)

            frame_rec[aname] = {
                "gt_2d": gt_2d,
                "wm_2d": wm_2d,
                "head_err_px": round(head_err, 1) if head_err is not None else None,
                "gt_ypr": [gt_y, gt_p, gt_r],
                "wm_ypr": [wm_y, wm_p, wm_r],
            }

        # Check multi-actor relative height ordering (e.g. Woman head higher than Man!)
        anames_f = sorted(head_y_gt.keys())
        for i in range(len(anames_f)):
            for j in range(i + 1, len(anames_f)):
                a1, a2 = anames_f[i], anames_f[j]
                d_gt = head_y_gt[a1] - head_y_gt[a2]  # <0 means a1 is HIGHER on screen
                d_wm = head_y_wm[a1] - head_y_wm[a2]
                if abs(d_gt) >= 28.0 and (d_gt * d_wm < 0) and abs(d_wm) >= 18.0:
                    height_inversions.append((f, a1, a2, round(d_gt, 1), round(d_wm, 1)))

        if ((f - f_lo) % sample_stride == 0) or (f in cut_starts) or (f == f_hi):
            per_frame_samples[str(f)] = frame_rec

    def _stats(vals):
        if not vals:
            return {"count": 0, "mean": 0.0, "p90": 0.0, "max": 0.0}
        sv = sorted(vals)
        p90 = sv[min(len(sv) - 1, int(round(0.90 * (len(sv) - 1))))]
        return {
            "count": len(sv),
            "mean": round(sum(sv) / len(sv), 2),
            "p90": round(p90, 2),
            "max": round(sv[-1], 2),
        }

    def _corr(xs, ys):
        if len(xs) < 10:
            return 1.0
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        if vx < 25.0:
            return 1.0  # Actor barely rotated on this axis
        if vy < 1e-4:
            return 0.0
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        return round(cov / math.sqrt(vx * vy), 3)

    head_lim_px = orig_w * (args.head_max_pct / 100.0)
    head_p90_lim_px = orig_w * (args.head_p90_pct / 100.0)
    sh_lim_px = orig_w * (args.shoulder_max_pct / 100.0)
    wri_lim_px = orig_w * (args.wrist_max_pct / 100.0)

    errors = []
    actor_summary = {}
    for aname, md in metrics.items():
        st_hd = _stats(md["head_px"])
        st_sh = _stats(md["shoulder_px"])
        st_el = _stats(md["elbow_px"])
        st_wr = _stats(md["wrist_px"])
        st_hp = _stats(md["hip_px"])
        st_yaw = _stats(md["dyaw"])
        st_pit = _stats(md["dpitch"])
        st_rol = _stats(md["droll"])
        c_yaw = _corr(md["gt_yaws"], md["wm_yaws"])
        c_pit = _corr(md["gt_pitches"], md["wm_pitches"])
        c_rol = _corr(md["gt_rolls"], md["wm_rolls"])

        # Per-shot head motion range check (catches frozen 64px vs 400px bug!)
        motion_spans = {}
        for sid, gt_list in md["per_shot_head_gt"].items():
            wm_list = md["per_shot_head_wm"].get(sid, [])
            if len(gt_list) >= 10 and len(wm_list) == len(gt_list):
                gt_span = math.hypot(max(p[0] for p in gt_list) - min(p[0] for p in gt_list), max(p[1] for p in gt_list) - min(p[1] for p in gt_list))
                wm_span = math.hypot(max(p[0] for p in wm_list) - min(p[0] for p in wm_list), max(p[1] for p in wm_list) - min(p[1] for p in wm_list))
                ratio = wm_span / max(1.0, gt_span)
                motion_spans[f"shot_F{int(sid):03d}"] = {
                    "gt_span_px": round(gt_span, 1),
                    "wm_span_px": round(wm_span, 1),
                    "ratio": round(ratio, 3),
                }
                if gt_span >= 80.0 and ratio < 0.55:
                    errors.append(
                        f"[对位-头部位移僵死] '{aname}' 镜头F{sid} 原片头部移动 {gt_span:.0f}px，白模仅移动 {wm_span:.0f}px (比例 {ratio:.2f} < 0.55)！"
                    )

        actor_summary[aname] = {
            "head_px": st_hd,
            "head_pct_w": round(100.0 * st_hd["mean"] / orig_w, 2),
            "shoulder_px": st_sh,
            "elbow_px": st_el,
            "wrist_px": st_wr,
            "wrist_pct_w": round(100.0 * st_wr["mean"] / orig_w, 2),
            "hip_px": st_hp,
            "head_yaw_err_deg": st_yaw,
            "head_pitch_err_deg": st_pit,
            "head_roll_err_deg": st_rol,
            "head_angle_corr": {"yaw": c_yaw, "pitch": c_pit, "roll": c_rol},
            "shot_head_motion_spans": motion_spans,
        }

        if st_hd["count"] > 0 and st_hd["mean"] > head_lim_px:
            errors.append(
                f"[对位-头部偏差超标] '{aname}' 头部平均偏差 {st_hd['mean']:.1f}px ({100*st_hd['mean']/orig_w:.2f}% > 门槛 {args.head_max_pct:.1f}%={head_lim_px:.1f}px)！"
            )
        if st_hd["count"] > 0 and st_hd["p90"] > head_p90_lim_px:
            errors.append(
                f"[对位-头部P90超标] '{aname}' 头部 P90 偏差 {st_hd['p90']:.1f}px ({100*st_hd['p90']/orig_w:.2f}% > 门槛 {args.head_p90_pct:.1f}%={head_p90_lim_px:.1f}px)！"
            )
        if st_sh["count"] > 0 and st_sh["mean"] > sh_lim_px:
            errors.append(
                f"[对位-肩部偏差超标] '{aname}' 肩部平均偏差 {st_sh['mean']:.1f}px ({100*st_sh['mean']/orig_w:.2f}% > 门槛 {args.shoulder_max_pct:.1f}%)！"
            )
        if st_wr["count"] >= 10 and st_wr["mean"] > wri_lim_px:
            errors.append(
                f"[对位-手腕偏差超标] '{aname}' 可见手腕平均偏差 {st_wr['mean']:.1f}px ({100*st_wr['mean']/orig_w:.2f}% > 门槛 {args.wrist_max_pct:.1f}%={wri_lim_px:.1f}px)！"
            )
        for ax_nm, st_a, corr_v in (("yaw", st_yaw, c_yaw), ("pitch", st_pit, c_pit), ("roll", st_rol, c_rol)):
            if st_a["count"] > 0 and st_a["mean"] > args.angle_max_deg:
                errors.append(
                    f"[对位-转头角度超标] '{aname}' 头部 {ax_nm} 平均误差 {st_a['mean']:.1f}° > 门槛 {args.angle_max_deg:.1f}°！"
                )
            if corr_v < 0.35:
                errors.append(
                    f"[对位-转头方向不一致] '{aname}' 头部 {ax_nm} 相关性仅 {corr_v:.2f} (<0.35)，方向相反或幅值僵死！"
                )

    if len(height_inversions) > max(5, int(0.05 * (f_hi - f_lo + 1))):
        errors.append(
            f"[对位-高低关系颠倒] 角色头部高低关系与原片颠倒达 {len(height_inversions)} 帧 (示例: {height_inversions[:3]})！"
        )

    report = {
        "status": "PASS" if not errors else "FAIL",
        "frame_range": [f_lo, f_hi],
        "orig_resolution": f"{orig_w}x{orig_h}",
        "active_box": lbox,
        "thresholds": {
            "head_mean_px": round(head_lim_px, 1),
            "head_p90_px": round(head_p90_lim_px, 1),
            "shoulder_mean_px": round(sh_lim_px, 1),
            "wrist_mean_px": round(wri_lim_px, 1),
            "angle_mean_deg": args.angle_max_deg,
        },
        "actors": actor_summary,
        "height_inversion_frames": len(height_inversions),
        "error_count": len(errors),
        "errors": errors,
        "per_frame_samples": per_frame_samples,
    }

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console printout (omit bulky per_frame_samples)
    brief = {k: v for k, v in report.items() if k != "per_frame_samples"}
    print(json.dumps(brief, ensure_ascii=False, indent=2), flush=True)

    # Render overlay image via system Python (which has cv2 + PIL!)
    if args.out_overlay and args.video and args.out_json:
        py_bin = shutil.which("python3") or shutil.which("python")
        if py_bin:
            subprocess.run(
                [
                    py_bin, os.path.abspath(__file__),
                    "--render-overlay-only",
                    "--video", os.path.abspath(args.video),
                    "--in-json", os.path.abspath(args.out_json),
                    "--out-overlay", os.path.abspath(args.out_overlay),
                ],
                check=False,
            )

    if errors:
        print(f"ALIGNMENT_2D_FAILED ({len(errors)} error(s))", flush=True)
        if args.strict:
            sys.exit(1)
    else:
        print("ALIGNMENT_2D_OK", flush=True)


def main():
    args = _parse_argv()
    if args.render_overlay_only:
        render_overlay_from_report(args.video, args.in_json, args.out_overlay)
    else:
        run_blender_audit(args)


if __name__ == "__main__":
    main()
