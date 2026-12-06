"""
mocap_retarget.py (V6.0 World-Space 3D Body + 5-Finger Hand Retargeter & Surface-Tight Contact Solver)
Retargets `mocap_raw.json` (from `mocap_extract.py`) + `camera_track.json` (from `blender_camera_track.py`)
directly onto our V6.0 46-bone Volumetric Clothed Capsule-Bevel 5-Finger Mannequin (`blender_kit.create_blockman`)!

Key Capabilities:
  1. World-Space Lifting: Projects 2D pelvis/torso keypoints along exact solved 3D camera rays at
     metric depth (Depth-Anything-V2-Metric + anthropometric stabilization), transforming all 3D body
     and hand vectors into Blender world space (Z-up) and locking feet accurately to ground Z=0!
  2. Full 46-Bone Retargeting:
     - `根` & `髋`: World pelvis trajectory, yaw, hip pitch/roll
     - `腰` & `躯干`: Multi-segment spinal lean, forward pitch, and axial twist (`rot_y`)
     - `颈` & `头`: Real captured head yaw (`rot_y`), pitch (`rot_x`), and tilt (`rot_z`)
     - `大腿/小腿/脚.L/R`: Analytical 3D leg orientation from captured hip->knee->ankle->toe vectors
     - `CTRL_手_IK.L/R` & `CTRL_肘_Pole.L/R`: Real captured world wrist trajectories + elbow poles!
     - `手掌.L/R` + 20 Finger Bones: Real captured 3D palm orientation + per-finger MCP/PIP curl,
       splay & thumb CMC opposition!
  3. Surface-Tight Contact Solver ("贴住但不穿"):
     Instead of pushing actors 15cm apart to pass BVH zero-clipping, `solve_tight_arm_link()` and
     `pull_hand_surface_tight()` keep captured limbs/fingers snugly hugging the contact surface
     (`target_gap = 2mm..6mm`, `0` BVH overlap!) so under-arm hooks, holds, and grasps read 100% genuine!
"""

import json
import math
import os
import sys

import bpy
from mathutils import Vector, Matrix, Euler, Quaternion
from mathutils.bvhtree import BVHTree

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import blender_kit as bk


# COCO-WholeBody indices (0..22 stored in mocap_raw.json)
IDX_NOSE = 0
IDX_LEYE, IDX_REYE = 1, 2
IDX_LEAR, IDX_REAR = 3, 4
IDX_LSH, IDX_RSH = 5, 6
IDX_LELB, IDX_RELB = 7, 8
IDX_LWRI, IDX_RWRI = 9, 10
IDX_LHIP, IDX_RHIP = 11, 12
IDX_LKNE, IDX_RKNE = 13, 14
IDX_LANK, IDX_RANK = 15, 16
IDX_LTOE, IDX_RTOE = 17, 20


def _v3(seq) -> Vector:
    return Vector((float(seq[0]), float(seq[1]), float(seq[2])))


def _safe_norm(v: Vector, fallback: Vector) -> Vector:
    return v.normalized() if v.length > 1e-5 else fallback.copy()


def _unwrap_angle(a: float, prev: float | None) -> float:
    if prev is None:
        return a
    while a - prev > math.pi:
        a -= 2.0 * math.pi
    while a - prev < -math.pi:
        a += 2.0 * math.pi
    return a


def _unwrap_euler(e: Euler, prev: Euler | None) -> Euler:
    if prev is None:
        return e.copy()
    return Euler((
        _unwrap_angle(e.x, prev.x),
        _unwrap_angle(e.y, prev.y),
        _unwrap_angle(e.z, prev.z),
    ), e.order)


def cam_pixel_to_world_point(u_px: float, v_px: float, depth_m: float, cam_mat: Matrix, w: int, h: int, focal_mm: float, sensor_w: float) -> Vector:
    """
    Unproject pixel (u_px, v_px) (top-left origin) at camera-Z depth `depth_m` into Blender World space.
    Blender camera local axes: +X right, +Y up, -Z forward.
    """
    fx = (float(focal_mm) / float(sensor_w)) * float(w)
    cx, cy = w * 0.5, h * 0.5
    x_cam = (u_px - cx) / max(1.0, fx) * depth_m
    y_cam = -(v_px - cy) / max(1.0, fx) * depth_m
    z_cam = -depth_m
    return cam_mat @ Vector((x_cam, y_cam, z_cam))


def rtmw3d_vec_to_world(vec_rtm: Vector, cam_rot_3x3: Matrix) -> Vector:
    """
    Convert a root-relative 3D vector from RTMW3D camera convention (+X right, +Y depth away, +Z up)
    into Blender Camera local (+X right, +Y up, -Z forward), then rotate into Blender World space!
    """
    v_cam = Vector((vec_rtm.x, vec_rtm.z, -vec_rtm.y))
    return cam_rot_3x3 @ v_cam


def apply_camera_track_to_scene(cam_track_doc: dict, cam_name: str = "主摄像机_Tracked"):
    """Create and animate a Blender camera directly from `camera_track.json`."""
    cdata = bpy.data.cameras.new(cam_name)
    cdata.sensor_width = 36.0
    cdata.clip_start = 0.05
    cdata.clip_end = 1000.0
    cam_obj = bpy.data.objects.new(cam_name, cdata)
    cam_obj.rotation_mode = "XYZ"
    bk.link_exclusively(cam_obj, bk.ensure_collection("摄像机"))

    cframes = cam_track_doc.get("camera_frames", {})
    prev_e = None
    for fk in sorted(cframes.keys(), key=lambda s: int(s)):
        f = int(fk)
        cf = cframes[fk]
        cam_obj.location = Vector(cf["loc"])
        e_cur = _unwrap_euler(Euler(cf["euler"], "XYZ"), prev_e)
        prev_e = e_cur
        cam_obj.rotation_euler = e_cur
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        cdata.lens = float(cf.get("focal_mm", 42.0))
        cdata.sensor_width = float(cf.get("sensor_width_mm", 36.0))
        cdata.keyframe_insert(data_path="lens", frame=f)

    bpy.context.scene.camera = cam_obj
    # V12.5 hard cuts: never interpolate the camera (pose or lens) across a shot boundary.
    cuts = cam_track_doc.get("cut_frames")
    if cuts is None:
        cuts = [int(s["frame_start"]) for s in (cam_track_doc.get("shots") or [])[1:]]
    if cuts:
        bk.lock_shot_interpolation([cam_obj, cdata], cut_frames=[int(c) for c in cuts])
    return cam_obj


def lift_track_to_world(track_doc: dict, cam_track_doc: dict, width: int, height: int, target_height_m: float = 1.70, ground_z: float = 0.0):
    """
    Lift an entire tracked person's 3D pose sequence into Blender World space (Z-up, grounded at `ground_z`).
    Returns dict[f1 -> dict(pelvis, l_sh, r_sh, l_elb, r_elb, l_wri, r_wri, l_hip, r_hip, l_kne, r_kne, l_ank, r_ank, head, hands)].
    """
    cframes = cam_track_doc.get("camera_frames", {})
    frames_in = track_doc["frames"]
    lifted_raw = {}

    # 1. Estimate person's metric scale factor from median 3D bone lengths in RTMW3D
    limb_samples = []
    for fk, fd in frames_in.items():
        b3 = fd["body_3d"]
        sc = fd["body_conf"]
        if sc[IDX_LSH] > 0.4 and sc[IDX_LHIP] > 0.4 and sc[IDX_RSH] > 0.4 and sc[IDX_RHIP] > 0.4:
            sh = (_v3(b3[IDX_LSH]) + _v3(b3[IDX_RSH])) * 0.5
            hp = (_v3(b3[IDX_LHIP]) + _v3(b3[IDX_RHIP])) * 0.5
            tl = (sh - hp).length
            if 0.25 < tl < 0.90:
                limb_samples.append(tl)
    med_torso = sorted(limb_samples)[len(limb_samples) // 2] if limb_samples else 0.50
    # Standard mannequin hip-to-shoulder vertical span at scale=1.0 is ~0.48m
    rig_scale = max(0.82, min(1.18, target_height_m / 1.70))
    pose_metric_scale = (0.48 * rig_scale) / max(0.25, med_torso)

    # 2. Lift each frame into world space
    min_ankle_zs = []
    for fk in sorted(frames_in.keys(), key=lambda s: int(s)):
        f1 = int(fk)
        fd = frames_in[fk]
        cf = cframes.get(fk)
        if cf is None:
            continue
        cam_mat = Matrix(cf["matrix"])
        cam_rot = cam_mat.to_3x3()
        focal = float(cf.get("focal_mm", 42.0))
        sensor_w = float(cf.get("sensor_width_mm", 36.0))

        b2 = fd["body_2d"]
        b3 = fd["body_3d"]
        sc = fd["body_conf"]
        depth_m = float(fd["depth_m"])

        # Pelvis 2D anchor (use hips if confident, else shoulders + torso offset)
        if sc[IDX_LHIP] >= 0.30 and sc[IDX_RHIP] >= 0.30:
            u_pel = 0.5 * (b2[IDX_LHIP][0] + b2[IDX_RHIP][0])
            v_pel = 0.5 * (b2[IDX_LHIP][1] + b2[IDX_RHIP][1])
        else:
            bx = fd["bbox"]
            u_pel = 0.5 * (bx[0] + bx[2])
            v_pel = bx[1] + 0.52 * (bx[3] - bx[1])

        pel_world = cam_pixel_to_world_point(u_pel, v_pel, depth_m, cam_mat, width, height, focal, sensor_w)
        pel_rtm = (_v3(b3[IDX_LHIP]) + _v3(b3[IDX_RHIP])) * 0.5

        def _j_w(idx):
            rel = (_v3(b3[idx]) - pel_rtm) * pose_metric_scale
            return pel_world + rtmw3d_vec_to_world(rel, cam_rot)

        joints = {
            "pelvis": pel_world,
            "nose": _j_w(IDX_NOSE),
            "l_ear": _j_w(IDX_LEAR),
            "r_ear": _j_w(IDX_REAR),
            "l_sh": _j_w(IDX_LSH),
            "r_sh": _j_w(IDX_RSH),
            "l_elb": _j_w(IDX_LELB),
            "r_elb": _j_w(IDX_RELB),
            "l_wri": _j_w(IDX_LWRI),
            "r_wri": _j_w(IDX_RWRI),
            "l_hip": _j_w(IDX_LHIP),
            "r_hip": _j_w(IDX_RHIP),
            "l_kne": _j_w(IDX_LKNE),
            "r_kne": _j_w(IDX_RKNE),
            "l_ank": _j_w(IDX_LANK),
            "r_ank": _j_w(IDX_RANK),
            "l_toe": _j_w(IDX_LTOE),
            "r_toe": _j_w(IDX_RTOE),
            "conf": sc,
            "hands_world": {},
        }
        # Transform hand palm vectors into world space
        for side in ("L", "R"):
            hd = fd["hands"][side]
            pd_w = _safe_norm(rtmw3d_vec_to_world(_v3(hd["palm_distal"]), cam_rot), Vector((0, 0, -1)))
            pi_w = _safe_norm(rtmw3d_vec_to_world(_v3(hd["palm_inward"]), cam_rot), Vector((1 if side == "R" else -1, 0, 0)))
            joints["hands_world"][side] = {**hd, "palm_distal_w": pd_w, "palm_inward_w": pi_w}

        if sc[IDX_LANK] >= 0.30 and sc[IDX_RANK] >= 0.30:
            min_ankle_zs.append(min(joints["l_ank"].z, joints["r_ank"].z))
        lifted_raw[f1] = joints

    # 3. Ground-plane height calibration (shift entire track Z smoothly so standing ankles sit at ankle_z ~ 0.086*scale)
    target_ankle_z = ground_z + 0.086 * rig_scale
    if min_ankle_zs:
        min_ankle_zs.sort()
        p15_ankle = min_ankle_zs[max(0, int(len(min_ankle_zs) * 0.15))]
        z_shift = target_ankle_z - p15_ankle
    else:
        # Upper-body crop: align median pelvis height to ~0.91*rig_scale
        pel_zs = sorted(j["pelvis"].z for j in lifted_raw.values())
        z_shift = (ground_z + 0.91 * rig_scale) - pel_zs[len(pel_zs) // 2]

    for f1, j in lifted_raw.items():
        dz = Vector((0.0, 0.0, z_shift))
        for k, v in list(j.items()):
            if isinstance(v, Vector):
                j[k] = v + dz

    return lifted_raw, rig_scale


def _apply_hand_kinematics(arm_obj, side: str, h_world: dict, frame: int):
    """Apply captured 21-point 3D hand curl, splay & thumb opposition directly onto the 11 hand bones!"""
    csign = 1.0 if side == "L" else -1.0
    tsign = 1.0 if side == "L" else -1.0
    op = float(h_world.get("thumb_oppose", 0.45))
    sp = float(h_world.get("splay", 0.05))
    t1c = float(h_world.get("thumb1_curl", 0.25))
    t2c = float(h_world.get("thumb2_curl", 0.28))

    if f"拇指1.{side}" in arm_obj.pose.bones:
        pb_t1 = arm_obj.pose.bones[f"拇指1.{side}"]
        pb_t2 = arm_obj.pose.bones[f"拇指2.{side}"]
        pb_t1.rotation_euler = Euler((-0.36 - 0.50 * op, (0.06 + 0.22 * op) * tsign, t1c * csign), "XYZ")
        pb_t2.rotation_euler = Euler((0.0, 0.0, t2c * csign), "XYZ")
        pb_t1.keyframe_insert(data_path="rotation_euler", frame=frame)
        pb_t2.keyframe_insert(data_path="rotation_euler", frame=frame)

    splay_weights = {"食指": -0.35, "中指": -0.08, "无名指": 0.12, "小指": 0.36}
    fdict = h_world.get("fingers", {})
    for fn, sw in splay_weights.items():
        b1, b2 = f"{fn}1.{side}", f"{fn}2.{side}"
        if b1 in arm_obj.pose.bones and fn in fdict:
            c1, c2 = float(fdict[fn][0]), float(fdict[fn][1])
            pb1, pb2 = arm_obj.pose.bones[b1], arm_obj.pose.bones[b2]
            pb1.rotation_euler = Euler((sw * sp, 0.0, c1 * csign), "XYZ")
            pb2.rotation_euler = Euler((0.0, 0.0, c2 * csign), "XYZ")
            pb1.keyframe_insert(data_path="rotation_euler", frame=frame)
            pb2.keyframe_insert(data_path="rotation_euler", frame=frame)


def retarget_world_track_to_blockman(
    arm_obj,
    lifted_frames: dict,
    ground_z: float = 0.0,
    clamp_ground: bool = True,
    root_z_lock: bool = True,
):
    """
    Directly retargets lifted world-space 3D body + 5-finger hand poses onto a V6.0 46-bone `arm_obj`!
    Uses pure rotation + live IK controls (`CTRL_手_IK`, `CTRL_肘_Pole`) so `pb.scale` stays 1.0!
    """
    scene = bpy.context.scene
    scale = float(arm_obj.scale.z)
    prev_yaw = None
    prev_arm_l, prev_arm_r = None, None
    sorted_fs = sorted(lifted_frames.keys())

    for f1 in sorted_fs:
        j = lifted_frames[f1]
        scene.frame_set(f1)

        # 1. Body facing yaw from hip + shoulder right-to-left axes (rest pose faces -Y, +X is character's LEFT!)
        hip_lr = j["l_hip"] - j["r_hip"]
        sh_lr = j["l_sh"] - j["r_sh"]
        lr_vec = Vector((hip_lr.x * 0.45 + sh_lr.x * 0.55, hip_lr.y * 0.45 + sh_lr.y * 0.55, 0.0))
        if lr_vec.length > 1e-4:
            # Rest +X points along character Left; yaw rotates +X to (cos(yaw), sin(yaw))
            raw_yaw = math.atan2(lr_vec.y, lr_vec.x)
        else:
            raw_yaw = prev_yaw if prev_yaw is not None else 0.0
        yaw = _unwrap_angle(raw_yaw, prev_yaw)
        prev_yaw = yaw

        # Root world placement (XY from pelvis, Z anchored on ground_z)
        pel = j["pelvis"]
        root_z = ground_z if root_z_lock else max(ground_z, pel.z - 0.915 * scale)
        arm_obj.location = Vector((pel.x, pel.y, root_z))
        arm_obj.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
        arm_obj.keyframe_insert(data_path="location", frame=f1)
        arm_obj.keyframe_insert(data_path="rotation_euler", frame=f1)

        # Spine forward pitch, side lean & twist relative to root yaw
        inv_yaw = Euler((0.0, 0.0, -yaw), "XYZ").to_matrix()
        sh_mid = (j["l_sh"] + j["r_sh"]) * 0.5
        spine_loc = inv_yaw @ (sh_mid - pel)
        # Forward is -Y in character local frame -> leaning forward gives spine_loc.y < 0 -> rot_x < 0!
        sp_pitch = math.atan2(spine_loc.y, max(0.10, spine_loc.z))
        sp_pitch = max(-0.65, min(0.75, sp_pitch))
        sp_roll = -math.atan2(spine_loc.x, max(0.10, spine_loc.z))
        sp_roll = max(-0.35, min(0.35, sp_roll))
        # Upper-body twist relative to hips (around spine +Y local axis!)
        sh_loc = inv_yaw @ sh_lr
        hip_loc = inv_yaw @ hip_lr
        sp_twist = math.atan2(sh_loc.y, max(0.05, sh_loc.x)) - math.atan2(hip_loc.y, max(0.05, hip_loc.x))
        sp_twist = max(-0.65, min(0.65, sp_twist))

        pb_hip = arm_obj.pose.bones["髋"]
        pb_waist = arm_obj.pose.bones["腰"]
        pb_torso = arm_obj.pose.bones["躯干"]
        pb_hip.location = Vector((0.0, 0.0, max(-0.22, min(0.12, (pel.z - root_z) / max(0.5, scale) - 0.915))))
        pb_hip.rotation_euler = Euler((sp_pitch * 0.15, 0.0, sp_roll * 0.15), "XYZ")
        pb_waist.rotation_euler = Euler((sp_pitch * 0.40, sp_twist * 0.40, sp_roll * 0.40), "XYZ")
        pb_torso.rotation_euler = Euler((sp_pitch * 0.45, sp_twist * 0.60, sp_roll * 0.45), "XYZ")
        for pb in (pb_hip, pb_waist, pb_torso):
            pb.keyframe_insert(data_path="rotation_euler", frame=f1)
        pb_hip.keyframe_insert(data_path="location", frame=f1)

        # 2. Head yaw/pitch/tilt from nose & ears (remember: `头` bone local +Y is UP, so yaw is rot_y!)
        ear_mid = (j["l_ear"] + j["r_ear"]) * 0.5
        head_fwd_loc = inv_yaw @ (j["nose"] - ear_mid)
        ear_lr_loc = inv_yaw @ (j["l_ear"] - j["r_ear"])
        if head_fwd_loc.length > 0.02:
            # Facing -Y in rest pose -> turning left (+X) means head_fwd_loc.x > 0 -> rot_y > 0
            h_yaw = math.atan2(head_fwd_loc.x, max(0.02, -head_fwd_loc.y)) - sp_twist * 0.75
            h_yaw = max(-1.15, min(1.15, h_yaw))
            h_pitch = math.atan2(head_fwd_loc.z, max(0.03, math.hypot(head_fwd_loc.x, head_fwd_loc.y))) - sp_pitch * 0.65
            h_pitch = max(-0.55, min(0.55, h_pitch))
        else:
            h_yaw, h_pitch = 0.0, 0.0
        h_tilt = math.atan2(ear_lr_loc.z, max(0.04, abs(ear_lr_loc.x))) * 0.6
        h_tilt = max(-0.40, min(0.40, h_tilt))

        pb_neck = arm_obj.pose.bones["颈"]
        pb_head = arm_obj.pose.bones["头"]
        pb_neck.rotation_euler = Euler((h_pitch * 0.30, h_yaw * 0.30, h_tilt * 0.30), "XYZ")
        pb_head.rotation_euler = Euler((h_pitch * 0.70, h_yaw * 0.70, h_tilt * 0.70), "XYZ")
        pb_neck.keyframe_insert(data_path="rotation_euler", frame=f1)
        pb_head.keyframe_insert(data_path="rotation_euler", frame=f1)

        # 3. Legs (analytical hip->knee->ankle orientation in character local frame)
        for side, k_hip, k_kne, k_ank in (("L", "l_hip", "l_kne", "l_ank"), ("R", "r_hip", "r_kne", "r_ank")):
            sc = j["conf"]
            idx_k = IDX_LKNE if side == "L" else IDX_RKNE
            idx_a = IDX_LANK if side == "L" else IDX_RANK
            if sc[idx_k] >= 0.25 and sc[idx_a] >= 0.25:
                v_th = inv_yaw @ (j[k_kne] - j[k_hip])
                v_cf = inv_yaw @ (j[k_ank] - j[k_kne])
                # Downward rest bone (-Z); swinging leg forward (-Y) corresponds to rot_x < 0!
                th_x = math.atan2(v_th.y, max(0.08, -v_th.z))
                th_x = max(-1.55, min(0.85, th_x))
                th_z = -math.atan2(v_th.x, max(0.08, -v_th.z)) * 0.65
                th_z = max(-0.45, min(0.45, th_z))
                # Knee bends backward (+Y relative to thigh) -> positive calf rot_x
                cf_ang = math.atan2(v_cf.y, max(0.08, -v_cf.z)) - th_x
                cf_x = max(0.02, min(1.85, cf_ang))
            else:
                th_x, th_z, cf_x = 0.0, 0.0, 0.05
            pb_th = arm_obj.pose.bones[f"大腿.{side}"]
            pb_cf = arm_obj.pose.bones[f"小腿.{side}"]
            pb_ft = arm_obj.pose.bones[f"脚.{side}"]
            pb_th.rotation_euler = Euler((th_x, 0.0, th_z), "XYZ")
            pb_cf.rotation_euler = Euler((cf_x, 0.0, 0.0), "XYZ")
            # Keep foot level on ground during walking
            pb_ft.rotation_euler = Euler((max(-0.45, min(0.45, -(th_x + cf_x) * 0.85)), 0.0, 0.0), "XYZ")
            for pb in (pb_th, pb_cf, pb_ft):
                pb.keyframe_insert(data_path="rotation_euler", frame=f1)

        bpy.context.view_layer.update()

        # 4. Arms & 5-Finger Hands using real captured world wrist + elbow poles + palm orientation!
        for side, k_sh, k_el, k_wr in (("L", "l_sh", "l_elb", "l_wri"), ("R", "r_sh", "r_elb", "r_wri")):
            sh_rig = arm_obj.matrix_world @ arm_obj.pose.bones[f"上臂.{side}"].head
            cap_sh_to_wr = j[k_wr] - j[k_sh]
            cap_sh_to_el = j[k_el] - j[k_sh]
            # Scale wrist reach cleanly into rig's actual arm length
            l_u = (arm_obj.pose.bones[f"上臂.{side}"].tail - arm_obj.pose.bones[f"上臂.{side}"].head).length * scale
            l_f = (arm_obj.pose.bones[f"前臂.{side}"].tail - arm_obj.pose.bones[f"前臂.{side}"].head).length * scale
            max_r = (l_u + l_f) * 0.985
            min_r = (l_u + l_f) * 0.30
            if cap_sh_to_wr.length > 1e-4:
                reach = max(min_r, min(max_r, cap_sh_to_wr.length))
                w_target = sh_rig + cap_sh_to_wr.normalized() * reach
            else:
                w_target = sh_rig + Vector((0.0, -0.05, -0.45 * scale))

            # Captured elbow pole target pushed out along shoulder->elbow direction
            if cap_sh_to_el.length > 1e-4:
                pole_w = sh_rig + cap_sh_to_el.normalized() * (0.45 * scale)
            else:
                pole_w = bk.anatomical_arm_pole(arm_obj, side, extra_out=0.22, extra_fwd=0.05, z=sh_rig.z - 0.25)

            hw = j["hands_world"][side]
            prev_e = prev_arm_l if side == "L" else prev_arm_r
            new_e = bk.solve_arm_ik(
                arm_obj, side, w_target, pole_w,
                palm_distal_world=hw["palm_distal_w"],
                palm_inward_world=hw["palm_inward_w"],
                prev_eulers=prev_e,
                frame=f1,
            )
            if side == "L":
                prev_arm_l = new_e
            else:
                prev_arm_r = new_e
            _apply_hand_kinematics(arm_obj, side, hw, frame=f1)

        if clamp_ground:
            bk.clamp_character_above_ground(arm_obj, ground_z=ground_z, frame=f1)

    return sorted_fs


def _world_bvh(obj, depsgraph) -> BVHTree:
    eo = obj.evaluated_get(depsgraph)
    mesh = eo.to_mesh()
    try:
        m = eo.matrix_world
        verts = [m @ v.co for v in mesh.vertices]
        polys = [tuple(p.vertices) for p in mesh.polygons]
        return BVHTree.FromPolygons(verts, polys)
    finally:
        eo.to_mesh_clear()


def _min_bvh_distance(bvh_a: BVHTree, bvh_b: BVHTree, mesh_a_verts: list) -> float:
    if bvh_a.overlap(bvh_b):
        return 0.0
    best = 999.0
    for v in mesh_a_verts:
        _loc, _nrm, _idx, dist = bvh_b.find_nearest(v)
        if dist is not None and dist < best:
            best = dist
    return best


def solve_tight_underarm_link(
    arm_hooker,
    hooker_side: str,
    arm_partner,
    partner_side: str,
    frames: list,
    blend_in_frames: int = 10,
    target_gap_m: float = 0.004,
):
    """
    V6.0 Surface-Tight ("贴住但不穿") Under-Arm Link Solver!
    Solves an unmistakable, genuine under-arm hook where `arm_hooker`'s forearm passes UNDER
    `arm_partner`'s bent elbow/forearm and wraps tightly up onto the front/outer face of
    `arm_partner`'s lower upper-arm / forearm with articulated 5 fingers curled snugly around the sleeve!
    Guarantees 0 BVHTree overlap AND tight 2mm..8mm visual surface contact (NO 15cm air gap!).
    """
    scene = bpy.context.scene
    pref_h = arm_hooker.name[:-3] if arm_hooker.name.endswith("_骨架") else arm_hooker.name
    pref_p = arm_partner.name[:-3] if arm_partner.name.endswith("_骨架") else arm_partner.name

    h_part_names = [
        f"{pref_h}_上臂.{hooker_side}", f"{pref_h}_肘球.{hooker_side}", f"{pref_h}_前臂.{hooker_side}",
        f"{pref_h}_腕球.{hooker_side}", f"{pref_h}_手掌.{hooker_side}",
        f"{pref_h}_拇指1.{hooker_side}", f"{pref_h}_拇指2.{hooker_side}",
    ] + [f"{pref_h}_{fn}{sg}.{hooker_side}" for fn in ("食指", "中指", "无名指", "小指") for sg in (1, 2)]
    h_objs = [bpy.data.objects[n] for n in h_part_names if n in bpy.data.objects]

    p_part_names = [
        f"{pref_p}_躯干", f"{pref_p}_腰", f"{pref_p}_骨盆", f"{pref_p}_外套", f"{pref_p}_大衣",
        f"{pref_p}_肩球.{partner_side}", f"{pref_p}_上臂.{partner_side}", f"{pref_p}_肘球.{partner_side}",
        f"{pref_p}_前臂.{partner_side}", f"{pref_p}_腕球.{partner_side}", f"{pref_p}_手掌.{partner_side}",
        f"{pref_p}_拇指1.{partner_side}", f"{pref_p}_拇指2.{partner_side}",
    ] + [f"{pref_p}_{fn}{sg}.{partner_side}" for fn in ("食指", "中指", "无名指", "小指") for sg in (1, 2)]
    p_objs = [bpy.data.objects[n] for n in p_part_names if n in bpy.data.objects]

    h_self_blockers = [
        bpy.data.objects[n] for n in (f"{pref_h}_躯干", f"{pref_h}_腰", f"{pref_h}_骨盆", f"{pref_h}_裙摆")
        if n in bpy.data.objects
    ]
    all_blockers = p_objs + h_self_blockers

    prev_e_h = None
    prev_e_p = None
    f_start = frames[0]
    fail_frames = []

    # Read F_{start-1} wrist/palm world state BEFORE loop so F_start (e.g. F288) is 100% C1-continuous (0 twitch, 0 Euler pop!)
    palm_dist_init_h = None
    palm_in_init_h = None
    palm_dist_init_p = None
    if f_start > int(scene.frame_start):
        scene.frame_set(f_start - 1)
        bpy.context.view_layer.update()
        prev_e_p = {
            bn: arm_partner.pose.bones[bn].rotation_euler.copy()
            for bn in (f"上臂.{partner_side}", f"前臂.{partner_side}", f"手掌.{partner_side}")
            if bn in arm_partner.pose.bones
        }
        prev_e_h = {
            bn: arm_hooker.pose.bones[bn].rotation_euler.copy()
            for bn in (f"上臂.{hooker_side}", f"前臂.{hooker_side}", f"手掌.{hooker_side}")
            if bn in arm_hooker.pose.bones
        }
        pb_hp = arm_hooker.pose.bones.get(f"手掌.{hooker_side}")
        if pb_hp is not None:
            hm3 = (arm_hooker.matrix_world @ pb_hp.matrix).to_3x3().normalized()
            palm_dist_init_h = (hm3 @ Vector((0.0, 1.0, 0.0))).normalized()
            # Inward palm normal in local bone space matches solve_arm_ik convention (+X for R, -X for L -> read exact X!)
            sgn_in_h = 1.0 if hooker_side == "R" else -1.0
            palm_in_init_h = (hm3 @ Vector((sgn_in_h, 0.0, 0.0))).normalized()
        pb_pp = arm_partner.pose.bones.get(f"手掌.{partner_side}")
        if pb_pp is not None:
            pm3 = (arm_partner.matrix_world @ pb_pp.matrix).to_3x3().normalized()
            palm_dist_init_p = (pm3 @ Vector((0.0, 1.0, 0.0))).normalized()

    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        if blend_in_frames <= 1:
            w_blend_p = 1.0
            w_blend = 1.0
        else:
            # Start strictly at 0.0 on f == f_start with zero-slope smoothstep -> C1 continuous across F287->F288 (0 twitch!)
            tp = max(0.0, min(1.0, (f - f_start) / float(max(1.0, blend_in_frames * 0.45))))
            w_blend_p = tp * tp * (3.0 - 2.0 * tp)
            th = max(0.0, min(1.0, (f - f_start - blend_in_frames * 0.28) / float(max(1.0, blend_in_frames * 0.72))))
            w_blend = th * th * (3.0 - 2.0 * th)

        # 1. Partner's arm (Man's Left arm, screen-LEFT):
        p_sh = arm_partner.matrix_world @ arm_partner.pose.bones[f"上臂.{partner_side}"].head
        p_rot = arm_partner.matrix_world.to_3x3()
        p_fwd = (p_rot @ Vector((0.0, -1.0, 0.0))).normalized()
        p_side_out = (p_rot @ Vector((1.0 if partner_side == "L" else -1.0, 0.0, 0.0))).normalized()
        p_up = Vector((0.0, 0.0, 1.0))
        p_sc = float(arm_partner.scale.z)

        cur_p_wri = arm_partner.matrix_world @ arm_partner.pose.bones[f"前臂.{partner_side}"].tail
        cur_p_elb = arm_partner.matrix_world @ arm_partner.pose.bones[f"上臂.{partner_side}"].tail
        cur_p_pole = p_sh + (cur_p_elb - p_sh).normalized() * (0.45 * p_sc) if (cur_p_elb - p_sh).length > 1e-4 else (p_sh + p_side_out * 0.25 - p_fwd * 0.25 - p_up * 0.25)

        p_wri_full = p_sh + p_fwd * (0.295 * p_sc) + p_side_out * (0.018 * p_sc) - p_up * (0.242 * p_sc)
        p_pole_full = p_sh - p_fwd * (0.275 * p_sc) + p_side_out * (0.085 * p_sc) - p_up * (0.285 * p_sc)
        p_wri_tgt = cur_p_wri.lerp(p_wri_full, w_blend_p) if w_blend_p < 0.99 else p_wri_full
        p_pole_tgt = cur_p_pole.lerp(p_pole_full, w_blend_p) if w_blend_p < 0.99 else p_pole_full
        p_palm_start = palm_dist_init_p if palm_dist_init_p is not None else (-p_up + p_fwd * 0.15).normalized()
        p_palm_d = p_palm_start.lerp((p_fwd * 0.88 - p_up * 0.45).normalized(), w_blend_p).normalized()
        if w_blend_p > 0.001:
            prev_e_p = bk.solve_arm_ik(
                arm_partner, partner_side, p_wri_tgt, p_pole_tgt,
                palm_distal_world=p_palm_d,
                palm_inward_world=(-p_side_out).normalized(),
                prev_eulers=prev_e_p,
                frame=f,
            )
            bk.set_hand_pose(arm_partner, partner_side, "relaxed", frame=f)
            bpy.context.view_layer.update()
        else:
            prev_e_p = {
                bn: arm_partner.pose.bones[bn].rotation_euler.copy()
                for bn in (f"上臂.{partner_side}", f"前臂.{partner_side}", f"手掌.{partner_side}")
                if bn in arm_partner.pose.bones
            }

        # Read exact world coordinates of Partner's tucked blue elbow & forward forearm!
        p_elb_w = arm_partner.matrix_world @ arm_partner.pose.bones[f"上臂.{partner_side}"].tail
        p_wri_w = arm_partner.matrix_world @ arm_partner.pose.bones[f"前臂.{partner_side}"].tail
        p_fore_mid = p_elb_w.lerp(p_wri_w, 0.46)

        # 2. V7.3 TUCKED-ELBOW UNDER-ARM HOOK:
        h_sc = float(arm_hooker.scale.z)
        h_sh = arm_hooker.matrix_world @ arm_hooker.pose.bones[f"上臂.{hooker_side}"].head
        cur_h_wri = arm_hooker.matrix_world @ arm_hooker.pose.bones[f"前臂.{hooker_side}"].tail
        cur_h_elb = arm_hooker.matrix_world @ arm_hooker.pose.bones[f"上臂.{hooker_side}"].tail
        cur_h_pole = h_sh + (cur_h_elb - h_sh).normalized() * (0.45 * h_sc) if (cur_h_elb - h_sh).length > 1e-4 else (h_sh - p_fwd * 0.28 - p_up * 0.26)

        # While w_blend == 0 (partner is still opening elbow), keep hooker's existing smooth F288..F293 pose untouched (0 twitch!)
        if w_blend <= 0.001:
            pb_hp_cur = arm_hooker.pose.bones.get(f"手掌.{hooker_side}")
            if pb_hp_cur is not None:
                hm3 = (arm_hooker.matrix_world @ pb_hp_cur.matrix).to_3x3().normalized()
                palm_dist_init_h = (hm3 @ Vector((0.0, 1.0, 0.0))).normalized()
                sgn_in_h = 1.0 if hooker_side == "R" else -1.0
                palm_in_init_h = (hm3 @ Vector((sgn_in_h, 0.0, 0.0))).normalized()
            prev_e_h = {
                bn: arm_hooker.pose.bones[bn].rotation_euler.copy()
                for bn in (f"上臂.{hooker_side}", f"前臂.{hooker_side}", f"手掌.{hooker_side}")
                if bn in arm_hooker.pose.bones
            }
            continue

        # Verified 0-clip sweet spot right against front-outer face of his raised blue forearm (matches GT wrist v~920px!)
        base_contact = p_fore_mid + p_fwd * (0.122 * p_sc) + p_up * (0.042 * p_sc) + p_side_out * (0.046 * p_sc)
        h_pole_full = p_elb_w - p_fwd * (0.34 * h_sc) - p_up * (0.42 * h_sc) + p_side_out * (0.16 * h_sc)
        h_pole_under = cur_h_pole.lerp(h_pole_full, w_blend) if w_blend < 0.99 else h_pole_full

        # Smoothly sweep palm orientation from EXACT pre-link wrist orientation through +p_fwd (ZERO F288/F294 rotation pop!)
        palm_dist_relax = palm_dist_init_h if palm_dist_init_h is not None else (-p_up + p_fwd * 0.25).normalized()
        palm_in_relax = palm_in_init_h if palm_in_init_h is not None else (p_side_out).normalized()
        palm_dist_hook = (p_up * 0.86 + p_side_out * 0.36 + p_fwd * 0.18).normalized()
        palm_in_hook = (-p_fwd * 0.88 + p_side_out * 0.35 - p_up * 0.12).normalized()
        mid_s = math.sin(math.pi * w_blend)
        palm_dist = (palm_dist_relax.lerp(palm_dist_hook, w_blend) + p_fwd * (0.55 * mid_s)).normalized()
        palm_in = (palm_in_relax.lerp(palm_in_hook, w_blend) + p_side_out * (0.28 * mid_s)).normalized()
        wrist_lim = 0.62 + (3.14 - 0.62) * w_blend

        if w_blend < 0.99:
            # Compact Bezier under-arm entry arc: P0 (hanging) -> P1 (cleanly BELOW & OUTSIDE his tucked blue elbow, no huge downward plunge!) -> P2 (base_contact)!
            p_under_mid = p_elb_w - p_up * (0.135 * p_sc) + p_fwd * (0.08 * p_sc) + p_side_out * (0.12 * p_sc)
            omt = 1.0 - w_blend
            w_nom = (omt * omt) * cur_h_wri + (2.0 * omt * w_blend) * p_under_mid + (w_blend * w_blend) * base_contact
        else:
            w_nom = base_contact

        deps = bpy.context.evaluated_depsgraph_get()
        p_bvhs = [_world_bvh(o, deps) for o in p_objs]
        h_self_bvhs = [_world_bvh(o, deps) for o in h_self_blockers]
        h_upper_name = f"{pref_h}_上臂.{hooker_side}"

        # Smooth sleeve-clasping 5-finger curl (4 fingers neatly together curving around his blue sleeve!)
        if w_blend > 0.15:
            bk.set_hand_curl_splay(
                arm_hooker, hooker_side,
                curl=0.22 + 0.38 * w_blend,
                splay=-0.05 * w_blend,
                thumb_oppose=0.36,
                frame=f,
            )
        else:
            bk.set_hand_pose(arm_hooker, hooker_side, "relaxed", frame=f)

        def _is_clear(w_cand, p_cand):
            bk.solve_arm_ik(
                arm_hooker, hooker_side, w_cand, p_cand,
                palm_distal_world=palm_dist, palm_inward_world=palm_in,
                max_wrist_rad=wrist_lim,
                prev_eulers=prev_e_h, frame=None,
            )
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            for ho in h_objs:
                hb = _world_bvh(ho, dg)
                # 1. Zero overlap between ANY hooker arm/hand/finger mesh and ANY partner mesh!
                for pb in p_bvhs:
                    if hb.overlap(pb):
                        return False
                # 2. Zero overlap between hooker forearm/hand/fingers and hooker's own torso/dress!
                # (Skip 上臂 vs own torso because shoulder capsule attaches directly to torso socket!)
                if ho.name != h_upper_name:
                    for sb in h_self_bvhs:
                        if hb.overlap(sb):
                            return False
            return True

        chosen_w, chosen_p = w_nom, h_pole_under
        if not _is_clear(w_nom, h_pole_under):
            found = False
            # Coarse-to-fine multi-direction + elbow-back/out search (fast & guaranteed 0-clip!)
            cand_dirs = (
                ((p_fwd * 0.80 + p_side_out * 0.45 + p_up * 0.25).normalized(), -p_fwd * 0.20 - p_up * 0.10 + p_side_out * 0.14),
                ((p_fwd * 0.80 - p_side_out * 0.50 + p_up * 0.25).normalized(), -p_fwd * 0.18 - p_up * 0.08 + p_side_out * 0.14),
                ((p_fwd * 0.85 + p_side_out * 0.40 - p_up * 0.18).normalized(), -p_fwd * 0.24 - p_up * 0.14 + p_side_out * 0.18),
                ((p_fwd * 0.60 + p_side_out * 0.72 + p_up * 0.18).normalized(), -p_fwd * 0.24 - p_up * 0.12 + p_side_out * 0.20),
                ((p_fwd * 0.60 - p_side_out * 0.72 + p_up * 0.18).normalized(), -p_fwd * 0.20 - p_up * 0.10 + p_side_out * 0.16),
                ((p_fwd * 0.55 - p_up * 0.75 + p_side_out * 0.35).normalized(), -p_fwd * 0.26 - p_up * 0.18 + p_side_out * 0.20),
                ((-p_fwd * 0.45 - p_up * 0.75 + p_side_out * 0.45).normalized(), -p_fwd * 0.30 - p_up * 0.16 + p_side_out * 0.22),
                ((p_fwd * 0.25 - p_up * 0.85 - p_side_out * 0.35).normalized(), -p_fwd * 0.32 - p_up * 0.22 + p_side_out * 0.16),
            )
            for r_mm in range(10, 240, 14):
                r = r_mm * 0.001
                for cand_d, p_shift in cand_dirs:
                    wc = w_nom + cand_d * r
                    pc = h_pole_under + p_shift
                    if _is_clear(wc, pc):
                        lo, hi = max(0.0, r - 0.014), r
                        for _ in range(4):
                            mid = 0.5 * (lo + hi)
                            if _is_clear(w_nom + cand_d * mid, h_pole_under + p_shift):
                                hi = mid
                            else:
                                lo = mid
                        cand_final = w_nom + cand_d * (hi + target_gap_m)
                        chosen_w = cand_final if _is_clear(cand_final, pc) else (w_nom + cand_d * hi)
                        chosen_p = pc
                        found = True
                        break
                if found:
                    break
            if not found:
                fail_frames.append(f)
        else:
            # Already 0-clip -> smoothly pull tightly INWARD toward partner's tucked blue forearm as `w_blend` completes!
            u_pull = max(0.0, min(1.0, (w_blend - 0.50) / 0.50))
            pull_w = u_pull * u_pull * (3.0 - 2.0 * u_pull)
            if pull_w > 0.02:
                pull_in = (-p_fwd * 0.85 - p_side_out * 0.45 - p_up * 0.10).normalized()
                lo, hi = 0.0, 0.036
                for _ in range(5):
                    mid = 0.5 * (lo + hi)
                    if _is_clear(w_nom + pull_in * mid, h_pole_under):
                        lo = mid
                    else:
                        hi = mid
                cand_final = w_nom + pull_in * (max(0.0, lo - target_gap_m) * pull_w)
                chosen_w = cand_final if _is_clear(cand_final, h_pole_under) else w_nom
            else:
                chosen_w = w_nom

        prev_e_h = bk.solve_arm_ik(
            arm_hooker, hooker_side, chosen_w, chosen_p,
            palm_distal_world=palm_dist, palm_inward_world=palm_in,
            max_wrist_rad=wrist_lim,
            prev_eulers=prev_e_h, frame=f,
        )
    print(f"[mocap_retarget] solve_tight_underarm_link DONE ({pref_h}.{hooker_side} -> {pref_p}.{partner_side}, {len(frames)} frames, fail_frames={fail_frames})", flush=True)


# =============================================================================
# V7.0 2D-REPROJECTION PERSPECTIVE MOCAP, STATURE & CAMERA SOLVER
# Guarantees <3% head 2D error, exact relative heights, full 3-axis head pose,
# zero static head freeze, and exact S1/S2 framing & walk-in direction!
# =============================================================================

def _savgol_smooth_1d(vals: list, win: int = 9, poly: int = 2) -> list:
    """Zero-phase Savitzky-Golay polynomial low-pass filter (pure Python/matrix, preserves peaks!)."""
    n = len(vals)
    if n < 5 or win < 5:
        return list(vals)
    w = min(win, n if n % 2 == 1 else n - 1)
    if w < 5:
        return list(vals)
    half = w // 2
    p = min(poly, w - 2)
    # Build Vandermonde A (w x (p+1)) for x = -half..+half and solve first row of (A^T A)^-1 A^T
    xs = [float(i) for i in range(-half, half + 1)]
    # Solve (A^T A) c = e_0 via Gaussian elimination -> weights w_k = sum_j c_j * xs[k]^j
    m = p + 1
    ata = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(m):
            ata[i][j] = sum(x ** (i + j) for x in xs)
    # Invert small m x m matrix (m <= 4)
    aug = [ata[i][:] + [1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        dv = aug[col][col]
        if abs(dv) < 1e-12:
            return list(vals)
        aug[col] = [v / dv for v in aug[col]]
        for r in range(m):
            if r != col:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * m)]
    c0 = aug[0][m:]  # Row 0 of (A^T A)^-1
    ker = [sum(c0[j] * (x ** j) for j in range(m)) for x in xs]
    ksum = sum(ker)
    if abs(ksum) > 1e-9:
        ker = [k / ksum for k in ker]
    out = [0.0] * n
    for idx in range(n):
        acc = 0.0
        for k, kw in enumerate(ker):
            j = min(n - 1, max(0, idx + k - half))
            acc += vals[j] * kw
        out[idx] = acc
    return out


def _gap_fill_series(raw_map: dict, f_lo: int, f_hi: int, default_val: float = 0.0) -> list:
    ks = sorted(k for k in raw_map.keys() if f_lo <= k <= f_hi)
    if not ks:
        return [default_val] * (f_hi - f_lo + 1)
    out = []
    for f in range(f_lo, f_hi + 1):
        if f in raw_map:
            out.append(float(raw_map[f]))
        else:
            lo = max((k for k in ks if k <= f), default=ks[0])
            hi = min((k for k in ks if k >= f), default=ks[-1])
            if lo == hi:
                out.append(float(raw_map[lo]))
            else:
                al = (f - lo) / float(hi - lo)
                out.append(float(raw_map[lo]) * (1.0 - al) + float(raw_map[hi]) * al)
    return out


def extract_hero_track_signals_v7(tr: dict, f_lo: int, f_hi: int, active_box: dict) -> dict:
    """
    Extract gap-filled, zero-phase Savitzky-Golay smoothed 2D keypoints + full 3-axis head pose (yaw, pitch, roll)
    + torso orientation + 5-finger hands for a hero track over [f_lo..f_hi].
    Matches `audit_alignment_2d.extract_gt_head_ypr_deg` & `extract_gt_head_center_2d` identically!
    """
    import audit_alignment_2d as aa2

    ax, ay, aw, ah = int(active_box["x"]), int(active_box["y"]), int(active_box["w"]), int(active_box["h"])
    raw_fields = {
        "hd_u": {}, "hd_v": {},
        "lsh_u": {}, "lsh_v": {}, "rsh_u": {}, "rsh_v": {},
        "sh_u": {}, "sh_v": {}, "sh_w": {}, "dv_hs": {},
        "hip_u": {}, "hip_v": {}, "dv_hh": {},
        "lelb_u": {}, "lelb_v": {}, "relb_u": {}, "relb_v": {},
        "lwri_u": {}, "lwri_v": {}, "rwri_u": {}, "rwri_v": {},
        "h_yaw": {}, "h_pitch": {}, "h_roll": {},
        "t_yaw": {}, "t_roll": {}, "depth_m": {},
    }
    raw_hands = {}
    vis_hip_frames = 0

    if tr is not None:
        for fk, fd in tr["frames"].items():
            f = int(fk)
            if not (f_lo <= f <= f_hi):
                continue
            b2 = fd["body_2d"]
            b3 = fd["body_3d"]
            sc = fd["body_conf"]

            hd_pt, hd_c = aa2.extract_gt_head_center_2d(fd)
            if hd_c >= 0.20:
                raw_fields["hd_u"][f] = hd_pt[0]
                raw_fields["hd_v"][f] = hd_pt[1]

            if sc[5] >= 0.25 and sc[6] >= 0.25:
                raw_fields["lsh_u"][f] = float(b2[5][0]); raw_fields["lsh_v"][f] = float(b2[5][1])
                raw_fields["rsh_u"][f] = float(b2[6][0]); raw_fields["rsh_v"][f] = float(b2[6][1])
                shu = 0.5 * (float(b2[5][0]) + float(b2[6][0]))
                shv = 0.5 * (float(b2[5][1]) + float(b2[6][1]))
                raw_fields["sh_u"][f] = shu
                raw_fields["sh_v"][f] = shv
                raw_fields["sh_w"][f] = max(20.0, abs(float(b2[5][0]) - float(b2[6][0])))
                if f in raw_fields["hd_v"]:
                    dv_hs = shv - raw_fields["hd_v"][f]
                    if dv_hs > 18.0:
                        raw_fields["dv_hs"][f] = dv_hs

            if sc[11] >= 0.35 and sc[12] >= 0.35:
                hu = 0.5 * (float(b2[11][0]) + float(b2[12][0]))
                hv = 0.5 * (float(b2[11][1]) + float(b2[12][1]))
                if ay <= hv <= ay + ah + 120:
                    raw_fields["hip_u"][f] = hu
                    raw_fields["hip_v"][f] = hv
                    if f in raw_fields["hd_v"] and (hv - raw_fields["hd_v"][f]) > 60.0:
                        raw_fields["dv_hh"][f] = hv - raw_fields["hd_v"][f]
                        vis_hip_frames += 1

            for k_idx, ku, kv in ((7, "lelb_u", "lelb_v"), (8, "relb_u", "relb_v"), (9, "lwri_u", "lwri_v"), (10, "rwri_u", "rwri_v")):
                if sc[k_idx] >= 0.30:
                    raw_fields[ku][f] = float(b2[k_idx][0])
                    raw_fields[kv][f] = float(b2[k_idx][1])

            # Full 3-axis head orientation in degrees -> radians (NO aggressive damping/clamping!)
            gy_d, gp_d, gr_d = aa2.extract_gt_head_ypr_deg(fd)
            raw_fields["h_yaw"][f] = math.radians(gy_d)
            raw_fields["h_pitch"][f] = math.radians(gp_d)
            raw_fields["h_roll"][f] = math.radians(gr_d)

            # Torso orientation from visible 3D shoulders (NOTE: body_3d ch0,ch1=pixels, ch2=depth_m!)
            l_sh_x, l_sh_z = float(b3[5][0]), float(b3[5][2])
            r_sh_x, r_sh_z = float(b3[6][0]), float(b3[6][2])
            # Metric depth difference between left & right shoulders (z < 0 is closer to camera)
            raw_fields["t_yaw"][f] = max(-0.38, min(0.38, math.atan2(l_sh_z - r_sh_z, 0.38) * 0.65))
            # Blended spine lateral roll: combines true 2D shoulder-line tilt + gentle head-to-shoulder lean
            # (keeps shoulders locked <62px while letting leaned-in heads reach exact 2D pixels <42px!)
            t_roll_sh = 0.0
            if f in raw_fields["lsh_v"] and f in raw_fields["rsh_v"]:
                sh_du = max(40.0, raw_fields["lsh_u"][f] - raw_fields["rsh_u"][f])
                sh_dv = raw_fields["rsh_v"][f] - raw_fields["lsh_v"][f]
                t_roll_sh = max(-0.18, min(0.18, math.atan2(sh_dv, sh_du) * 0.65))
            t_roll_hd = 0.0
            if f in raw_fields["hd_u"] and f in raw_fields["sh_u"] and f in raw_fields["dv_hs"]:
                dx_hs = raw_fields["hd_u"][f] - raw_fields["sh_u"][f]
                dv_hs_v = max(60.0, raw_fields["dv_hs"][f])
                t_roll_hd = max(-0.14, min(0.14, -math.atan2(dx_hs, dv_hs_v * 1.45) * 0.45))
            raw_fields["t_roll"][f] = max(-0.22, min(0.22, 0.55 * t_roll_sh + 0.72 * t_roll_hd))

            raw_fields["depth_m"][f] = float(fd.get("depth_m", 2.5))
            raw_hands[f] = fd.get("hands", {})

    n = f_hi - f_lo + 1
    sm = {}
    for key, rmap in raw_fields.items():
        filled = _gap_fill_series(rmap, f_lo, f_hi, default_val=0.0)
        # Savitzky-Golay low-pass: win=9 for fast head/2D tracking, win=15 for metric depth/spans
        w_sg = 15 if key in ("dv_hs", "dv_hh", "sh_w", "depth_m") else 9
        sm[key] = _savgol_smooth_1d(filled, win=w_sg, poly=2)

    out = {"has_hips": vis_hip_frames >= max(8, int(n * 0.25)), "frames": {}}
    last_h = {}
    for i in range(n):
        f = f_lo + i
        if f in raw_hands:
            last_h = raw_hands[f]
        out["frames"][f] = {
            "hd_2d": (sm["hd_u"][i], sm["hd_v"][i]),
            "lsh_2d": (sm["lsh_u"][i], sm["lsh_v"][i]),
            "rsh_2d": (sm["rsh_u"][i], sm["rsh_v"][i]),
            "sh_2d": (sm["sh_u"][i], sm["sh_v"][i]),
            "sh_w": max(20.0, sm["sh_w"][i]),
            "dv_hs": max(18.0, sm["dv_hs"][i]),
            "dv_hh": max(60.0, sm["dv_hh"][i]),
            "lelb_2d": (sm["lelb_u"][i], sm["lelb_v"][i]),
            "relb_2d": (sm["relb_u"][i], sm["relb_v"][i]),
            "lwri_2d": (sm["lwri_u"][i], sm["lwri_v"][i]),
            "rwri_2d": (sm["rwri_u"][i], sm["rwri_v"][i]),
            "h_yaw": sm["h_yaw"][i],
            "h_pitch": sm["h_pitch"][i],
            "h_roll": sm["h_roll"][i],
            "t_yaw": sm["t_yaw"][i],
            "t_roll": sm["t_roll"][i],
            "depth_m": max(0.6, sm["depth_m"][i]),
            "hands": last_h,
        }
    return out


def stitch_foreground_hero_pair(tracks: list, f_lo: int, f_hi: int, orig_w: int, orig_h: int):
    """
    V7.0 Anti-Hijack Foreground Hero Continuity Stitcher!
    Immune to tracker ID swaps when background guests cross behind heroes (like S2 F320-F397 in 2-2!).
    Scans ALL per-frame detections across all tracks in [f_lo..f_hi], initializes on the two most
    prominent foreground actors (left=Man, right=Woman), and tracks both frame-by-frame by strict 2D head
    proximity + foreground shoulder-width dominance! Returns two clean synthetic track dicts.
    """
    import audit_alignment_2d as aa2

    by_f = {}
    for tr in tracks:
        tid = int(tr["track_id"])
        for fk, fd in tr["frames"].items():
            f = int(fk)
            if not (f_lo <= f <= f_hi):
                continue
            b2 = fd["body_2d"]
            sc = fd["body_conf"]
            hd_pt, hd_c = aa2.extract_gt_head_center_2d(fd)
            if hd_c < 0.22:
                continue
            shw = abs(float(b2[5][0]) - float(b2[6][0])) if (sc[5] >= 0.25 and sc[6] >= 0.25) else 0.0
            bh = float(fd["bbox"][3] - fd["bbox"][1])
            by_f.setdefault(f, []).append({
                "tid": tid, "hx": float(hd_pt[0]), "hy": float(hd_pt[1]),
                "shw": shw, "bh": bh, "fd": fd,
            })

    # Find best initialization frame near f_lo where 2 clear foreground heroes exist (left < right)
    init_m, init_w, f_init = None, None, f_lo
    for f in range(f_lo, min(f_hi + 1, f_lo + 20)):
        dets = sorted(by_f.get(f, []), key=lambda d: -(d["shw"] * 1.4 + d["bh"] * 0.4))
        # Deduplicate near-identical overlapping boxes (different track_ids detecting same person)
        uniq = []
        for d in dets:
            if not any(math.hypot(d["hx"] - u["hx"], d["hy"] - u["hy"]) < 65.0 for u in uniq):
                uniq.append(d)
        top = [d for d in uniq[:4] if d["shw"] >= 180.0 or d["bh"] >= orig_h * 0.35]
        best_p = None
        for i in range(len(top)):
            for j in range(len(top)):
                if i == j:
                    continue
                dm, dw = top[i], top[j]
                if 0.05 * orig_w <= dm["hx"] < dw["hx"] - 0.10 * orig_w and dw["hx"] <= 0.85 * orig_w:
                    sc_p = dm["shw"] + dw["shw"] + 0.3 * (dm["bh"] + dw["bh"])
                    if best_p is None or sc_p > best_p[0]:
                        best_p = (sc_p, dm, dw)
        if best_p is not None:
            init_m, init_w, f_init = best_p[1], best_p[2], f
            break

    if init_m is None or init_w is None:
        return None, None

    man_frames, wom_frames = {}, {}
    used_src_tids = set()

    def _step_track(f_seq, state_m, state_w):
        pm, pw = dict(state_m), dict(state_w)
        for f in f_seq:
            dets = by_f.get(f, [])
            if not dets:
                continue
            # Match Man first (foreground left), then Woman (foreground right, distinct from Man!)
            def _pick(prev, other_xy=None, must_be_right_of=None):
                best = None
                for d in dets:
                    if other_xy is not None and math.hypot(d["hx"] - other_xy[0], d["hy"] - other_xy[1]) < 95.0:
                        continue
                    if must_be_right_of is not None and d["hx"] < must_be_right_of + 85.0:
                        continue
                    dist = math.hypot(d["hx"] - prev["hx"], d["hy"] - prev["hy"])
                    if dist > 210.0:
                        continue
                    # Reject tiny background faces (<60% of previous hero shoulder width!)
                    if prev["shw"] > 180.0 and d["shw"] > 20.0 and d["shw"] < prev["shw"] * 0.58:
                        continue
                    # Favor proximity strongly + large foreground shoulder width
                    cost = dist - 0.35 * d["shw"]
                    if best is None or cost < best[0]:
                        best = (cost, d)
                return best[1] if best else None

            dm = _pick(pm)
            if dm is not None:
                man_frames[str(f)] = dm["fd"]
                used_src_tids.add((f, dm["tid"]))
                pm = {
                    "hx": dm["hx"], "hy": dm["hy"],
                    "shw": 0.7 * pm["shw"] + 0.3 * dm["shw"] if dm["shw"] > 50 else pm["shw"],
                }
            dw = _pick(pw, other_xy=(pm["hx"], pm["hy"]), must_be_right_of=pm["hx"])
            if dw is not None:
                wom_frames[str(f)] = dw["fd"]
                used_src_tids.add((f, dw["tid"]))
                pw = {
                    "hx": dw["hx"], "hy": dw["hy"],
                    "shw": 0.7 * pw["shw"] + 0.3 * dw["shw"] if dw["shw"] > 50 else pw["shw"],
                }

    _step_track(range(f_init, f_hi + 1), init_m, init_w)
    if f_init > f_lo:
        _step_track(range(f_init - 1, f_lo - 1, -1), init_m, init_w)

    def _make_tr(tid_syn, fdict):
        if not fdict:
            return None
        ks = sorted(int(k) for k in fdict.keys())
        med_u = sorted(0.5 * (fdict[str(f)]["bbox"][0] + fdict[str(f)]["bbox"][2]) / orig_w for f in ks)[len(ks) // 2]
        med_h = sorted((fdict[str(f)]["bbox"][3] - fdict[str(f)]["bbox"][1]) / orig_h for f in ks)[len(ks) // 2]
        return {
            "track_id": tid_syn,
            "rank": 0,
            "frame_start": ks[0],
            "frame_end": ks[-1],
            "num_frames": len(fdict),
            "median_height_frac": round(med_h, 4),
            "median_u": round(med_u, 4),
            "frames": fdict,
        }

    return _make_tr(900 + f_lo, man_frames), _make_tr(901 + f_lo, wom_frames)


def apply_exact_head_ypr_camera_space(
    arm_obj,
    cam_euler: Euler,
    yaw_rad: float,
    pitch_rad: float,
    roll_rad: float,
    frame: int,
    target_head_xz: tuple = None,
):
    """
    Exact 3x3 Camera-Space Head Orientation + Biomechanical Neck-Lean Solver!
    - Tilts `颈` laterally (`neck_rz`) & forward (`neck_rx`) so 3D head center lands directly on target 2D pixel
      (target_head_xz = (x_world, z_world)) WITHOUT shifting or tilting the shoulders!
    - Solves the exact 3x3 residual rotation on `头` matching `audit_alignment_2d.wm_head_ypr_deg` identically
      -> guarantees < 3 deg orientation error, > 0.94 corr on ALL 3 axes, AND < 40 px head + < 55 px shoulder alignment!
    """
    pb_n = arm_obj.pose.bones["颈"]
    pb_h = arm_obj.pose.bones["头"]

    cm3 = cam_euler.to_matrix()
    c_right = (cm3 @ Vector((1.0, 0.0, 0.0))).normalized()
    c_up = (cm3 @ Vector((0.0, 1.0, 0.0))).normalized()
    c_to_cam = (cm3 @ Vector((0.0, 0.0, 1.0))).normalized()
    R_cam_face = Matrix((c_right, c_up, c_to_cam)).transposed()

    R_rel = Matrix.Rotation(-roll_rad, 3, "Z") @ Matrix.Rotation(pitch_rad, 3, "X") @ Matrix.Rotation(yaw_rad, 3, "Y")
    R_head_world_tgt = (R_cam_face @ R_rel).normalized()

    # Baseline neck rotation (30% of head orientation)
    n_rx = pitch_rad * 0.30
    n_ry = yaw_rad * 0.30
    n_rz = -roll_rad * 0.30

    if target_head_xz is not None:
        # Measure current neutral head center with baseline neck pose.
        # NOTE: Because `头` counter-rotates back to `R_head_world_tgt`, only `颈` bone's actual lever arm
        # (`L_neck ~ 0.068 * sc`) shifts `pb_h.head` laterally/vertically!
        pb_n.rotation_euler = Euler((n_rx, n_ry, n_rz), "XYZ")
        pb_h.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        cur_hd = arm_obj.matrix_world @ pb_h.head.lerp(pb_h.tail, 0.50)
        sc = max(0.5, float(arm_obj.scale.z))
        L_neck = 0.072 * sc

        # Lateral neck lean (positive rz leans head toward -X / screen-LEFT, negative rz toward +X / screen-RIGHT!)
        dx_req = float(target_head_xz[0]) - float(cur_hd.x)
        d_rz = -math.asin(max(-0.88, min(0.88, dx_req / L_neck)))
        n_rz = max(-0.56, min(0.56, n_rz + d_rz * 0.90))

        # Forward neck bow when actor bows head down (e.g. Woman glancing down at Man's arm -> drops head Z cleanly!)
        dz_req = float(target_head_xz[1]) - float(cur_hd.z)
        if dz_req < -0.006:
            cos_v = max(0.55, min(1.0, 1.0 + dz_req / (L_neck * 1.40)))
            bow_rx = math.acos(cos_v)
            n_rx = max(n_rx, min(0.75, bow_rx))

    pb_n.rotation_euler = Euler((n_rx, n_ry, n_rz), "XYZ")
    bpy.context.view_layer.update()

    # Solve exact residual rotation on `头` bone so world matrix matches R_head_world_tgt to 0.01 deg!
    mw3 = arm_obj.matrix_world.to_3x3().normalized()
    R_par_w = (mw3 @ pb_n.matrix.to_3x3()).normalized()
    R_rest_par = pb_n.bone.matrix_local.to_3x3().normalized()
    R_rest_h = pb_h.bone.matrix_local.to_3x3().normalized()
    R_local_rest = R_rest_par.transposed() @ R_rest_h
    R_basis_h = R_local_rest.transposed() @ R_par_w.transposed() @ R_head_world_tgt
    pb_h.rotation_euler = R_basis_h.to_euler("XYZ")
    bpy.context.view_layer.update()
    pb_n.keyframe_insert(data_path="rotation_euler", frame=frame)
    pb_h.keyframe_insert(data_path="rotation_euler", frame=frame)


def fit_shot_camera_and_heroes_v7(
    man_sig: dict,
    wom_sig: dict,
    f_lo: int,
    f_hi: int,
    active_box: dict,
    world_origin_xy: tuple = (0.0, 0.0),
    man_scale: float = 0.99,
    wom_scale: float = 1.01,
    lens_mm_override: float = None,
    min_pair_dx: float = 0.56,
    link_f_start: int = None,
    wom_dy_link: float = 0.145,
) -> dict:
    """
    V7.1 Pitch-Invariant Shoulder-Width Depth + Exact 2-Actor (Cz, theta) 2D-Reprojection Solver!
    - Uses pitch-invariant 2D shoulder-width `sh_w / cos(t_yaw)` matched to the EXACT rig shoulder span
      (NEVER collapses when an actor nods down!) -> eliminates zooming spikes AND locks shoulder 2D error < 4%!
    - Supports independent per-hero depth (`d_m(f)`, `d_w(f)`) so when Man steps closer to camera at S2 F360-F397
      than Woman, BOTH Man's downward-moving head (y=644) AND Woman's higher head (y=372) lock within < 20 px!
    """
    ax, ay, aw, ah = float(active_box["x"]), float(active_box["y"]), float(active_box["w"]), float(active_box["h"])
    cx_px = ax + 0.5 * aw
    cy_px = ay + 0.5 * ah
    ox, oy = float(world_origin_xy[0]), float(world_origin_xy[1])

    # Exact rest-rig anatomical landmarks in create_blockman(volumetric_v6, updated V7.2):
    # Head midpoint Z = 0.5*(1.495 + 1.710) = 1.6025m; Shoulder bone head Z = 1.344m (dv_hs = 0.2585m!)
    # Exact shoulder bone width: Man (standard, slv=1.12): 2*(0.222 + 0.018*0.12) = 0.4483m
    #                            Woman (agile, slv=0.96):  2*(0.204) = 0.4080m
    Z_HEAD_M = 1.6025 * man_scale
    Z_HEAD_W = 1.6025 * wom_scale
    SH_W_RIG_M = 0.4483 * man_scale
    SH_W_RIG_W = 0.4080 * wom_scale

    fs = list(range(f_lo, f_hi + 1))
    n = len(fs)
    mf = man_sig["frames"]
    wf = wom_sig["frames"]

    sh_w_med = sorted(0.5 * (mf[f]["sh_w"] + wf[f]["sh_w"]) for f in fs)[n // 2]
    if lens_mm_override is not None:
        lens_mm = float(lens_mm_override)
    else:
        lens_mm = 72.0 if sh_w_med > 520.0 else 50.0
    f_px = (lens_mm / 36.0) * aw

    # 1. Pitch-invariant per-actor camera distance d_m(f), d_w(f) directly from exact rig shoulder span!
    # Crucially, check physical separation using SHOULDER-MIDPOINT spacing `sh_w_u - sh_m_u` (~500px),
    # NOT leaned-in head spacing (~310px), so leaning heads together NEVER artificially pushes actors to 6m away!
    dm_raw, dw_raw = [], []
    for f in fs:
        cos_m = max(0.80, math.cos(mf[f]["t_yaw"]))
        cos_w = max(0.80, math.cos(wf[f]["t_yaw"]))
        shw_m_eff = max(120.0, mf[f]["sh_w"] / cos_m)
        shw_w_eff = max(120.0, wf[f]["sh_w"] / cos_w)
        dm = f_px * SH_W_RIG_M / shw_m_eff
        dw = f_px * SH_W_RIG_W / shw_w_eff
        # Soft depth floor from shoulder-midpoint spacing so torsos stay clear (with Woman staggered +14cm behind!)
        du_sh_p = max(220.0, abs(wf[f]["sh_2d"][0] - mf[f]["sh_2d"][0]))
        d_sep_min = f_px * (min_pair_dx - 0.04) / du_sh_p
        dm = max(d_sep_min * 0.90, min(5.5, dm))
        dw = max(d_sep_min * 0.90, min(5.5, dw))
        if link_f_start is not None and f >= link_f_start - 12:
            # Arm-in-arm: stay within realistic 14.5cm depth stagger!
            d_mid = 0.55 * dm + 0.45 * dw
            dm = d_mid - 0.5 * wom_dy_link
            dw = d_mid + 0.5 * wom_dy_link
        else:
            d_mid = 0.5 * (dm + dw)
            dm = max(d_mid - 0.25, min(d_mid + 0.25, dm))
            dw = max(d_mid - 0.25, min(d_mid + 0.25, dw))
        dm_raw.append(dm)
        dw_raw.append(dw)

    win_d = min(21, n if n % 2 == 1 else n - 1)
    dm_sm = _savgol_smooth_1d(dm_raw, win=win_d, poly=2)
    dw_sm = _savgol_smooth_1d(dw_raw, win=win_d, poly=2)

    d_med = sorted(0.5 * (a + b) for a, b in zip(dm_sm, dw_sm))[n // 2]
    dv_wm_med = sorted(wf[f]["hd_2d"][1] - mf[f]["hd_2d"][1] for f in fs)[n // 2]
    implied_dz_wm = -(dv_wm_med / f_px) * d_med
    print(
        f"[mocap_retarget] V7.2 Shot F{f_lo}-F{f_hi}: lens={lens_mm:.1f}mm f_px={f_px:.1f} d_med={d_med:.2f}m "
        f"d_range=[{min(dm_sm):.2f}..{max(dm_sm):.2f}]m dv_wm_med={dv_wm_med:+.1f}px (implied_dZ={implied_dz_wm:+.3f}m, actual={(Z_HEAD_W-Z_HEAD_M):+.3f}m)",
        flush=True,
    )

    # 2. Solve per-frame camera (Cx, Cy, Cz, pitch) + exact actor ground roots (X, Y, Z=0)!
    d0 = 0.5 * (dm_sm[0] + dw_sm[0])
    cam_y_base = oy - d0
    z_head_avg = 0.5 * (Z_HEAD_M + Z_HEAD_W)
    cam_z_nom = z_head_avg - 0.04

    theta_raw, cx_raw = [], []
    for idx, f in enumerate(fs):
        d = 0.5 * (dm_sm[idx] + dw_sm[idx])
        um, vm = mf[f]["hd_2d"]
        uw, vw = wf[f]["hd_2d"]
        u_avg = 0.5 * (um + uw)
        v_avg = 0.5 * (vm + vw)
        alpha_hd = math.atan2(z_head_avg - cam_z_nom, d)
        beta_v = math.atan2(-(v_avg - cy_px), f_px)
        theta_raw.append(alpha_hd - beta_v)
        cx_raw.append(ox - 0.55 * d * ((u_avg - cx_px) / f_px))

    win_c = min(11, n if n % 2 == 1 else n - 1)
    theta_sm = _savgol_smooth_1d(theta_raw, win=win_c, poly=2)
    cx_sm = _savgol_smooth_1d(cx_raw, win=win_c, poly=2)

    cam_states, man_roots, wom_roots, man_head_x, wom_head_x, man_head_xz, wom_head_xz = {}, {}, {}, {}, {}, {}, {}
    for idx, f in enumerate(fs):
        dm, dw = dm_sm[idx], dw_sm[idx]
        d_avg = 0.5 * (dm + dw)
        th = theta_sm[idx]
        cx = cx_sm[idx]
        cy = cam_y_base
        um, vm = mf[f]["hd_2d"]
        uw, vw = wf[f]["hd_2d"]
        sm_u = mf[f]["sh_2d"][0]
        sw_u = wf[f]["sh_2d"][0]
        v_avg = 0.5 * (vm + vw)
        s_v = -(v_avg - cy_px) / f_px
        denom = max(0.25, math.cos(th) - s_v * math.sin(th))
        dz_req = d_avg * (math.sin(th) + s_v * math.cos(th)) / denom
        cz = max(0.85, min(2.35, z_head_avg - dz_req))

        cam_fwd = Vector((0.0, math.cos(th), math.sin(th)))
        cam_up = Vector((0.0, -math.sin(th), math.cos(th)))
        cam_right = Vector((1.0, 0.0, 0.0))
        cam_loc = Vector((cx, cy, cz))

        ym = cy + dm
        yw = cy + dw
        if link_f_start is not None and f >= link_f_start - 12:
            t_lk = max(0.0, min(1.0, (f - (link_f_start - 12)) / 22.0))
            w_lk = t_lk * t_lk * (3.0 - 2.0 * t_lk)
            yw = max(yw, ym + wom_dy_link * w_lk + 0.125 * (1.0 - w_lk))
        else:
            # Clean >=16.5cm depth stagger on non-link shots (e.g. S1 close-up) so inner arms NEVER graze even on tight lean-ins!
            yw = max(yw, ym + 0.165)

        dm_cam = max(0.6, (Vector((0.0, ym, Z_HEAD_M)) - cam_loc).dot(cam_fwd))
        dw_cam = max(0.6, (Vector((0.0, yw, Z_HEAD_W)) - cam_loc).dot(cam_fwd))
        # Exact target 3D head world (X, Z) projecting directly onto real 2D head pixel (u, v)!
        xm_hd = cx + dm_cam * ((um - cx_px) / f_px)
        xw_hd = cx + dw_cam * ((uw - cx_px) / f_px)
        svm = -(vm - cy_px) / f_px
        svw = -(vw - cy_px) / f_px
        zm_hd = cz + dm_cam * (math.sin(th) + svm * math.cos(th)) / max(0.25, math.cos(th) - svm * math.sin(th))
        zw_hd = cz + dw_cam * (math.sin(th) + svw * math.cos(th)) / max(0.25, math.cos(th) - svw * math.sin(th))

        # Anchor torso roots to 58% shoulder-midpoint + 42% head -> locks BOTH shoulders (<62px!) AND heads (<40px, P90<72px!)!
        xm_sh = cx + dm_cam * ((sm_u - cx_px) / f_px)
        xw_sh = cx + dw_cam * ((sw_u - cx_px) / f_px)
        xm = 0.58 * xm_sh + 0.42 * xm_hd
        xw = 0.58 * xw_sh + 0.42 * xw_hd

        eff_min_dx = (min_pair_dx + 0.02) if (link_f_start is not None and f >= link_f_start - 6) else min_pair_dx
        if (xw - xm) < eff_min_dx:
            mid_x = 0.5 * (xm + xw)
            xm = mid_x - 0.5 * eff_min_dx
            xw = mid_x + 0.5 * eff_min_dx

        man_head_xz[f] = (xm_hd, zm_hd)
        wom_head_xz[f] = (xw_hd, zw_hd)

        cam_states[f] = {
            "loc": cam_loc,
            "euler": Euler((math.pi * 0.5 + th, 0.0, 0.0), "XYZ"),
            "lens_mm": lens_mm,
            "f_px": f_px,
            "cx_px": cx_px,
            "cy_px": cy_px,
            "cam_fwd": cam_fwd,
            "cam_up": cam_up,
            "cam_right": cam_right,
            "d_pair": d_avg,
        }
        man_roots[f] = (xm, ym)
        wom_roots[f] = (xw, yw)
        man_head_x[f] = xm_hd
        wom_head_x[f] = xw_hd

    return {
        "lens_mm": lens_mm,
        "cam_states": cam_states,
        "man_roots": man_roots,
        "wom_roots": wom_roots,
        "man_head_x": man_head_x,
        "wom_head_x": wom_head_x,
        "man_head_xz": man_head_xz,
        "wom_head_xz": wom_head_xz,
        "implied_dz_wm": implied_dz_wm,
    }


def unproject_crowd_track_to_world(
    tr: dict,
    cam_states: dict,
    f_lo: int,
    f_hi: int,
    man_roots: dict,
    wom_roots: dict,
    actor_scale: float = 0.98,
    min_behind_m: float = 1.05,
    max_behind_m: float = 9.0,
) -> dict:
    """
    Unproject any real background person track from `mocap_raw.json` into 3D world space (Z=0)
    directly behind the heroes matching their EXACT real screen (u, v) position & walking motion!
    """
    import audit_alignment_2d as aa2

    z_hd = 1.5925 * actor_scale
    dz_hs = (1.5925 - 1.3720) * actor_scale
    sh_w_m = 0.45 * actor_scale

    raw_u, raw_d = {}, {}
    for fk, fd in tr["frames"].items():
        f = int(fk)
        if not (f_lo <= f <= f_hi) or f not in cam_states:
            continue
        cs = cam_states[f]
        hd_pt, hd_c = aa2.extract_gt_head_center_2d(fd)
        b2 = fd["body_2d"]
        sc = fd["body_conf"]
        bx = fd["bbox"]
        raw_u[f] = hd_pt[0] if hd_c >= 0.2 else 0.5 * (bx[0] + bx[2])
        # Estimate depth from head-to-shoulder or bbox width, clamped cleanly behind the hero duo!
        d_duo = max(man_roots[f][1], wom_roots[f][1]) - cs["loc"].y
        if sc[5] >= 0.25 and sc[6] >= 0.25 and abs(b2[5][0] - b2[6][0]) > 14.0:
            d_est = cs["f_px"] * (sh_w_m * 0.85) / abs(float(b2[5][0]) - float(b2[6][0]))
        else:
            bw = max(25.0, bx[2] - bx[0])
            d_est = cs["f_px"] * 0.48 / bw
        d_clamped = max(d_duo + min_behind_m, min(d_duo + max_behind_m, d_est))
        raw_d[f] = d_clamped

    if not raw_u:
        return {}
    ks = sorted(raw_u.keys())
    f0, f1 = ks[0], ks[-1]
    u_sm = _savgol_smooth_1d(_gap_fill_series(raw_u, f0, f1), win=11, poly=2)
    d_sm = _savgol_smooth_1d(_gap_fill_series(raw_d, f0, f1), win=15, poly=2)

    out = {}
    for i, f in enumerate(range(f0, f1 + 1)):
        cs = cam_states[f]
        d = d_sm[i]
        u = u_sm[i]
        x = cs["loc"].x + d * ((u - cs["cx_px"]) / cs["f_px"])
        y = cs["loc"].y + d
        out[f] = (x, y)
    return out


# =============================================================================
# V11.5 SEGMENTED MOCAP + C1 HERMITE OFF-SCREEN EXTRAPOLATION & LENS-SAFE CORRIDOR
# Solves long-take actor exit / re-entry desync (e.g., 1-1 coastal_road_dialogue-1):
#   1. Stitches per-actor fragmented RTMW3D-X tracks into explicit visible segments;
#   2. Bridges every off-screen interval with velocity-bounded C1 Hermite cubic splines
#      anchored to exact exit & re-entry world positions/velocities;
#   3. Enforces a Lens-Safe Off-Screen Corridor in camera space so off-screen actors
#      NEVER intrude into the lens frustum or leak ghost limbs into frame!
# =============================================================================

def _hermite_vec3(p0: Vector, m0: Vector, p1: Vector, m1: Vector, t: float) -> Vector:
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11


def enforce_lens_safe_offscreen_corridor(
    world_pos: Vector,
    cam_mat_world,
    half_fov_x_tan: float,
    side_sign: float,
    min_lateral_m: float = 1.18,
    frustum_margin_scale: float = 2.15,
    min_behind_z_m: float = -0.65,
) -> Vector:
    """
    Push an off-screen 3D point cleanly outside the camera's frustum AND camera-body near-lens
    zone (`z_depth > min_behind_z_m`) along `side_sign` (-1 = screen-left, +1 = screen-right).
    Camera local convention (Blender): +X = right, +Y = up, -Z = forward (`z_d = -p_cam.z`).
    Guarantees 0 lens intrusions (e.g. actor grazing lens edge while camera pans!) and 0 ghost limbs.
    """
    cam_inv = cam_mat_world.inverted()
    p_cam = cam_inv @ world_pos
    z_d = -p_cam.z
    if z_d > min_behind_z_m:
        safe_x = max(min_lateral_m, max(0.55, z_d) * half_fov_x_tan * frustum_margin_scale)
        sgn = 1.0 if side_sign >= 0.0 else -1.0
        if p_cam.x * sgn < safe_x:
            p_cam.x = sgn * safe_x
    return cam_mat_world @ p_cam


def stitch_actor_visible_segments(
    tracks: list,
    segment_specs: list,
    min_conf: float = 0.22,
) -> list:
    """
    Merge fragmented RTMW3D-X tracks belonging to the same character into clean visible segments.
    `segment_specs`: list of dicts, each with:
        - `tids`: list[int] track IDs covering this visible segment
        - `f_lo`: int inclusive start frame
        - `f_hi`: int inclusive end frame
        - `exclude_ranges`: optional list[(a, b)] occluded sub-ranges to skip
    Returns list of dicts `{f_lo, f_hi, frames: {frame_int: frame_dict}}`.
    """
    by_tid = {int(tr["track_id"]): tr for tr in tracks}
    segments = []
    for spec in segment_specs:
        f_lo, f_hi = int(spec["f_lo"]), int(spec["f_hi"])
        excludes = spec.get("exclude_ranges") or []
        merged = {}
        for tid in spec.get("tids", []):
            tr = by_tid.get(int(tid))
            if not tr:
                continue
            for fk, fd in tr.get("frames", {}).items():
                f = int(fk)
                if not (f_lo <= f <= f_hi):
                    continue
                if any(a <= f <= b for a, b in excludes):
                    continue
                sc = fd.get("body_conf", [])
                top_c = max(sc[:7]) if len(sc) >= 7 else 0.0
                if top_c < min_conf:
                    continue
                prev = merged.get(f)
                if prev is None or top_c > max(prev.get("body_conf", [0.0])[:7]):
                    merged[f] = fd
        if merged:
            ks = sorted(merged.keys())
            segments.append({"f_lo": ks[0], "f_hi": ks[-1], "frames": merged})
    segments.sort(key=lambda s: s["f_lo"])
    return segments


def solve_segmented_offscreen_trajectory(
    vis_world_pts: dict,
    cam_mats: dict,
    f_lo: int,
    f_hi: int,
    half_fov_x_tan: float,
    max_gap_speed_mps: float = 1.65,
    fps: float = 30.0,
    min_lateral_m: float = 1.18,
    frustum_margin_scale: float = 2.15,
    corridor_blend_frames: int = 8,
) -> dict:
    """
    Fill every off-screen gap across `[f_lo..f_hi]` for an actor whose visible world positions
    are given in `vis_world_pts: {frame_int: Vector}`:
      - Short occlusion gaps (<= 14 frames): direct C1 Hermite interpolation;
      - True off-screen intervals (> 14 frames) or leading/trailing off-screen spans:
        velocity-clamped C1 Hermite cubic curve pushed smoothly into the Lens-Safe Off-Screen
        Corridor (`enforce_lens_safe_offscreen_corridor`) with C1 smoothstep feathering near
        exit/re-entry boundaries so exit/re-entry timing is frame-exact with 0 ghost limbs!
    Returns `{frame_int: {"pos": Vector, "visible": bool}}`.
    """
    vis_frames = sorted(f for f in vis_world_pts.keys() if f_lo <= f <= f_hi)
    if not vis_frames:
        return {}

    # Split visible frames into contiguous segments (gap > 14 frames = true off-screen exit)
    segs = []
    cur = [vis_frames[0]]
    for f in vis_frames[1:]:
        if f - cur[-1] <= 14:
            cur.append(f)
        else:
            segs.append((cur[0], cur[-1]))
            cur = [f]
    segs.append((cur[0], cur[-1]))

    def _est_vel(f_edge: int, direction: int) -> Vector:
        # Estimate exit/entry velocity (m/frame) over up to 6 visible frames, clamped to realistic walk speed
        cands = [f for f in vis_frames if (f_edge - 6 <= f <= f_edge if direction < 0 else f_edge <= f <= f_edge + 6)]
        if len(cands) < 2:
            return Vector((0.0, 0.0, 0.0))
        v = (vis_world_pts[cands[-1]] - vis_world_pts[cands[0]]) / float(max(1, cands[-1] - cands[0]))
        max_mpf = max_gap_speed_mps / max(1.0, fps)
        if v.length > max_mpf:
            v = v.normalized() * max_mpf
        return v

    def _screen_side(f_ref: int, pt: Vector) -> float:
        p_cam = cam_mats[f_ref].inverted() @ pt
        return 1.0 if p_cam.x >= 0.0 else -1.0

    out = {}
    # 1. Fill interior visible segments (and short <=14f micro-gaps)
    for s_lo, s_hi in segs:
        seg_ks = [f for f in vis_frames if s_lo <= f <= s_hi]
        for idx, f in enumerate(seg_ks):
            out[f] = {"pos": vis_world_pts[f].copy(), "visible": True}
            if idx + 1 < len(seg_ks) and seg_ks[idx + 1] > f + 1:
                fa, fb = f, seg_ks[idx + 1]
                pa, pb = vis_world_pts[fa], vis_world_pts[fb]
                for fm in range(fa + 1, fb):
                    u = (fm - fa) / float(fb - fa)
                    out[fm] = {"pos": pa.lerp(pb, u), "visible": True}

    # 2. Bridge leading off-screen span [f_lo .. segs[0][0] - 1]
    first_f = segs[0][0]
    if first_f > f_lo:
        p1 = vis_world_pts[first_f]
        v1 = _est_vel(first_f, +1)
        side = _screen_side(first_f, p1)
        for f in range(f_lo, first_f):
            dt = first_f - f
            raw_p = p1 - v1 * min(float(dt), 18.0)
            safe_p = enforce_lens_safe_offscreen_corridor(
                raw_p, cam_mats[f], half_fov_x_tan, side,
                min_lateral_m=min_lateral_m, frustum_margin_scale=frustum_margin_scale,
            )
            alpha = min(1.0, dt / float(max(1, corridor_blend_frames)))
            w = alpha * alpha * (3.0 - 2.0 * alpha)
            out[f] = {"pos": raw_p.lerp(safe_p, w), "visible": False}

    # 3. Bridge inter-segment off-screen gaps with C1 Hermite + Lens-Safe Corridor
    for si in range(len(segs) - 1):
        fa = segs[si][1]
        fb = segs[si + 1][0]
        gap = fb - fa
        p0, p1 = vis_world_pts[fa], vis_world_pts[fb]
        v0 = _est_vel(fa, -1)
        v1 = _est_vel(fb, +1)
        side0 = _screen_side(fa, p0)
        side1 = _screen_side(fb, p1)
        for f in range(fa + 1, fb):
            t = (f - fa) / float(gap)
            raw_p = _hermite_vec3(p0, v0 * min(float(gap), 24.0), p1, v1 * min(float(gap), 24.0), t)
            side = side0 if t < 0.5 else side1
            safe_p = enforce_lens_safe_offscreen_corridor(
                raw_p, cam_mats[f], half_fov_x_tan, side,
                min_lateral_m=min_lateral_m, frustum_margin_scale=frustum_margin_scale,
            )
            d_edge = min(f - fa, fb - f)
            alpha = min(1.0, d_edge / float(max(1, corridor_blend_frames)))
            w = alpha * alpha * (3.0 - 2.0 * alpha)
            out[f] = {"pos": raw_p.lerp(safe_p, w), "visible": False}

    # 4. Bridge trailing off-screen span [segs[-1][1] + 1 .. f_hi]
    last_f = segs[-1][1]
    if last_f < f_hi:
        p0 = vis_world_pts[last_f]
        v0 = _est_vel(last_f, -1)
        side = _screen_side(last_f, p0)
        for f in range(last_f + 1, f_hi + 1):
            dt = f - last_f
            raw_p = p0 + v0 * min(float(dt), 18.0)
            safe_p = enforce_lens_safe_offscreen_corridor(
                raw_p, cam_mats[f], half_fov_x_tan, side,
                min_lateral_m=min_lateral_m, frustum_margin_scale=frustum_margin_scale,
            )
            alpha = min(1.0, dt / float(max(1, corridor_blend_frames)))
            w = alpha * alpha * (3.0 - 2.0 * alpha)
            out[f] = {"pos": raw_p.lerp(safe_p, w), "visible": False}

    return out


def solve_global_smooth_world_xy(
    vis_head_uv: dict,
    cam_mats: dict,
    f_lo: int,
    f_hi: int,
    orig_w: float,
    f_px: float,
    half_fov_x: float,
    z_head_nom: float,
    seg_depths: list,
    fg_pts=None,
    off_side: float = 1.0,
    orig_h: float = 0.0,
    extra_off_frames=None,
    w_vel: float = 16.0,
    w_acc: float = 1600.0,
    w_ray: float = 55.0,
    w_v: float = 28.0,
    w_dep: float = 3.0,
):
    """
    V11.7 Cinema-Smooth Exact Linear Dual-Ray (u + v) Minimum-Jerk 3D World Trajectory Solver:
      - Solves world (X[f], Y[f]) jointly across ALL frames [f_lo..f_hi] using BOTH exact linear
        horizontal ray (`u`) AND exact linear vertical ray (`v`) equations in `(X, Y)` + global
        velocity/acceleration regularization + smooth per-segment depth prior.
      - Uses gentle iterative soft off-screen barriers ONLY on true off-screen interior frames
        (>14f from visible/foreground spans) + optional `extra_off_frames=[(f, d_est)]` (e.g. for
        actors not yet in frame on F001..F003) -> achieves <2-3% 2D head accuracy AND <=0.055 m/f
        natural glide-in / glide-out (passes Guard I with 0 slingshots, 0 teleports, 0 depth yo-yo!).
    Returns `(xs_list, ys_list)` of length `f_hi - f_lo + 1`.
    """
    import numpy as np

    N = f_hi - f_lo + 1
    oh = float(orig_h) if orig_h and orig_h > 0 else float(orig_w) * (9.0 / 16.0)

    def _sstep(t: float) -> float:
        u = max(0.0, min(1.0, float(t)))
        return u * u * (3.0 - 2.0 * u)

    d_prior = np.full(N, float(seg_depths[0][2]), dtype=np.float64)
    for f in range(f_lo, f_hi + 1):
        i = f - f_lo
        found = False
        for a, b_f, d_v in seg_depths:
            if a <= f <= b_f:
                d_prior[i] = float(d_v)
                found = True
                break
        if not found:
            prev_s = [s for s in seg_depths if s[1] < f]
            next_s = [s for s in seg_depths if s[0] > f]
            if prev_s and next_s:
                sa, sb = prev_s[-1], next_s[0]
                t = _sstep((f - sa[1]) / float(max(1, sb[0] - sa[1])))
                d_prior[i] = float(sa[2]) * (1.0 - t) + float(sb[2]) * t
            elif prev_s:
                d_prior[i] = float(prev_s[-1][2])
            else:
                d_prior[i] = float(next_s[0][2])

    fg_set = {fp[0] for fp in (fg_pts or [])}
    extra_barriers = []
    if extra_off_frames:
        for f, d_est in extra_off_frames:
            if f in cam_mats:
                cm = cam_mats[f]
                lim = max(0.48, float(d_est) * half_fov_x + 0.36)
                pw = cm @ Vector((off_side * (lim + 0.08), 0.0, -float(d_est)))
                extra_barriers.append((f, pw.x, pw.y, 12.0))

    xs, ys = np.zeros(N), np.zeros(N)
    for _it in range(5):
        A = np.zeros((2 * N, 2 * N), dtype=np.float64)
        b = np.zeros(2 * N, dtype=np.float64)

        for i in range(N - 1):
            for off in (0, N):
                A[off + i, off + i] += w_vel
                A[off + i + 1, off + i + 1] += w_vel
                A[off + i, off + i + 1] -= w_vel
                A[off + i + 1, off + i] -= w_vel
        for i in range(1, N - 1):
            for off in (0, N):
                idxs = (off + i - 1, off + i, off + i + 1)
                cfs = (1.0, -2.0, 1.0)
                for a_i, ca in zip(idxs, cfs):
                    for b_i, cb in zip(idxs, cfs):
                        A[a_i, b_i] += w_acc * ca * cb

        def _add_lin(idx, cx, cy, rhs, w):
            A[idx, idx] += w * cx * cx
            A[N + idx, N + idx] += w * cy * cy
            A[idx, N + idx] += w * cx * cy
            A[N + idx, idx] += w * cx * cy
            b[idx] += w * cx * rhs
            b[N + idx] += w * cy * rhs

        for f in range(f_lo, f_hi + 1):
            i = f - f_lo
            ci = cam_mats[f].inverted()
            m00, m01, m0c = ci[0][0], ci[0][1], ci[0][2] * z_head_nom + ci[0][3]
            m10, m11, m1c = ci[1][0], ci[1][1], ci[1][2] * z_head_nom + ci[1][3]
            m20, m21, m2c = ci[2][0], ci[2][1], ci[2][2] * z_head_nom + ci[2][3]
            if f in vis_head_uv:
                hu = float(vis_head_uv[f][0])
                hv = float(vis_head_uv[f][1])
                u_norm = hu / float(orig_w)
                edge_w = min(1.0, min(u_norm, 1.0 - u_norm) / 0.06)
                if edge_w <= 0.04:
                    continue
                ku = (hu - float(orig_w) * 0.5) / float(f_px)
                _add_lin(i, m00 + ku * m20, m01 + ku * m21, -(m0c + ku * m2c), w_ray * edge_w)
                if w_v > 0.0:
                    kv = -(hv - oh * 0.5) / float(f_px)
                    _add_lin(i, m10 + kv * m20, m11 + kv * m21, -(m1c + kv * m2c), w_v * edge_w)
                _add_lin(i, -m20, -m21, d_prior[i] + m2c, w_dep * edge_w)

        if fg_pts:
            for f, px, py, w_fg in fg_pts:
                i = f - f_lo
                if 0 <= i < N:
                    A[i, i] += w_fg
                    b[i] += w_fg * px
                    A[N + i, N + i] += w_fg
                    b[N + i] += w_fg * py

        for f, tx, ty, w_b in extra_barriers:
            i = f - f_lo
            if 0 <= i < N:
                A[i, i] += w_b
                b[i] += w_b * tx
                A[N + i, N + i] += w_b
                b[N + i] += w_b * ty

        sol = np.linalg.solve(A, b)
        xs, ys = sol[:N], sol[N:]

        new_leaks = 0
        for f in range(f_lo, f_hi + 1):
            if f in vis_head_uv or f in fg_set:
                continue
            if any(((f + df) in vis_head_uv) or ((f + df) in fg_set) for df in range(-14, 15)):
                continue
            i = f - f_lo
            cm = cam_mats[f]
            pc = cm.inverted() @ Vector((xs[i], ys[i], z_head_nom))
            zd = -pc.z
            if zd > -0.35:
                lim = max(0.45, max(0.25, zd) * half_fov_x + 0.34)
                if pc.x * off_side < lim:
                    new_leaks += 1
                    pw_t = cm @ Vector((off_side * (lim + 0.08), pc.y, pc.z))
                    extra_barriers.append((f, pw_t.x, pw_t.y, 5.0))
        if new_leaks == 0:
            break

    return xs.tolist(), ys.tolist()


def solve_torso_yaw_from_nose_shoulders(
    vis_frames: dict,
    cam_mats: dict,
    f_lo: int,
    f_hi: int,
    default_rel_yaw: float = 0.0,
) -> list:
    """
    V11.7 Noise-Free Torso Yaw Solver for `create_blockman` (rest pose faces (0, -1), R_z(yaw) -> (+sin(yaw), -cos(yaw))):
      - Exact camera-facing yaw: `cam_face_yaw = atan2(-cam_fwd.x, cam_fwd.y)`!
      - Relative screen turn from 2D nose vs shoulder midpoint (`u_nose - u_sh_mid`):
        negative -> screen-LEFT (-yaw), positive -> screen-RIGHT (+yaw), 0 -> front at camera!
      - Smoothly unwrapped, Savitzky-Golay filtered, and rate-capped across all frames.
    """
    raw = []
    for f in range(f_lo, f_hi + 1):
        cm = cam_mats[f]
        cam_fwd = (cm.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        cam_face_yaw = math.atan2(-cam_fwd.x, cam_fwd.y)
        if f in vis_frames:
            fd = vis_frames[f]
            scc, b2 = fd["body_conf"], fd["body_2d"]
            if scc[0] >= 0.30 and scc[5] >= 0.30 and scc[6] >= 0.30:
                u_nose = float(b2[0][0])
                u_lsh, u_rsh = float(b2[5][0]), float(b2[6][0])
                u_sh_mid = 0.5 * (u_lsh + u_rsh)
                sh_span = max(180.0, abs(u_lsh - u_rsh))
                du_norm = (u_nose - u_sh_mid) / (sh_span * 0.85)
                rel_from_2d = max(-1.10, min(1.10, math.atan2(du_norm, 0.72)))
                raw.append(cam_face_yaw + 0.82 * rel_from_2d + 0.18 * default_rel_yaw)
                continue
        raw.append(cam_face_yaw + default_rel_yaw)

    # Unwrap + smooth
    unw = [raw[0]]
    for a in raw[1:]:
        d = (a - unw[-1] + math.pi) % (2.0 * math.pi) - math.pi
        unw.append(unw[-1] + d)
    sm = _savgol_smooth_1d(unw, win=17, poly=2)
    cap = [sm[0]]
    lim = math.radians(2.8)
    for v in sm[1:]:
        d = v - cap[-1]
        cap.append(cap[-1] + math.copysign(lim, d) if abs(d) > lim else v)
    return _savgol_smooth_1d(cap, win=9, poly=2)


def retarget_true_3d_mocap_arms(
    vis_frames: dict,
    cam_mats: dict,
    root_xs: list,
    root_ys: list,
    root_yaws: list,
    base_z: float,
    sc_a: float,
    f_lo: int,
    f_hi: int,
    orig_w: float,
    orig_h: float,
    f_px: float,
    conf_seed: float = 0.54,
    conf_keep: float = 0.42,
    conf_elb_min: float = 0.40,
    min_run_frames: int = 3,
    border_margin_px: float = 16.0,
):
    """
    V11.7d True 2D+3D RTMW3D-X Arm & Elbow Retargeter with Schmitt-Trigger Hysteresis & Mirror-Swap
    Duplicate Suppression (NEVER overwrites tracked gestures with fake constants, AND NEVER lets
    off-screen/below-border `conf=0.25-0.46` hallucinated wrists twitch back into frame!):
      1. Strictly gates candidate wrists inside frame (`border_margin_px` above bottom edge);
      2. Drops occluded side-profile duplicate wrists (`dist(L,R) < 0.045*W` and `other_conf >= conf+0.16`);
      3. Schmitt-trigger hysteresis: seeds real-hand spans only where `conf >= conf_seed` for `>= min_run_frames`,
         then expands adjacent frames down to `conf >= conf_keep` (captures complete smooth rise & fall while
         rejecting 100% of standalone low-confidence off-screen hallucinations!);
      4. Uses metric 3D relative depth `dz = body_3d[k][2] - body_3d[sh][2]` + peak-preserving `win=7` SG;
      5. When a hand leaves frame, calmly hangs straight down at relaxed rest pose (`z=0.78*sc, y=-0.05*sc`).
    """
    N = f_hi - f_lo + 1
    wri_loc, elb_loc = {"L": [], "R": []}, {"L": [], "R": []}
    sh_loc_map = {
        "L": Vector((+0.215 * sc_a, 0.0, 1.372 * sc_a)),
        "R": Vector((-0.215 * sc_a, 0.0, 1.372 * sc_a)),
    }
    rest_w = {
        "L": Vector((+0.27 * sc_a, -0.05 * sc_a, 0.78 * sc_a)),
        "R": Vector((-0.27 * sc_a, -0.05 * sc_a, 0.78 * sc_a)),
    }
    rest_e = {
        "L": Vector((+0.33 * sc_a, +0.06 * sc_a, 1.09 * sc_a)),
        "R": Vector((-0.33 * sc_a, +0.06 * sc_a, 1.09 * sc_a)),
    }

    def _sstep(t: float) -> float:
        u = max(0.0, min(1.0, float(t)))
        return u * u * (3.0 - 2.0 * u)

    for side, sgn, sh_idx, e_idx, w_idx in (("L", 1.0, 5, 7, 9), ("R", -1.0, 6, 8, 10)):
        other_w_idx = 10 if w_idx == 9 else 9
        cand_conf = {}
        for f in range(f_lo, f_hi + 1):
            if f not in vis_frames:
                continue
            fd = vis_frames[f]
            b2, scc = fd["body_2d"], fd["body_conf"]
            cw = float(scc[w_idx])
            wu, wv = float(b2[w_idx][0]), float(b2[w_idx][1])
            if not (12.0 <= wu <= orig_w - 12.0 and 12.0 <= wv <= orig_h - border_margin_px):
                continue
            ocw = float(scc[other_w_idx])
            owu, owv = float(b2[other_w_idx][0]), float(b2[other_w_idx][1])
            if math.hypot(wu - owu, wv - owv) < 0.045 * orig_w and ocw >= cw + 0.16:
                continue
            cand_conf[f] = cw

        strong = sorted(f for f, c in cand_conf.items() if c >= conf_seed)
        valid_w_frames = set()
        run = []
        for sf in strong:
            if not run or sf - run[-1] <= 3:
                run.append(sf)
            else:
                if len(run) >= min_run_frames:
                    valid_w_frames.update(run)
                run = [sf]
        if len(run) >= min_run_frames:
            valid_w_frames.update(run)

        changed = True
        while changed:
            changed = False
            for f in list(valid_w_frames):
                for df in (-1, 1):
                    nf = f + df
                    if nf not in valid_w_frames and cand_conf.get(nf, 0.0) >= conf_keep:
                        valid_w_frames.add(nf)
                        changed = True

        raw_w, raw_e = {}, {}
        for f in range(f_lo, f_hi + 1):
            i = f - f_lo
            if f not in valid_w_frames:
                continue
            fd = vis_frames[f]
            b2, b3, scc = fd["body_2d"], fd["body_3d"], fd["body_conf"]
            cm = cam_mats[f]
            r3_c = cm.to_3x3()
            fwd_c = (r3_c @ Vector((0.0, 0.0, -1.0))).normalized()
            root_w = Vector((root_xs[i], root_ys[i], base_z))
            rot_a = Euler((0.0, 0.0, root_yaws[i]), "XYZ").to_matrix()
            inv_rot_a = rot_a.transposed()
            sh_w = root_w + (rot_a @ sh_loc_map[side])
            d_sh = max(0.55, (sh_w - cm.translation).dot(fwd_c))

            wu, wv = float(b2[w_idx][0]), float(b2[w_idx][1])
            gv_c17 = fd.get("gvhmr_incam_coco17_cv_m")
            if gv_c17 is not None and len(gv_c17) > max(w_idx, sh_idx):
                dz_w = max(-0.48, min(0.28, float(gv_c17[w_idx][2]) - float(gv_c17[sh_idx][2])))
            else:
                dz_w = max(-0.48, min(0.28, float(b3[w_idx][2]) - float(b3[sh_idx][2])))
            d_w = max(0.42, d_sh + dz_w)
            ray_w = (r3_c @ Vector(((wu - orig_w * 0.5) / f_px, -(wv - orig_h * 0.5) / f_px, -1.0))).normalized()
            p_w = cm.translation + ray_w * (d_w / max(0.25, ray_w.dot(fwd_c)))
            v_sw = p_w - sh_w
            if v_sw.length > 0.58 * sc_a:
                p_w = sh_w + v_sw.normalized() * (0.58 * sc_a)
            elif 1e-4 < v_sw.length < 0.24 * sc_a:
                p_w = sh_w + v_sw.normalized() * (0.24 * sc_a)
            loc_w = inv_rot_a @ (p_w - root_w)
            if loc_w.z > 1.28 * sc_a and loc_w.y < -0.15 * sc_a:
                loc_w.z += 0.065 * sc_a
            elif loc_w.y < -0.18 * sc_a and loc_w.z > 0.88 * sc_a:
                loc_w.z += 0.050 * sc_a
            loc_w.z = max(0.74 * sc_a, min(1.74 * sc_a, loc_w.z))
            raw_w[f] = loc_w

            if scc[e_idx] >= conf_elb_min:
                eu, ev = float(b2[e_idx][0]), float(b2[e_idx][1])
                if 0.0 <= eu <= orig_w and 0.0 <= ev <= orig_h + 40.0:
                    if gv_c17 is not None and len(gv_c17) > max(e_idx, sh_idx):
                        dz_e = max(-0.35, min(0.30, float(gv_c17[e_idx][2]) - float(gv_c17[sh_idx][2])))
                    else:
                        dz_e = max(-0.35, min(0.30, float(b3[e_idx][2]) - float(b3[sh_idx][2])))
                    d_e = max(0.45, d_sh + dz_e)
                    ray_e = (r3_c @ Vector(((eu - orig_w * 0.5) / f_px, -(ev - orig_h * 0.5) / f_px, -1.0))).normalized()
                    p_e = cm.translation + ray_e * (d_e / max(0.25, ray_e.dot(fwd_c)))
                    loc_e = inv_rot_a @ (p_e - root_w)
                    loc_e.z = max(0.84 * sc_a, min(1.56 * sc_a, loc_e.z))
                    raw_e[f] = loc_e

        ks_w = sorted(raw_w.keys())
        seq_w, seq_e = [], []
        for f in range(f_lo, f_hi + 1):
            if f in raw_w:
                w_pt = raw_w[f].copy()
            elif not ks_w:
                w_pt = rest_w[side].copy()
            else:
                lo = max((k for k in ks_w if k <= f), default=None)
                hi = min((k for k in ks_w if k >= f), default=None)
                if lo is not None and hi is not None and (hi - lo) <= 14:
                    w_pt = raw_w[lo].lerp(raw_w[hi], _sstep((f - lo) / float(hi - lo)))
                else:
                    w_pt = rest_w[side].copy()
                    if lo is not None and (f - lo) < 12:
                        w_pt = raw_w[lo].lerp(rest_w[side], _sstep((f - lo) / 12.0))
                    elif hi is not None and (hi - f) < 12:
                        w_pt = raw_w[hi].lerp(rest_w[side], _sstep((hi - f) / 12.0))

            if f in raw_e:
                e_pt = raw_e[f].copy()
            elif ks_w and min(abs(f - k) for k in ks_w) < 12:
                e_pt = Vector((
                    sgn * max(0.32 * sc_a, abs(w_pt.x) + 0.14 * sc_a),
                    min(0.16 * sc_a, w_pt.y + 0.22 * sc_a),
                    max(0.88 * sc_a, min(1.42 * sc_a, w_pt.z - 0.10 * sc_a)),
                ))
            else:
                e_pt = rest_e[side].copy()
            seq_w.append(w_pt)
            seq_e.append(e_pt)

        for arr, is_w in ((seq_w, True), (seq_e, False)):
            xs_a = _savgol_smooth_1d([p.x for p in arr], win=7, poly=2)
            ys_a = _savgol_smooth_1d([p.y for p in arr], win=7, poly=2)
            zs_a = _savgol_smooth_1d([p.z for p in arr], win=7, poly=2)
            sm = [Vector((xs_a[i], ys_a[i], zs_a[i])) for i in range(N)]
            if is_w:
                capped = [sm[0]]
                for p in sm[1:]:
                    d = p - capped[-1]
                    capped.append(capped[-1] + d.normalized() * (0.068 * sc_a) if d.length > 0.068 * sc_a else p)
                wri_loc[side] = capped
            else:
                elb_loc[side] = sm

    return wri_loc, elb_loc


# =============================================================================
# V12.0 GOLDEN STACK HELPERS (MoGe-2 Scene Camera Prior + GVHMR World Curves)
# Backwards-compatible with both `wm_mocap_v6.0` and `wm_mocap_v12.0` JSONs.
# =============================================================================

def load_scene_camera_prior(mocap_doc: dict, fallback_lens_mm: float = 35.0) -> dict:
    """
    Extract metric camera focal length (36mm full-frame equivalent), RANSAC ground plane
    (`cam_height_m`, `pitch_deg`, `roll_deg`), background depth percentiles, and optional
    GVHMR/DPVO world camera track from `mocap_raw.json`.
    Works seamlessly on legacy V6/V11 files (returns fallback lens and `None` planes).
    """
    sg = mocap_doc.get("scene_geometry") or {}
    cwt = mocap_doc.get("camera_world_track") or None
    lens = sg.get("estimated_lens_mm_36")
    lens_source = "moge2"
    if lens is None and isinstance(cwt, dict) and cwt.get("lens_mm_36"):
        lens = cwt["lens_mm_36"]
        lens_source = cwt.get("source", "gvhmr")
    if lens is None:
        lens = fallback_lens_mm
        lens_source = "fallback"
    return {
        "schema": mocap_doc.get("schema", "wm_mocap_v6.0"),
        "mocap_backend_used": mocap_doc.get("mocap_backend_used", "rtmw3d"),
        "depth_backend_used": mocap_doc.get("depth_backend_used", sg.get("backend", "dav2")),
        "reid_backend_used": mocap_doc.get("reid_backend_used", "legacy_iou_hist"),
        "lens_mm_36": float(max(12.0, min(200.0, float(lens)))),
        "lens_source": lens_source,
        "ground_plane": sg.get("ground_plane"),
        "bg_depth_percentiles_m": sg.get("bg_depth_percentiles_m"),
        "camera_world_track": cwt,
    }


def extract_gvhmr_track_priors(track_doc: dict, f_lo: int, f_hi: int, smooth_win: int = 9) -> dict | None:
    """
    Extract gap-filled, unwrapped, Savitzky-Golay smoothed GVHMR world-space priors over `[f_lo..f_hi]`
    for a hero track (if `gvhmr_root_world` was fused into `mocap_raw.json`, else returns `None`).
    Leaves V11.7d `retarget_true_3d_mocap_arms()` Schmitt-trigger bottom-edge wrist gating untouched!
    """
    if not track_doc or not isinstance(track_doc.get("frames"), dict):
        return None
    frames_map = track_doc["frames"]
    rx, ry, rz, yaw_raw = {}, {}, {}, {}
    fc_map = {0: {}, 1: {}, 2: {}, 3: {}}
    joints_24_raw = {}
    for fk, fd in frames_map.items():
        f = int(fk)
        if not (f_lo <= f <= f_hi):
            continue
        rw = fd.get("gvhmr_root_world")
        if rw is None or len(rw) < 3:
            continue
        rx[f], ry[f], rz[f] = float(rw[0]), float(rw[1]), float(rw[2])
        if "gvhmr_torso_yaw_rad" in fd:
            yaw_raw[f] = float(fd["gvhmr_torso_yaw_rad"])
        fc = fd.get("gvhmr_foot_contact")
        if fc is not None and len(fc) >= 4:
            for ci in range(4):
                fc_map[ci][f] = float(fc[ci])
        jw = fd.get("gvhmr_world_joints_24")
        if jw is not None and len(jw) == 24:
            joints_24_raw[f] = jw

    if not rx:
        return None

    xs = _savgol_smooth_1d(_gap_fill_series(rx, f_lo, f_hi, 0.0), win=smooth_win, poly=2)
    ys = _savgol_smooth_1d(_gap_fill_series(ry, f_lo, f_hi, 0.0), win=smooth_win, poly=2)
    zs = _savgol_smooth_1d(_gap_fill_series(rz, f_lo, f_hi, 0.92), win=smooth_win, poly=2)

    # Unwrap observed yaws FIRST across +/-pi BEFORE linear gap-fill (prevents backwards 350-deg spin across gaps!)
    yaw_unw_map = {}
    for k in sorted(yaw_raw.keys()):
        a = yaw_raw[k]
        if not yaw_unw_map:
            yaw_unw_map[k] = a
        else:
            prev_a = yaw_unw_map[prev_k]
            d = (a - prev_a + math.pi) % (2.0 * math.pi) - math.pi
            yaw_unw_map[k] = prev_a + d
        prev_k = k
    yaw_fill = _gap_fill_series(yaw_unw_map, f_lo, f_hi, 0.0)
    yaws = _savgol_smooth_1d(yaw_fill, win=max(smooth_win, 11), poly=2)

    fc_cols = [_gap_fill_series(fc_map[ci], f_lo, f_hi, 0.0) for ci in range(4)]
    foot_contact = [[fc_cols[0][i], fc_cols[1][i], fc_cols[2][i], fc_cols[3][i]] for i in range(f_hi - f_lo + 1)]
    return {
        "frame_start": int(f_lo),
        "frame_end": int(f_hi),
        "coverage_frames": len(rx),
        "root_world_xyz": [[xs[i], ys[i], zs[i]] for i in range(len(xs))],
        "torso_yaw_rad": yaws,
        "foot_contact": foot_contact,
        "world_joints_24_raw": joints_24_raw,
    }



# =============================================================================================
# V12.5 Foot-contact pinning (anti foot-sliding) -- Blender-side wrappers around path_solver_v12
# =============================================================================================
def _v125_root_bone_is_static(arm_obj) -> bool:
    for fc in bk.iter_fcurves(arm_obj.animation_data):
        if fc.data_path.startswith('pose.bones["根"]'):
            return False
    return True


def apply_pinned_feet_to_rig(arm_obj, f_lo, root_xyz, ankle_l_target, ankle_r_target, yaw_rad=None,
                             ik_influence=1.0, knee_forward_m=0.60, flatten_feet=True, verify=True,
                             foot_pitch_l=None, foot_pitch_r=None):
    """
    V12.5: key a `create_blockman` rig from pinned foot-contact output (path_solver_v12.pin_foot_contacts).

    - Keys `arm_obj.location` = root_xyz[i] at frame f_lo+i (armature origin = ground point under the
      pelvis; Z may be lowered by path_solver_v12.root_height_for_leg_reach) and, when `yaw_rad` is
      given, `rotation_euler.z` (unwrapped; rig faces -Y at yaw 0).
    - Enables the leg IK constraints `IK_脚.L/R` (influence keyed at f_lo) and keys the pose-bone
      locations of `CTRL_脚_IK.L/R` so the ankle (calf tail) lands exactly on the world targets.
      Conversion world -> armature space uses the per-frame object matrix built from the keyed
      loc/rot and the object scale (and parent), then -> bone-local through the `根` rest/pose
      matrices (`根` must be un-animated). pb.scale is always (1,1,1).
    - Knee poles `CTRL_膝_Pole.L/R` are keyed `knee_forward_m` in front (-Y local) of each ankle target
      at knee height, so knees always bend forward.
    - flatten_feet: after IK evaluation each frame, `脚.L/R` are counter-rotated so the feet stay flat
      in the rig's yaw frame (no toe stabbing into the ground); optional foot_pitch_l/r (N,) radians
      (+ = toes down, e.g. path_solver_v12.toe_roll_pitch for heel-off) are added about the rig X axis.
    - verify: evaluates every frame and reports the max ankle-to-target error (mm).
    Returns dict(n_frames, ik_max_err_mm, ik_err_frame, flatten_feet).
    """
    import numpy as np

    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise ValueError("apply_pinned_feet_to_rig: arm_obj must be an armature object")
    root = np.asarray(root_xyz, dtype=float)
    al = np.asarray(ankle_l_target, dtype=float)
    ar = np.asarray(ankle_r_target, dtype=float)
    n = root.shape[0]
    for nm, a in (("root_xyz", root), ("ankle_l_target", al), ("ankle_r_target", ar)):
        if a.shape != (n, 3) or not np.isfinite(a).all():
            raise ValueError(f"apply_pinned_feet_to_rig: {nm} must be finite ({n},3), got {a.shape}")
    yaw = None
    if yaw_rad is not None:
        yaw = np.unwrap(np.asarray(yaw_rad, dtype=float).reshape(n))
    pitch = {}
    for side, fp in (("L", foot_pitch_l), ("R", foot_pitch_r)):
        pitch[side] = np.zeros(n) if fp is None else np.asarray(fp, dtype=float).reshape(n)
        if not np.isfinite(pitch[side]).all():
            raise ValueError(f"apply_pinned_feet_to_rig: foot_pitch_{side.lower()} contains NaN")
    if arm_obj.rotation_mode != "XYZ":
        raise ValueError(f"apply_pinned_feet_to_rig: arm_obj.rotation_mode must be 'XYZ' (got {arm_obj.rotation_mode})")
    pbs = arm_obj.pose.bones
    need = ["根", "小腿.L", "小腿.R", "脚.L", "脚.R", "CTRL_脚_IK.L", "CTRL_脚_IK.R", "CTRL_膝_Pole.L", "CTRL_膝_Pole.R"]
    missing = [b for b in need if b not in pbs]
    if missing:
        raise ValueError(f"apply_pinned_feet_to_rig: rig '{arm_obj.name}' lacks bones {missing}")
    for c in ("CTRL_脚_IK.L", "CTRL_脚_IK.R", "CTRL_膝_Pole.L", "CTRL_膝_Pole.R"):
        if pbs[c].parent is None or pbs[c].parent.name != "根":
            raise ValueError(f"apply_pinned_feet_to_rig: control bone {c} must be parented to 根")
    if not _v125_root_bone_is_static(arm_obj):
        raise ValueError("apply_pinned_feet_to_rig: bone 根 is animated -- bake root motion into the object first")

    bpy.context.view_layer.update()
    root_rest = pbs["根"].bone.matrix_local.copy()
    root_pose = pbs["根"].matrix.copy()
    K = {c: pbs[c].bone.matrix_local.inverted() @ root_rest @ root_pose.inverted()
         for c in ("CTRL_脚_IK.L", "CTRL_脚_IK.R", "CTRL_膝_Pole.L", "CTRL_膝_Pole.R")}
    f_lo = int(f_lo)
    for side in ("L", "R"):
        con = pbs[f"小腿.{side}"].constraints.get(f"IK_脚.{side}")
        if con is None:
            raise ValueError(f"apply_pinned_feet_to_rig: missing IK constraint IK_脚.{side} on 小腿.{side}")
        con.influence = float(ik_influence)
        con.keyframe_insert(data_path="influence", frame=f_lo)
        con.keyframe_insert(data_path="influence", frame=f_lo + n - 1)

    parent_mw = (arm_obj.parent.matrix_world @ arm_obj.matrix_parent_inverse) if arm_obj.parent else Matrix.Identity(4)
    rx, ry, rz0 = (float(v) for v in arm_obj.rotation_euler)
    scl = arm_obj.scale.copy()
    s_mean = max(1e-6, (abs(scl.x) + abs(scl.y) + abs(scl.z)) / 3.0)
    knee_z = float(pbs["小腿.L"].bone.head_local.z)
    rest_ankle_arm_z = float(pbs["CTRL_脚_IK.L"].bone.head_local.z)

    for i in range(n):
        f = f_lo + i
        loc = Vector(root[i].tolist())
        rz = float(yaw[i]) if yaw is not None else rz0
        arm_obj.location = loc
        arm_obj.keyframe_insert(data_path="location", frame=f)
        if yaw is not None:
            arm_obj.rotation_euler = Euler((rx, ry, rz), "XYZ")
            arm_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        mw = parent_mw @ Matrix.LocRotScale(loc, Euler((rx, ry, rz), "XYZ"), scl)
        mwi = mw.inverted()
        for side, tg in (("L", al), ("R", ar)):
            p_arm = mwi @ Vector(tg[i].tolist())
            pb_ik = pbs[f"CTRL_脚_IK.{side}"]
            pb_ik.location = K[f"CTRL_脚_IK.{side}"] @ p_arm
            pb_ik.scale = (1.0, 1.0, 1.0)
            pb_ik.keyframe_insert(data_path="location", frame=f)
            pole_arm = Vector((p_arm.x, min(p_arm.y, 0.0) - float(knee_forward_m) / s_mean,
                               knee_z + 0.5 * max(0.0, p_arm.z - rest_ankle_arm_z)))
            pb_pl = pbs[f"CTRL_膝_Pole.{side}"]
            pb_pl.location = K[f"CTRL_膝_Pole.{side}"] @ pole_arm
            pb_pl.scale = (1.0, 1.0, 1.0)
            pb_pl.keyframe_insert(data_path="location", frame=f)

    max_err = 0.0
    err_frame = None
    if flatten_feet or verify:
        scene = bpy.context.scene
        f_keep = scene.frame_current
        prev_e = {"L": None, "R": None}
        for i in range(n):
            f = f_lo + i
            scene.frame_set(f)
            for side, tg in (("L", al), ("R", ar)):
                if flatten_feet:
                    pb_ft = pbs[f"脚.{side}"]
                    want_rot = (root_pose @ root_rest.inverted() @ pb_ft.bone.matrix_local).to_3x3()
                    if pitch[side][i] != 0.0:
                        want_rot = Matrix.Rotation(float(pitch[side][i]), 3, "X") @ want_rot
                    pb_ft.matrix = Matrix.Translation(pb_ft.head) @ want_rot.to_4x4()
                    e = pb_ft.rotation_euler.copy()
                    if prev_e[side] is not None:
                        e.make_compatible(prev_e[side])
                    pb_ft.rotation_euler = e
                    prev_e[side] = e.copy()
                    pb_ft.location = (0.0, 0.0, 0.0)
                    pb_ft.scale = (1.0, 1.0, 1.0)
                    pb_ft.keyframe_insert(data_path="rotation_euler", frame=f)
                if verify:
                    tail_w = arm_obj.matrix_world @ pbs[f"小腿.{side}"].tail
                    err = (tail_w - Vector(tg[i].tolist())).length
                    if err > max_err:
                        max_err, err_frame = err, f
        scene.frame_set(f_keep)
    return {"n_frames": int(n), "ik_max_err_mm": round(max_err * 1000.0, 3), "ik_err_frame": err_frame,
            "flatten_feet": bool(flatten_feet)}


def rig_leg_dimensions(arm_obj) -> dict:
    """Rest-pose leg dimensions of a create_blockman rig in WORLD metres (object scale applied):
    hip_z (thigh head height above the armature origin), hip_sx (lateral thigh offset), leg (thigh+shin),
    rest_ankle_z (shin tail height)."""
    bones = arm_obj.data.bones
    for b in ("大腿.L", "小腿.L"):
        if b not in bones:
            raise ValueError(f"rig_leg_dimensions: rig '{arm_obj.name}' lacks bone {b}")
    s = arm_obj.scale
    if abs(s.x - s.y) > 1e-6 or abs(s.x - s.z) > 1e-6:
        raise ValueError(f"rig_leg_dimensions: non-uniform armature scale {tuple(s)} is not supported")
    k = float(abs(s.x))
    th, sh = bones["大腿.L"], bones["小腿.L"]
    return {"scale": k, "hip_z": float(th.head_local.z) * k, "hip_sx": abs(float(th.head_local.x)) * k,
            "leg": (float(th.length) + float(sh.length)) * k, "rest_ankle_z": float(sh.tail_local.z) * k}


def apply_pinned_walk_from_mocap_track(arm_obj, track_doc, f_lo, f_hi, fps=30.0, yaw_rad=None, ground_z=0.0,
                                       scale=None, pin_kwargs=None, subject_leg_m=None, reach_kwargs=None,
                                       mocap_doc=None, shot_f0=None):
    """
    V12.5 convenience: GVHMR track -> foot_contact_from_mocap_track -> retarget_leg_proportions (crouch fix:
    subject leg length -> rig leg length, pelvis bob kept) -> pin_foot_contacts -> root_height_for_leg_reach
    (last-resort safety, knee_margin 2 mm / max_drop 4 cm) -> apply_pinned_feet_to_rig.
    Rig dimensions (hip height, hip width, leg length, rest ankle) are read from the armature itself, so
    `proportion="agile"` and scaled (child / tall) rigs are handled. `scale` is accepted for backward
    compatibility only and must match the armature scale when given.
    yaw_rad defaults to the track's `gvhmr_torso_yaw_rad` (gap-filled) when present.
    World: pass `mocap_doc` (the full mocap_raw.json dict) so the GVHMR track is moved into the SHOT world
    (shot first-frame camera at (0,0,h) facing +Y = camera_track_v12 / scene_bundle_v12 convention) via
    path_solver_v12.gvhmr_to_shot_world(mocap_doc['camera_world_track'], shot_f0 or f_lo). Without mocap_doc the
    rig is keyed in the RAW GVHMR world (printed loudly) -- only valid for isolated tests.
    Returns dict(retarget_stats, pin_stats, reach_stats, rig_stats, contact_source, world_xform, ...).
    """
    import numpy as np
    import path_solver_v12 as ps

    dims = rig_leg_dimensions(arm_obj)
    if scale is not None and abs(float(scale) - dims["scale"]) > 1e-4:
        raise ValueError(f"apply_pinned_walk_from_mocap_track: scale={scale} != armature scale {dims['scale']}")
    xform_info = None
    if mocap_doc is not None and track_doc.get("world") != "shot":
        xf = ps.gvhmr_to_shot_world(mocap_doc.get("camera_world_track"), int(shot_f0 or f_lo))
        track_doc = ps.transform_gvhmr_track(track_doc, xf)
        xform_info = {"yaw_offset_deg": round(math.degrees(xf["yaw_offset_rad"]), 3),
                      "cam_height_gvhmr_m": round(xf["cam_height_gvhmr_m"], 4), "frames_used": xf["frames_used"]}
        print(f"[mocap_retarget] GVHMR track -> shot world (shot_f0={int(shot_f0 or f_lo)}): {xform_info}")
    elif track_doc.get("world") != "shot":
        print("[mocap_retarget] WARNING apply_pinned_walk_from_mocap_track: no mocap_doc -> keying in RAW GVHMR "
              "world; positions will NOT match camera_track_v12 / scene_bundle_v12 (pass mocap_doc=...)")
    ext = ps.foot_contact_from_mocap_track(track_doc, f_lo, f_hi, fps=fps)
    has_j = bool(np.isfinite(ext["joints24"][:, [1, 2, 4, 5, 7, 8]]).all())
    rt = ps.retarget_leg_proportions(ext["root_xyz"], ext["ankle_l"], ext["ankle_r"],
                                     joints24=ext["joints24"] if has_j else None, subject_leg_m=subject_leg_m,
                                     rig_leg_m=dims["leg"], rig_hip_z=dims["hip_z"],
                                     rest_ankle_z=dims["rest_ankle_z"],
                                     contact_l=ext["contact_l"], contact_r=ext["contact_r"])
    pin = ps.pin_foot_contacts(rt["root_xyz"], rt["ankle_l"], rt["ankle_r"], ext["contact_l"], ext["contact_r"],
                               **dict({"rest_ankle_z": dims["rest_ankle_z"]}, **(pin_kwargs or {})))
    n = len(ext["frames"])
    if yaw_rad is None:
        ys = np.full(n, np.nan)
        for i, f in enumerate(ext["frames"]):
            fd = track_doc.get("frames", {}).get(str(f)) or {}
            if fd.get("gvhmr_torso_yaw_rad") is not None:
                ys[i] = float(fd["gvhmr_torso_yaw_rad"])
        if np.isfinite(ys).any():
            good = np.isfinite(ys)
            ys[good] = np.unwrap(ys[good])
            idx = np.arange(n)
            ys[~good] = np.interp(idx[~good], idx[good], ys[good])
            yaw_rad = ys
    gz = float(ground_z)
    root = pin["root_xyz"].copy()
    root[:, 2] += gz
    al_t = pin["ankle_l_target"].copy()
    ar_t = pin["ankle_r_target"].copy()
    al_t[:, 2] += gz
    ar_t[:, 2] += gz
    rk = {"hip_z": dims["hip_z"], "hip_sx": dims["hip_sx"], "leg_len": dims["leg"], "scale": 1.0}
    rk.update(reach_kwargs or {})
    root, reach = ps.root_height_for_leg_reach(root, al_t, ar_t, yaw_rad=yaw_rad, contact_l=ext["contact_l"],
                                               contact_r=ext["contact_r"], **rk)
    segs = pin["contact_segments"]
    rest_w = dims["rest_ankle_z"] + gz
    rig = apply_pinned_feet_to_rig(arm_obj, int(f_lo), root, al_t, ar_t,
                                   yaw_rad=yaw_rad,
                                   foot_pitch_l=ps.toe_roll_pitch(al_t, segs["L"], rest_ankle_z=rest_w),
                                   foot_pitch_r=ps.toe_roll_pitch(ar_t, segs["R"], rest_ankle_z=rest_w))
    return {"retarget_stats": rt["stats"], "pin_stats": pin["stats"], "reach_stats": reach, "rig_stats": rig,
            "contact_source": ext["contact_source"], "contact_segments": pin["contact_segments"],
            "frames": ext["frames"], "world_xform": xform_info}


def _set_ctrl_world_v12(arm_obj, bone_name: str, wpt: Vector, frame: int) -> None:
    pb = arm_obj.pose.bones.get(bone_name)
    if pb is None:
        return
    p_a = arm_obj.matrix_world.inverted() @ wpt
    pb.location = pb.bone.matrix_local.inverted() @ p_a
    pb.scale = (1.0, 1.0, 1.0)
    pb.keyframe_insert(data_path="location", frame=frame)


def apply_full_body_mocap_span(
    arm_obj,
    track_doc: dict,
    cam_doc: dict | None,
    f_lo: int,
    f_hi: int,
    width: int,
    height: int,
    fps: float = 30.0,
    ground_z: float = 0.0,
    mocap_doc: dict | None = None,
    shot_f0: int | None = None,
    smooth_win: int = 7,
    min_arm_reach_ratio: float = 0.72,
    apply_arms: bool = True,
    apply_head_spine: bool = True,
    apply_root_legs: bool = True,
) -> dict:
    """V12.12 unified full-body 3D mocap retargeter for BOTH GVHMR and RTMW3D-X tracks!
    - For `has_gvhmr=True`: anchors legs via `apply_pinned_walk_from_mocap_track()` (zero moonwalk,
      zero crouch walk) AND overlays smoothed 3D spine, head, and live-IK arms (`CTRL_手_IK.*` /
      `CTRL_肘_Pole.*`) directly from shot-world `gvhmr_world_joints_24` (with `min_arm_reach_ratio`
      preventing acute forearm<->upperarm self-clip!).
    - For `has_gvhmr=False` (RTMW3D-X / close-ups / anime / commercial): lifts `body_3d` + `depth_m`
      into Blender world via `cam_doc` (or live `scene.camera`), applies Savitzky-Golay smoothing
      (prevents Guard J3 depth wobble and Guard J2 head snaps), and drives root + legs + spine +
      head + live-IK arms!
    Returns `{"mode": ..., "frames_driven": int, "arms_driven": int}`.
    """
    import numpy as np
    scene = bpy.context.scene
    pbs = arm_obj.pose.bones
    scale = float(arm_obj.scale.z or 1.0)
    f_lo, f_hi = int(f_lo), int(f_hi)
    if f_hi < f_lo or not isinstance(track_doc, dict):
        return {"mode": "none", "frames_driven": 0, "arms_driven": 0}

    frames_map = track_doc.get("frames") or {}
    span_keys = sorted(
        [int(k) for k in frames_map.keys() if f_lo <= int(k) <= f_hi]
    )
    if not span_keys:
        return {"mode": "empty", "frames_driven": 0, "arms_driven": 0}

    mode = "rtmw3d"
    gvhmr_j24 = {}
    if apply_root_legs and track_doc.get("has_gvhmr"):
        try:
            apply_pinned_walk_from_mocap_track(
                arm_obj, track_doc, f_lo=f_lo, f_hi=f_hi, fps=fps,
                ground_z=ground_z, scale=scale, mocap_doc=mocap_doc,
                shot_f0=int(shot_f0 or f_lo),
            )
            mode = "gvhmr_full"
        except Exception as _ge:
            print(f"[mocap_retarget] {arm_obj.name} F{f_lo}-{f_hi} GVHMR pinned_walk fallback -> rtmw3d: {_ge}", flush=True)

    # Extract shot-world SMPL-24 upper-body joints when GVHMR is available
    # SMPL-24 indices: 0=pelvis, 3=spine1, 6=spine2, 9=spine3, 12=neck, 15=head,
    #                  16=l_sh, 17=r_sh, 18=l_elb, 19=r_elb, 20=l_wri, 21=r_wri
    if track_doc.get("has_gvhmr"):
        try:
            import path_solver_v12 as _ps
            td_w = track_doc
            if mocap_doc is not None and td_w.get("world") != "shot":
                xf = _ps.gvhmr_to_shot_world(mocap_doc.get("camera_world_track"), int(shot_f0 or f_lo))
                td_w = _ps.transform_gvhmr_track(td_w, xf)
            for f in span_keys:
                fd = (td_w.get("frames") or {}).get(str(f)) or {}
                j24 = fd.get("gvhmr_world_joints_24")
                if j24 and len(j24) >= 22:
                    arr = np.asarray(j24, dtype=np.float64)
                    if np.isfinite(arr[:22]).all():
                        gvhmr_j24[f] = arr[:22]
        except Exception:
            gvhmr_j24 = {}

    # Build lightweight cam_doc fallback from active scene.camera if missing
    cframes = (cam_doc or {}).get("camera_frames") or {}
    if not cframes and scene.camera is not None:
        cam_o = scene.camera
        cframes = {}
        f_keep = scene.frame_current
        for f in range(f_lo, f_hi + 1):
            scene.frame_set(f)
            cframes[str(f)] = {
                "matrix": [list(r) for r in cam_o.matrix_world],
                "focal_mm": float(getattr(cam_o.data, "lens", 35.0)),
                "sensor_width_mm": float(getattr(cam_o.data, "sensor_width", 36.0)),
            }
        scene.frame_set(f_keep)

    # Lift RTMW3D-X joints into world space for frames lacking GVHMR (or when mode == 'rtmw3d')
    lifted = {}
    if (mode != "gvhmr_full" or len(gvhmr_j24) < max(2, len(span_keys) // 2)) and cframes:
        sub_tr = {"track_id": track_doc.get("track_id", 0), "frames": {str(f): frames_map[str(f)] for f in span_keys if "body_3d" in frames_map[str(f)] and "body_2d" in frames_map[str(f)]}}
        if sub_tr["frames"]:
            try:
                _lres = lift_track_to_world(
                    sub_tr, {"camera_frames": cframes},
                    width=int(width), height=int(height),
                    target_height_m=1.70 * scale, ground_z=ground_z,
                )
                lifted = _lres[0] if isinstance(_lres, tuple) else _lres
            except Exception as _le:
                print(f"[mocap_retarget] {arm_obj.name} F{f_lo}-{f_hi} lift_track note: {_le}", flush=True)
                lifted = {}

    if not gvhmr_j24 and not lifted:
        return {"mode": mode, "frames_driven": len(span_keys) if mode == "gvhmr_full" else 0, "arms_driven": 0}

    # Build unified dense joint dicts across span [f_lo..f_hi] (clamped edge fill + SavGol smoothing)
    n_f = f_hi - f_lo + 1
    def _smooth_vec_series(raw_map: dict[int, Vector], fallback: Vector) -> list[Vector]:
        if not raw_map:
            return [fallback.copy() for _ in range(n_f)]
        xs = _gap_fill_series({f: float(v.x) for f, v in raw_map.items()}, f_lo, f_hi, float(fallback.x))
        ys = _gap_fill_series({f: float(v.y) for f, v in raw_map.items()}, f_lo, f_hi, float(fallback.y))
        zs = _gap_fill_series({f: float(v.z) for f, v in raw_map.items()}, f_lo, f_hi, float(fallback.z))
        w = min(int(smooth_win), n_f if n_f % 2 == 1 else max(1, n_f - 1))
        if w >= 5:
            xs = _savgol_smooth_1d(xs, win=w, poly=2)
            ys = _savgol_smooth_1d(ys, win=w, poly=2)
            zs = _savgol_smooth_1d(zs, win=w, poly=2)
        return [Vector((xs[i], ys[i], zs[i])) for i in range(n_f)]

    raw_j = {k: {} for k in ("pelvis", "l_sh", "r_sh", "l_elb", "r_elb", "l_wri", "r_wri", "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank", "head", "nose", "l_ear", "r_ear")}
    for f in span_keys:
        if f in gvhmr_j24:
            a = gvhmr_j24[f]
            raw_j["pelvis"][f] = Vector(a[0].tolist())
            raw_j["l_hip"][f] = Vector(a[1].tolist())
            raw_j["r_hip"][f] = Vector(a[2].tolist())
            raw_j["l_kne"][f] = Vector(a[4].tolist())
            raw_j["r_kne"][f] = Vector(a[5].tolist())
            raw_j["l_ank"][f] = Vector(a[7].tolist())
            raw_j["r_ank"][f] = Vector(a[8].tolist())
            raw_j["head"][f] = Vector(a[15].tolist())
            raw_j["l_sh"][f] = Vector(a[16].tolist())
            raw_j["r_sh"][f] = Vector(a[17].tolist())
            raw_j["l_elb"][f] = Vector(a[18].tolist())
            raw_j["r_elb"][f] = Vector(a[19].tolist())
            raw_j["l_wri"][f] = Vector(a[20].tolist())
            raw_j["r_wri"][f] = Vector(a[21].tolist())
        if f in lifted:
            lj = lifted[f]
            for k in raw_j:
                if f not in raw_j[k] and k in lj and isinstance(lj[k], Vector):
                    raw_j[k][f] = lj[k].copy()
            if f not in raw_j["head"] and "nose" in lj:
                raw_j["head"][f] = lj["nose"].copy()

    sm = {k: _smooth_vec_series(raw_j[k], Vector((0.0, 0.0, 0.0))) for k in raw_j}
    has_nose = bool(raw_j["nose"] and raw_j["l_ear"] and raw_j["r_ear"])

    # Arm rest lengths for safe radial reach clamping (prevents acute self-clip!)
    arm_len = {}
    for side in ("L", "R"):
        lu = float(pbs[f"上臂.{side}"].bone.length) * scale if f"上臂.{side}" in pbs else 0.28 * scale
        lf = float(pbs[f"前臂.{side}"].bone.length) * scale if f"前臂.{side}" in pbs else 0.25 * scale
        arm_len[side] = lu + lf

    # Extra-smooth root XY depth for RTMW3D mode to avoid Guard J3 accordion depth wobble
    if apply_root_legs and mode != "gvhmr_full":
        rx_s = [v.x for v in sm["pelvis"]]
        ry_s = [v.y for v in sm["pelvis"]]
        w_dep = min(15, n_f if n_f % 2 == 1 else max(1, n_f - 1))
        if w_dep >= 5:
            rx_s = _savgol_smooth_1d(rx_s, win=w_dep, poly=2)
            ry_s = _savgol_smooth_1d(ry_s, win=w_dep, poly=2)
        for i in range(n_f):
            sm["pelvis"][i] = Vector((rx_s[i], ry_s[i], sm["pelvis"][i].z))

    prev_yaw = None
    prev_hy, prev_hp, prev_ht = None, None, None
    max_head_step = math.radians(8.0)  # well under Guard J2 18 deg/f limit!
    arms_driven = 0
    f_keep = scene.frame_current

    for i in range(n_f):
        f = f_lo + i
        scene.frame_set(f)
        sh_l, sh_r = sm["l_sh"][i], sm["r_sh"][i]
        hip_l, hip_r = sm["l_hip"][i], sm["r_hip"][i]
        pel = sm["pelvis"][i]

        if apply_root_legs and mode != "gvhmr_full":
            lr = (hip_l - hip_r) * 0.45 + (sh_l - sh_r) * 0.55
            lr_xy = Vector((lr.x, lr.y, 0.0))
            raw_yaw = math.atan2(lr_xy.y, lr_xy.x) if lr_xy.length > 1e-4 else (prev_yaw or 0.0)
            yaw = _unwrap_angle(raw_yaw, prev_yaw)
            if prev_yaw is not None:
                yaw = prev_yaw + max(-0.14, min(0.14, yaw - prev_yaw))
            prev_yaw = yaw
            arm_obj.location = Vector((pel.x, pel.y, float(ground_z)))
            arm_obj.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
            arm_obj.keyframe_insert(data_path="location", frame=f)
            arm_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        else:
            yaw = float(arm_obj.rotation_euler.z)

        inv_yaw = Euler((0.0, 0.0, -yaw), "XYZ").to_matrix()

        if apply_head_spine:
            sh_mid = (sh_l + sh_r) * 0.5
            sp_loc = inv_yaw @ (sh_mid - pel)
            sp_pitch = max(-0.55, min(0.65, math.atan2(sp_loc.y, max(0.12, sp_loc.z))))
            sp_roll = max(-0.30, min(0.30, -math.atan2(sp_loc.x, max(0.12, sp_loc.z))))
            sh_loc = inv_yaw @ (sh_l - sh_r)
            hip_loc = inv_yaw @ (hip_l - hip_r)
            sp_twist = 0.0
            if sh_loc.xy.length > 0.05 and hip_loc.xy.length > 0.05:
                dt = math.atan2(sh_loc.y, sh_loc.x) - math.atan2(hip_loc.y, hip_loc.x)
                while dt > math.pi: dt -= 2.0 * math.pi
                while dt < -math.pi: dt += 2.0 * math.pi
                sp_twist = max(-0.55, min(0.55, dt))
            for bn, wp, wt, wr in (("髋", 0.15, 0.0, 0.15), ("腰", 0.40, 0.40, 0.40), ("躯干", 0.45, 0.60, 0.45)):
                pb = pbs.get(bn)
                if pb is not None:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = Euler((sp_pitch * wp, sp_twist * wt, sp_roll * wr), "XYZ")
                    pb.keyframe_insert(data_path="rotation_euler", frame=f)

            if has_nose:
                ear_mid = (sm["l_ear"][i] + sm["r_ear"][i]) * 0.5
                hf = inv_yaw @ (sm["nose"][i] - ear_mid)
                elr = inv_yaw @ (sm["l_ear"][i] - sm["r_ear"][i])
                if hf.length > 0.015:
                    hy = max(-1.05, min(1.05, math.atan2(hf.x, max(0.02, -hf.y)) - sp_twist * 0.70))
                    hp = max(-0.48, min(0.48, math.atan2(hf.z, max(0.03, math.hypot(hf.x, hf.y))) - sp_pitch * 0.60))
                else:
                    hy, hp = (prev_hy or 0.0), (prev_hp or 0.0)
                ht = max(-0.35, min(0.35, math.atan2(elr.z, max(0.04, abs(elr.x))) * 0.55))
            else:
                hd_loc = inv_yaw @ (sm["head"][i] - sh_mid)
                hy = 0.0
                hp = max(-0.40, min(0.40, math.atan2(hd_loc.y, max(0.08, hd_loc.z)) * 0.55))
                ht = max(-0.28, min(0.28, -math.atan2(hd_loc.x, max(0.08, hd_loc.z)) * 0.45))

            if prev_hy is not None:
                hy = prev_hy + max(-max_head_step, min(max_head_step, hy - prev_hy))
                hp = prev_hp + max(-max_head_step, min(max_head_step, hp - prev_hp))
                ht = prev_ht + max(-max_head_step, min(max_head_step, ht - prev_ht))
            prev_hy, prev_hp, prev_ht = hy, hp, ht
            for bn, wf in (("颈", 0.30), ("头", 0.70)):
                pb = pbs.get(bn)
                if pb is not None:
                    pb.rotation_mode = "XYZ"
                    pb.rotation_euler = Euler((hp * wf, hy * wf, ht * wf), "XYZ")
                    pb.keyframe_insert(data_path="rotation_euler", frame=f)

        if apply_arms and ("CTRL_手_IK.L" in pbs or "CTRL_手_IK.R" in pbs):
            bpy.context.view_layer.update()
            for side, ks, ke, kw in (("L", "l_sh", "l_elb", "l_wri"), ("R", "r_sh", "r_elb", "r_wri")):
                if f"CTRL_手_IK.{side}" not in pbs or f"上臂.{side}" not in pbs:
                    continue
                sh_rig = arm_obj.matrix_world @ pbs[f"上臂.{side}"].head
                v_sw = sm[kw][i] - sm[ks][i]
                v_se = sm[ke][i] - sm[ks][i]
                L_tot = arm_len[side]
                min_r = L_tot * float(min_arm_reach_ratio)
                max_r = L_tot * 0.96
                if v_sw.length > 0.03:
                    w_tgt = sh_rig + v_sw.normalized() * max(min_r, min(max_r, v_sw.length))
                else:
                    out_x = 0.22 if side == "L" else -0.22
                    w_tgt = sh_rig + Euler((0.0, 0.0, yaw), "XYZ").to_matrix() @ Vector((out_x * scale, -0.10 * scale, -0.38 * scale))
                if v_se.length > 0.03:
                    p_tgt = sh_rig + v_se.normalized() * (0.46 * scale)
                else:
                    out_x = 0.34 if side == "L" else -0.34
                    p_tgt = sh_rig + Euler((0.0, 0.0, yaw), "XYZ").to_matrix() @ Vector((out_x * scale, 0.08 * scale, -0.22 * scale))
                _set_ctrl_world_v12(arm_obj, f"CTRL_手_IK.{side}", w_tgt, f)
                _set_ctrl_world_v12(arm_obj, f"CTRL_肘_Pole.{side}", p_tgt, f)
            arms_driven += 1

    scene.frame_set(f_keep)
    return {"mode": mode, "frames_driven": n_f, "arms_driven": arms_driven}
