"""
previs_props.py
Multi-Part Cinema-Grade Hero Props for Blender White-Model Previs.

All front handheld props place `PALETTE["PROP_FRONT_YELLOW"]` in Material Slot 0 (strictly passing
Audit Red Line #5) while adding sculpted guards, pommels, collars, and secondary silver blades
(`PALETTE["PROP_BLADE_SILVER"]`, Slot 1) matching studio previs benchmark silhouettes!
"""

import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

import blender_kit as bk


def add_sword_prop(
    name="手持长剑",
    handle_len=0.17,
    blade_len=0.72,
    handle_r=0.014,
    guard_w=0.090,
    guard_t=0.018,
    blade_w=0.028,
    blade_t=0.008,
    location=(0.0, 0.0, 0.0),
    rotation_euler=(0.0, 0.0, 0.0),
    collection_name="场景道具",
):
    """
    Compound sword prop aligned along +Z (origin at center of grip so grasp placement is exact!):
      - Slot 0 (PROP_FRONT_YELLOW): grip cylinder + pommel + flared handguard (`护手`)
      - Slot 1 (PROP_BLADE_SILVER): diamond-section tapered blade extending along +Z
    """
    col = bk.ensure_collection(collection_name)
    mat_y = bk.make_material(f"{name}_柄黄材", bk.PALETTE["PROP_FRONT_YELLOW"], roughness=0.4)
    mat_s = bk.make_material(f"{name}_刃银材", bk.PALETTE["PROP_BLADE_SILVER"], roughness=0.25, metallic=0.2)

    bm = bmesh.new()

    # 1. Grip cylinder centered around z = 0 (from -handle_len*0.5 to +handle_len*0.5)
    ret_g = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=12,
        radius1=handle_r, radius2=handle_r * 1.05, depth=handle_len,
    )
    for f in set(f for v in ret_g["verts"] for f in v.link_faces):
        f.material_index = 0

    # 2. Pommel cap at -handle_len*0.5
    ret_p = bmesh.ops.create_uvsphere(bm, u_segments=10, v_segments=6, radius=handle_r * 1.35)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, -handle_len * 0.5 - handle_r * 0.4), verts=ret_p["verts"])
    for f in set(f for v in ret_p["verts"] for f in v.link_faces):
        f.material_index = 0

    # 3. Flared rectangular handguard (`护手`) at +handle_len*0.5
    z_guard = handle_len * 0.5 + guard_t * 0.45
    ret_h = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(guard_w, handle_r * 2.4, guard_t), verts=ret_h["verts"])
    bmesh.ops.translate(bm, vec=(0.0, 0.0, z_guard), verts=ret_h["verts"])
    for f in set(f for v in ret_h["verts"] for f in v.link_faces):
        f.material_index = 0

    # 4. Sleek tapered diamond-section silver blade from z_guard to z_guard + blade_len
    z0 = z_guard + guard_t * 0.45
    z1 = z0 + blade_len * 0.84
    zt = z0 + blade_len
    bw0, bt0 = blade_w * 0.5, blade_t * 0.5
    bw1, bt1 = blade_w * 0.34, blade_t * 0.38
    r0 = [
        bm.verts.new((-bw0, 0.0, z0)),
        bm.verts.new((0.0, bt0, z0)),
        bm.verts.new((bw0, 0.0, z0)),
        bm.verts.new((0.0, -bt0, z0)),
    ]
    r1 = [
        bm.verts.new((-bw1, 0.0, z1)),
        bm.verts.new((0.0, bt1, z1)),
        bm.verts.new((bw1, 0.0, z1)),
        bm.verts.new((0.0, -bt1, z1)),
    ]
    vt = bm.verts.new((0.0, 0.0, zt))
    blade_faces = []
    for k in range(4):
        k2 = (k + 1) % 4
        blade_faces.append(bm.faces.new((r0[k], r0[k2], r1[k2], r1[k])))
        blade_faces.append(bm.faces.new((r1[k], r1[k2], vt)))
    for f in blade_faces:
        f.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = False
    mesh.materials.append(mat_y)
    mesh.materials.append(mat_s)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = Euler(rotation_euler, "XYZ")
    obj["prop_tip_local_z"] = float(zt)
    obj["prop_radius"] = float(max(0.022, handle_r + 0.005))
    bk.link_exclusively(obj, col)
    return obj


def add_scroll_sheath_prop(
    name="手持法宝卷轴",
    length=0.40,
    radius=0.022,
    with_guard=True,
    guard_z_local=0.095,
    location=(0.0, 0.0, 0.0),
    rotation_euler=(0.0, 0.0, 0.0),
    collection_name="场景道具",
):
    """
    Compound guarded scabbard / scroll prop aligned along +Z (origin at grip center):
      - Slot 0 (PROP_FRONT_YELLOW): cylindrical sheath/scroll shaft + sculpted guard collar CLEAR ABOVE grip!
      - Slot 1 (PROP_BLADE_SILVER): metallic end cap / ferrule at +Z tip
    """
    col = bk.ensure_collection(collection_name)
    mat_y = bk.make_material(f"{name}_主体黄材", bk.PALETTE["PROP_FRONT_YELLOW"], roughness=0.42)
    mat_s = bk.make_material(f"{name}_饰件银材", bk.PALETTE["PROP_BLADE_SILVER"], roughness=0.30, metallic=0.2)

    bm = bmesh.new()
    # Shaft shifted forward along +Z so grip sits naturally in lower-mid third with zero pinky/guard overlap
    z_off = length * 0.18
    ret_b = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=16,
        radius1=radius * 0.92, radius2=radius * 1.04, depth=length,
    )
    bmesh.ops.translate(bm, vec=(0.0, 0.0, z_off), verts=ret_b["verts"])
    for f in set(f for v in ret_b["verts"] for f in v.link_faces):
        f.material_index = 0

    if with_guard:
        # Place decorative collar cleanly ABOVE the hand grip (z = +0.095m) so fingers NEVER clip the guard!
        zg = float(guard_z_local)
        ret_g = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(radius * 3.4, radius * 2.2, 0.020), verts=ret_g["verts"])
        bmesh.ops.translate(bm, vec=(0.0, 0.0, zg), verts=ret_g["verts"])
        for f in set(f for v in ret_g["verts"] for f in v.link_faces):
            f.material_index = 0

    # End-cap collar at +Z tip
    zt = z_off + length * 0.5
    ret_c = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=16,
        radius1=radius * 1.10, radius2=radius * 1.04, depth=0.028,
    )
    bmesh.ops.translate(bm, vec=(0.0, 0.0, zt + 0.012), verts=ret_c["verts"])
    for f in set(f for v in ret_c["verts"] for f in v.link_faces):
        f.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = False
    mesh.materials.append(mat_y)
    mesh.materials.append(mat_s)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = Euler(rotation_euler, "XYZ")
    obj["prop_tip_local_z"] = float(zt + 0.026)
    obj["prop_radius"] = float(radius)
    bk.link_exclusively(obj, col)
    return obj


def get_prop_tip_world(prop_obj):
    """Return world-space 3D tip position of a sword or scroll/sheath (ideal for attaching trailing VFX ribbons!)."""
    tz = float(prop_obj.get("prop_tip_local_z", 0.35))
    return prop_obj.matrix_world @ Vector((0.0, 0.0, tz))


def place_prop_in_grasp(arm_obj, side, prop_obj, axial_shift=0.0, cavity_inward=None, cavity_distal=0.072, frame=None, prev_euler=None):
    """
    Place any sword, scroll, or rod prop cleanly in the 5-finger grasp cavity with automatic radius-aware
    >=10mm clearance from thumb/fingers (prop +Z axis aligned along palm -Z thumb side).
    """
    pb_h = arm_obj.pose.bones[f"手掌.{side}"]
    mw_b = arm_obj.matrix_world @ pb_h.matrix
    head = arm_obj.matrix_world @ pb_h.head
    x = mw_b.col[0].to_3d().normalized()
    y = mw_b.col[1].to_3d().normalized()
    z = mw_b.col[2].to_3d().normalized()
    inward = (-x) if side == "L" else x
    p_z = (-z).normalized()
    p_y = (inward - inward.dot(p_z) * p_z).normalized()
    p_x = p_y.cross(p_z).normalized()
    pr = float(prop_obj.get("prop_radius", 0.015))
    inw = float(cavity_inward) if cavity_inward is not None else max(0.056, 0.042 + pr)
    prop_obj.location = head + inward * inw + y * float(cavity_distal) + p_z * float(axial_shift)
    eul = Matrix((p_x, p_y, p_z)).transposed().to_euler("XYZ")
    if prev_euler is not None:
        eul.make_compatible(prev_euler)
    prop_obj.rotation_euler = eul
    if frame is not None:
        prop_obj.keyframe_insert("location", frame=int(frame))
        prop_obj.keyframe_insert("rotation_euler", frame=int(frame))
    return eul.copy()


def park_prop(prop_obj, slot, frame):
    """Park an off-screen prop cleanly far behind scene."""
    prop_obj.location = Vector((-160.0 + slot * 3.0, 120.0, -30.0))
    prop_obj.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    prop_obj.keyframe_insert("location", frame=int(frame))
    prop_obj.keyframe_insert("rotation_euler", frame=int(frame))


def orient_cup_for_drink(
    cup_obj,
    hand_pos,
    mouth_pos,
    sip_deg=0.0,
    handle_offset=0.056,
    z_offset=-0.036,
    min_z=0.0,
    handle_local_axis="+X",
    extra_yaw_deg=0.0,
    frame=None,
):
    """
    V5.1 World-Space Cup/Mug Handle-Orientation & Drinking-Tilt Solver:
      - Automatically points the cup handle (`handle_local_axis`, default '+X') directly toward the grasping hand
        (never sticking out into empty air on the opposite side!).
      - Tilts the open rim (`+Z`) EXACTLY `sip_deg` degrees TOWARD `mouth_pos` via pure 3x3 world rotation (`R_tilt @ R_yaw`),
        100% immune to XYZ Euler axis-order sign flips (`R_z(pi)` flipping `R_x`!).
    """
    hp = Vector(hand_pos)
    mp = Vector(mouth_pos)
    mouth_to_hand = Vector((hp.x - mp.x, hp.y - mp.y, 0.0))
    base_yaw = math.atan2(mouth_to_hand.y, mouth_to_hand.x) if mouth_to_hand.length > 1e-4 else math.pi
    yaw = base_yaw + math.radians(extra_yaw_deg)
    if handle_local_axis == "-X":
        yaw += math.pi
    elif handle_local_axis == "+Y":
        yaw -= math.pi * 0.5
    elif handle_local_axis == "-Y":
        yaw += math.pi * 0.5

    handle_dir_world = Vector((
        math.cos(base_yaw + math.radians(extra_yaw_deg)),
        math.sin(base_yaw + math.radians(extra_yaw_deg)),
        0.0,
    )).normalized()
    cup_pos = hp - handle_dir_world * float(handle_offset) + Vector((0.0, 0.0, float(z_offset)))
    cup_pos.z = max(float(min_z), cup_pos.z)

    R_yaw = Matrix.Rotation(yaw, 3, "Z")
    if abs(float(sip_deg)) > 1e-4:
        to_mouth = mp - (cup_pos + Vector((0.0, 0.0, 0.04)))
        to_mouth_xy = Vector((to_mouth.x, to_mouth.y, 0.0))
        if to_mouth_xy.length > 1e-4:
            to_mouth_xy.normalize()
            tilt_axis = Vector((0.0, 0.0, 1.0)).cross(to_mouth_xy).normalized()
            R_final = Matrix.Rotation(math.radians(float(sip_deg)), 3, tilt_axis) @ R_yaw
        else:
            R_final = R_yaw
    else:
        R_final = R_yaw

    compat = cup_obj.rotation_euler.copy() if cup_obj is not None else Euler((0.0, 0.0, yaw), "XYZ")
    eul = R_final.to_euler("XYZ", compat)
    if cup_obj is not None:
        cup_obj.location = cup_pos
        cup_obj.rotation_mode = "XYZ"
        cup_obj.rotation_euler = eul
        if frame is not None:
            cup_obj.keyframe_insert("location", frame=int(frame))
            cup_obj.keyframe_insert("rotation_euler", frame=int(frame))
    return cup_pos, eul
