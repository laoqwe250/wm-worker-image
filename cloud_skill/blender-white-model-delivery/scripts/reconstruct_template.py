"""
Self-contained Blender Scene Reconstruction & Verification Entry (reconstruct.py — V4.0).
Reads model_3d/reconstruction/scene.json and rebuilds the full editable 3D scene
(collections, materials, meshes, articulated 46-bone mannequin rigs with feet/waist/neck/5-finger hands,
pose-bone base transforms, full IK & object constraints, bone/object parenting, cameras, timeline
camera-switch markers, Workbench matte settings, and exact keyframe F-curves with original
CONSTANT/LINEAR/BEZIER interpolation & handles) into a NEW .blend file without overwriting the formal main project.

V4.0 Upgrades (Fixes Delivery QA #4 & #5):
  - Restores exact EditBone properties, PoseBone base location/rotation/scale/IK-limits, and full IK/object constraints.
  - Restores exact keyframe interpolation (`CONSTANT` / `LINEAR` / `BEZIER`) AND Bezier handle coordinates.
  - ZERO `except: pass` silent error swallowing — raises immediately on any keyframe or constraint failure!
  - Built-in `--verify-against <orig.blend> --report-out <reconstruction_report.json>` mode that measures
    real 3D world-space parity (in mm) across sampled frames for EVERY bone head/tail, mesh object, and active camera!

Usage:
  blender -b --factory-startup -P reconstruct.py -- --input scene.json --output rebuilt_out/reconstructed.blend
  blender -b --factory-startup -P reconstruct.py -- --input scene.json --output rebuilt_out/reconstructed.blend \
      --verify-against ../<id>.blend --report-out ../../meta/reconstruction_report.json
"""

import argparse
import hashlib
import json
import math
import os
import sys
import bpy
from mathutils import Vector, Matrix, Euler, Quaternion


def parse_cli():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Rebuild .blend from scene.json and optionally verify 3D parity")
    default_in = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene.json")
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rebuilt_output", "reconstructed.blend")
    parser.add_argument("--input", default=default_in, help="Path to scene.json")
    parser.add_argument("--output", default=default_out, help="Output .blend path (never overwrites main .blend)")
    parser.add_argument("--verify-against", default="", help="Optional original .blend path for exact 3D parity verification")
    parser.add_argument("--report-out", default="", help="Optional JSON path to write reconstruction_report.json")
    parser.add_argument("--max-err-mm", type=float, default=2.0, help="Max allowed bone/mesh world position error in mm (default 2.0)")
    return parser.parse_args(argv)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _iter_fcurves(anim_data):
    if not anim_data or not anim_data.action:
        return
    act = anim_data.action
    if hasattr(act, "fcurves"):
        for fc in act.fcurves:
            yield fc
        return
    if hasattr(act, "layers"):
        slot = getattr(anim_data, "action_slot", None)
        for layer in act.layers:
            for strip in layer.strips:
                if slot is not None and hasattr(strip, "channelbag"):
                    cb = strip.channelbag(slot)
                    if cb:
                        for fc in cb.fcurves:
                            yield fc
                        continue
                if hasattr(strip, "channelbags"):
                    for cb in strip.channelbags:
                        for fc in cb.fcurves:
                            yield fc


def _find_fcurve(anim_data, data_path, array_index):
    for fc in _iter_fcurves(anim_data):
        if fc.data_path == data_path and int(fc.array_index) == int(array_index):
            return fc
    return None


def _apply_constraints(owner_constraints, con_list, obj_map):
    for cd in con_list:
        ctype = cd.get("type")
        if not ctype:
            continue
        con = owner_constraints.new(type=ctype)
        con.name = cd.get("name", con.name)
        if "influence" in cd and hasattr(con, "influence"):
            con.influence = float(cd["influence"])
        if "mute" in cd and hasattr(con, "mute"):
            con.mute = bool(cd["mute"])
        tname = cd.get("target")
        if tname and tname in obj_map and hasattr(con, "target"):
            con.target = obj_map[tname]
        if cd.get("subtarget") and hasattr(con, "subtarget"):
            con.subtarget = cd["subtarget"]

        if ctype == "IK":
            pt = cd.get("pole_target")
            if pt and pt in obj_map:
                con.pole_target = obj_map[pt]
            if cd.get("pole_subtarget"):
                con.pole_subtarget = cd["pole_subtarget"]
            if "pole_angle" in cd:
                con.pole_angle = float(cd["pole_angle"])
            if "chain_count" in cd:
                con.chain_count = int(cd["chain_count"])
            for attr in ("use_tail", "use_stretch", "use_rotation"):
                if attr in cd:
                    setattr(con, attr, bool(cd[attr]))
            if "iterations" in cd:
                con.iterations = int(cd["iterations"])
            if "weight" in cd:
                con.weight = float(cd["weight"])
            if "orient_weight" in cd:
                con.orient_weight = float(cd["orient_weight"])
        elif ctype in ("COPY_LOCATION", "COPY_ROTATION", "COPY_SCALE", "COPY_TRANSFORMS"):
            for attr in ("use_x", "use_y", "use_z", "invert_x", "invert_y", "invert_z", "use_offset", "target_space", "owner_space", "mix_mode"):
                if attr in cd and hasattr(con, attr):
                    setattr(con, attr, cd[attr])
            if "head_tail" in cd and hasattr(con, "head_tail"):
                con.head_tail = float(cd["head_tail"])
        elif ctype == "TRACK_TO":
            if "track_axis" in cd:
                con.track_axis = cd["track_axis"]
            if "up_axis" in cd:
                con.up_axis = cd["up_axis"]


def rebuild_scene(scene_json_path, output_blend_path):
    with open(scene_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    # 1. Scene baseline & render settings
    base = data.get("scene_baseline", {})
    scene.frame_start = int(base.get("frame_start", 1))
    scene.frame_end = int(base.get("frame_end", 100))
    scene.render.fps = int(base.get("fps", 30))
    scene.render.fps_base = float(base.get("fps_base", 1.0))
    scene.render.resolution_x = int(base.get("resolution_x", 1920))
    scene.render.resolution_y = int(base.get("resolution_y", 1080))
    scene.render.resolution_percentage = int(base.get("resolution_percentage", 100))

    cam_render = data.get("cameras_and_render", {})
    scene.render.engine = cam_render.get("render_engine", "BLENDER_WORKBENCH")
    vs = cam_render.get("view_settings", {})
    if "view_transform" in vs:
        scene.view_settings.view_transform = vs["view_transform"]
    if "look" in vs:
        scene.view_settings.look = vs["look"]
    if "exposure" in vs:
        scene.view_settings.exposure = float(vs["exposure"])
    if "gamma" in vs:
        scene.view_settings.gamma = float(vs["gamma"])

    wb = cam_render.get("workbench_shading", {})
    if wb and hasattr(scene, "display"):
        sh = scene.display.shading
        for k in ("light", "studio_light", "color_type", "show_cavity", "cavity_type",
                  "cavity_ridge_factor", "cavity_valley_factor", "show_object_outline",
                  "show_shadows", "show_xray", "show_specular_highlight", "background_type"):
            if k in wb and wb[k] is not None and hasattr(sh, k):
                setattr(sh, k, wb[k])
        if "object_outline_color" in wb:
            sh.object_outline_color = tuple(wb["object_outline_color"][:3])
        if "background_color" in wb:
            sh.background_color = tuple(wb["background_color"][:3])

    world_cfg = cam_render.get("world", {})
    world = bpy.data.worlds.new(world_cfg.get("name", "World"))
    scene.world = world
    if "color" in world_cfg:
        world.color = tuple(world_cfg["color"][:3])

    # 2. Collections hierarchy
    col_map = {scene.collection.name: scene.collection, "Scene Collection": scene.collection}

    def build_col_tree(node, parent_col):
        cname = node["name"]
        if cname in ("Scene Collection", "Master Collection") and parent_col == scene.collection:
            cur = scene.collection
        else:
            cur = bpy.data.collections.get(cname)
            if cur is None:
                cur = bpy.data.collections.new(cname)
            if cur.name not in [c.name for c in parent_col.children]:
                parent_col.children.link(cur)
        col_map[cname] = cur
        for ch in node.get("children", []):
            build_col_tree(ch, cur)

    if "collection_tree" in data:
        build_col_tree(data["collection_tree"], scene.collection)

    # 3. Materials
    mat_map = {}
    for m in data.get("materials", []):
        mat = bpy.data.materials.new(name=m["name"])
        dc = m.get("diffuse_color", [0.8, 0.8, 0.8, 1.0])
        mat.diffuse_color = tuple(dc)
        mat.roughness = float(m.get("roughness", 0.72))
        mat.metallic = float(m.get("metallic", 0.0))
        if mat.node_tree:
            for n in mat.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    if "Base Color" in n.inputs:
                        n.inputs["Base Color"].default_value = tuple(dc)
                    if "Roughness" in n.inputs:
                        n.inputs["Roughness"].default_value = float(m.get("roughness", 0.72))
                    if "Alpha" in n.inputs and len(dc) > 3:
                        n.inputs["Alpha"].default_value = float(dc[3])
        mat_map[m["name"]] = mat

    # 4. Meshes
    mesh_map = {}
    for md in data.get("meshes", []):
        mesh = bpy.data.meshes.new(md["name"])
        verts = [tuple(v) for v in md.get("vertices", [])]
        faces = [tuple(p) for p in md.get("polygons", [])]
        if verts:
            mesh.from_pydata(verts, [], faces)
            mesh.update()
        for mname in md.get("materials", []):
            if mname in mat_map:
                mesh.materials.append(mat_map[mname])
        smooth_flags = md.get("polygon_smooth", [])
        mat_indices = md.get("polygon_material_index", [])
        for idx, poly in enumerate(mesh.polygons):
            if idx < len(smooth_flags):
                poly.use_smooth = bool(smooth_flags[idx])
            if idx < len(mat_indices):
                poly.material_index = int(mat_indices[idx])
        mesh_map[md["name"]] = mesh

    # 5. Armatures (complete EditBone properties)
    arm_data_map = {}
    for ad in data.get("armatures", []):
        arm_d = bpy.data.armatures.new(ad["name"])
        tmp_obj = bpy.data.objects.new("__tmp_arm__", arm_d)
        scene.collection.objects.link(tmp_obj)
        bpy.context.view_layer.objects.active = tmp_obj
        bpy.ops.object.mode_set(mode="EDIT")
        ebones = {}
        for b in ad.get("bones", []):
            eb = arm_d.edit_bones.new(b["name"])
            eb.head = Vector(b["head_local"])
            eb.tail = Vector(b["tail_local"])
            eb.roll = float(b.get("roll", 0.0))
            eb.use_connect = bool(b.get("use_connect", False))
            if "use_deform" in b:
                eb.use_deform = bool(b["use_deform"])
            if "use_inherit_rotation" in b:
                eb.use_inherit_rotation = bool(b["use_inherit_rotation"])
            if "inherit_scale" in b and hasattr(eb, "inherit_scale"):
                eb.inherit_scale = str(b["inherit_scale"])
            ebones[b["name"]] = eb
        for b in ad.get("bones", []):
            if b.get("parent") and b["parent"] in ebones:
                ebones[b["name"]].parent = ebones[b["parent"]]
        bpy.ops.object.mode_set(mode="OBJECT")
        scene.collection.objects.unlink(tmp_obj)
        bpy.data.objects.remove(tmp_obj)
        arm_data_map[ad["name"]] = arm_d

    # 6. Cameras datablocks
    cam_data_map = {}
    for cd in cam_render.get("cameras", []):
        c = bpy.data.cameras.new(cd["data_name"])
        c.lens = float(cd.get("lens", 35.0))
        c.sensor_width = float(cd.get("sensor_width", 36.0))
        c.clip_start = float(cd.get("clip_start", 0.05))
        c.clip_end = float(cd.get("clip_end", 5000.0))
        cam_data_map[cd["object_name"]] = c

    # 7. Instantiate Objects
    obj_map = {}
    for od in data.get("objects", []):
        oname = od["name"]
        otype = od["type"]
        odata = None
        if otype == "MESH":
            odata = mesh_map.get(od.get("data_name", oname))
        elif otype == "ARMATURE":
            odata = arm_data_map.get(od.get("data_name", oname))
        elif otype == "CAMERA":
            odata = cam_data_map.get(oname) or bpy.data.cameras.new(oname)
        elif otype == "LIGHT":
            ldata = bpy.data.lights.new(oname, type=od.get("light_type", "SUN"))
            ldata.energy = float(od.get("light_energy", 1.0))
            if "light_color" in od:
                ldata.color = tuple(od["light_color"][:3])
            if "light_use_shadow" in od and hasattr(ldata, "use_shadow"):
                ldata.use_shadow = bool(od["light_use_shadow"])
            if "light_angle" in od and hasattr(ldata, "angle"):
                ldata.angle = float(od["light_angle"])
            if "light_size" in od and hasattr(ldata, "size"):
                ldata.size = float(od["light_size"])
            odata = ldata

        obj = bpy.data.objects.new(oname, odata)
        cols = od.get("collections", [])
        linked = False
        for cname in cols:
            if cname in col_map:
                col_map[cname].objects.link(obj)
                linked = True
        if not linked:
            scene.collection.objects.link(obj)

        obj.rotation_mode = od.get("rotation_mode", "XYZ")
        obj.location = Vector(od.get("location", [0.0, 0.0, 0.0]))
        if obj.rotation_mode == "QUATERNION":
            obj.rotation_quaternion = Quaternion(od.get("rotation_quaternion", [1.0, 0.0, 0.0, 0.0]))
        else:
            obj.rotation_euler = Euler(od.get("rotation_euler", [0.0, 0.0, 0.0]), obj.rotation_mode if len(obj.rotation_mode) == 3 else "XYZ")
        obj.scale = Vector(od.get("scale", [1.0, 1.0, 1.0]))
        # Keep hide_viewport=False until after PoseBones, constraints, and animations are restored
        # (Blender skips initializing obj.pose on armatures hidden prior to first view_layer.update()!)
        obj.hide_render = False
        obj.hide_viewport = False
        obj_map[oname] = obj

    # 8. Parenting, Vertex Groups, Modifiers & Object Constraints
    for od in data.get("objects", []):
        obj = obj_map[od["name"]]
        pname = od.get("parent")
        if pname and pname in obj_map:
            parent = obj_map[pname]
            obj.parent = parent
            ptype = od.get("parent_type", "OBJECT")
            obj.parent_type = ptype
            if ptype == "BONE" and od.get("parent_bone"):
                obj.parent_bone = od["parent_bone"]
            if "matrix_parent_inverse" in od:
                obj.matrix_parent_inverse = Matrix(od["matrix_parent_inverse"])
        if obj.type == "MESH":
            for vgd in od.get("vertex_groups", []):
                vg = obj.vertex_groups.new(name=vgd["name"])
                for vidx, wt in vgd.get("weights", []):
                    vg.add([int(vidx)], float(wt), "REPLACE")
            for md in od.get("modifiers", []):
                if md.get("type") == "ARMATURE" and md.get("object") in obj_map:
                    mod = obj.modifiers.new(name=md.get("name", "Armature"), type="ARMATURE")
                    mod.object = obj_map[md["object"]]
        if od.get("constraints"):
            _apply_constraints(obj.constraints, od["constraints"], obj_map)

    bpy.context.view_layer.update()

    # 8b. Restore PoseBone base transforms, IK limits, and PoseBone constraints (incl. live IK!)
    for od in data.get("objects", []):
        obj = obj_map[od["name"]]
        if obj.type != "ARMATURE" or not obj.pose:
            continue
        for pbd in od.get("pose_bones", []):
            pb = obj.pose.bones.get(pbd["name"])
            if pb is None:
                raise KeyError(f"Missing pose bone '{pbd['name']}' on armature '{obj.name}'")
            pb.rotation_mode = pbd.get("rotation_mode", "XYZ")
            pb.location = Vector(pbd.get("location", [0.0, 0.0, 0.0]))
            if pb.rotation_mode == "QUATERNION":
                pb.rotation_quaternion = Quaternion(pbd.get("rotation_quaternion", [1.0, 0.0, 0.0, 0.0]))
            else:
                pb.rotation_euler = Euler(pbd.get("rotation_euler", [0.0, 0.0, 0.0]), pb.rotation_mode if len(pb.rotation_mode) == 3 else "XYZ")
            pb.scale = Vector(pbd.get("scale", [1.0, 1.0, 1.0]))
            for attr in ("lock_ik_x", "lock_ik_y", "lock_ik_z", "use_ik_limit_x", "use_ik_limit_y", "use_ik_limit_z"):
                if attr in pbd:
                    setattr(pb, attr, bool(pbd[attr]))
            for attr in ("ik_min_x", "ik_max_x", "ik_min_y", "ik_max_y", "ik_min_z", "ik_max_z"):
                if attr in pbd:
                    setattr(pb, attr, float(pbd[attr]))
            if pbd.get("constraints"):
                _apply_constraints(pb.constraints, pbd["constraints"], obj_map)

    bpy.context.view_layer.update()

    # 9. Exact Keyframe F-Curves + Interpolation + Bezier Handles (ZERO silent `except: pass`!)
    curves_restored = 0
    keys_restored = 0
    for anim in data.get("animations", []):
        target_obj = obj_map.get(anim["object"])
        if target_obj is None:
            raise KeyError(f"Animation target object '{anim['object']}' missing from reconstructed scene")
        is_cam_data = (anim.get("target_datablock") == "CAMERA" and target_obj.type == "CAMERA" and target_obj.data)
        anim_owner = target_obj.data if is_cam_data else target_obj
        if (not is_cam_data) and target_obj.type == "ARMATURE" and target_obj.pose and "pose_rotation_modes" in anim:
            for bname, rmode in anim["pose_rotation_modes"].items():
                if bname in target_obj.pose.bones:
                    target_obj.pose.bones[bname].rotation_mode = rmode

        for curve in anim.get("fcurves", []):
            dpath = curve["data_path"]
            arr_idx = int(curve["array_index"])
            kpts = curve.get("keyframes", [])
            if not kpts:
                continue

            # Insert first keyframe via Blender API so Slotted Action / Channelbag is created natively in 4.x & 5.x
            prop_owner = anim_owner
            attr_name = dpath
            if "." in dpath:
                prefix_path, attr_name = dpath.rsplit(".", 1)
                prop_owner = anim_owner.path_resolve(prefix_path)
            cur_val = getattr(prop_owner, attr_name)
            first_f, first_v = float(kpts[0][0]), float(kpts[0][1])
            is_arr = hasattr(cur_val, "__len__")
            if is_arr:
                cur_val[arr_idx] = first_v
            elif isinstance(cur_val, bool):
                setattr(prop_owner, attr_name, bool(round(first_v)))
            elif isinstance(cur_val, int):
                setattr(prop_owner, attr_name, int(round(first_v)))
            else:
                setattr(prop_owner, attr_name, first_v)
            ok_ins = anim_owner.keyframe_insert(data_path=dpath, index=(arr_idx if is_arr else -1), frame=first_f)
            if not ok_ins:
                raise RuntimeError(f"Failed to insert keyframe on {anim['object']} -> {dpath}[{arr_idx}]")

            fc = _find_fcurve(anim_owner.animation_data, dpath, arr_idx)
            if fc is None:
                raise RuntimeError(f"Could not locate FCurve after keyframe_insert: {anim['object']} -> {dpath}[{arr_idx}]")

            # Bulk-populate all keyframes cleanly & restore exact interpolation + Bezier handles
            if len(kpts) > 1:
                fc.keyframe_points.add(len(kpts) - 1)
            for idx, kpt in enumerate(kpts):
                kp = fc.keyframe_points[idx]
                kp.co = (float(kpt[0]), float(kpt[1]))
                interp = str(kpt[2]) if len(kpt) > 2 else "BEZIER"
                kp.interpolation = interp
                if interp == "BEZIER" and len(kpt) >= 9:
                    kp.handle_left_type = str(kpt[3])
                    kp.handle_right_type = str(kpt[4])
                    kp.handle_left = (float(kpt[5]), float(kpt[6]))
                    kp.handle_right = (float(kpt[7]), float(kpt[8]))
                keys_restored += 1
            fc.update()
            curves_restored += 1

    # 9b. Restore base hide_render / hide_viewport flags now that all PoseBones & FCurves are populated
    for od in data.get("objects", []):
        obj = obj_map[od["name"]]
        obj.hide_render = bool(od.get("hide_render", False))
        obj.hide_viewport = bool(od.get("hide_viewport", False))

    # 10. Active camera & timeline camera-switch markers
    active_cam_name = cam_render.get("active_camera")
    if active_cam_name and active_cam_name in obj_map:
        scene.camera = obj_map[active_cam_name]

    for mk in cam_render.get("timeline_markers", []):
        m = scene.timeline_markers.new(mk["name"], frame=int(mk["frame"]))
        if mk.get("camera") and mk["camera"] in obj_map:
            m.camera = obj_map[mk["camera"]]

    scene.frame_set(int(scene.frame_start))
    bpy.context.view_layer.update()
    os.makedirs(os.path.dirname(os.path.abspath(output_blend_path)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(output_blend_path), compress=True)
    print(f"[reconstruct] Rebuilt {curves_restored} FCurves ({keys_restored} keyframes) -> {output_blend_path}")


def _sample_scene_state(blend_path, sample_frames):
    """Open a .blend and capture exact 3D world positions of every bone head/tail, mesh origin, and active camera."""
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend_path))
    scene = bpy.context.scene

    def _active_cam(f):
        best = scene.camera
        best_f = -10**9
        for m in scene.timeline_markers:
            if m.camera is not None and m.frame <= f and m.frame >= best_f:
                best = m.camera
                best_f = m.frame
        return best

    state = {}
    for f in sample_frames:
        scene.frame_set(int(f))
        bpy.context.view_layer.update()
        bones = {}
        meshes = {}
        for o in bpy.data.objects:
            if o.type == "ARMATURE" and o.pose and not o.hide_render and not o.hide_viewport:
                mw = o.matrix_world
                for pb in o.pose.bones:
                    bones[f"{o.name}::{pb.name}"] = (
                        tuple(mw @ pb.head),
                        tuple(mw @ pb.tail),
                    )
            elif o.type == "MESH" and o.data and not o.hide_render:
                mw = o.matrix_world
                # Sample origin + 2 opposite bounding corners so both position & orientation errors show up in mm!
                bb0 = mw @ Vector(o.bound_box[0])
                bb6 = mw @ Vector(o.bound_box[6])
                meshes[o.name] = (tuple(mw.translation), tuple(bb0), tuple(bb6))
        ac = _active_cam(f)
        cam_info = None
        if ac is not None:
            cam_info = (
                ac.name,
                tuple(ac.matrix_world.translation),
                tuple(ac.matrix_world.to_quaternion()),
                float(ac.data.lens),
            )
        state[int(f)] = {"bones": bones, "meshes": meshes, "camera": cam_info}
    return state, scene.frame_start, scene.frame_end, sorted({int(m.frame) for m in scene.timeline_markers if m.camera})


def verify_reconstruction(orig_blend, rebuilt_blend, scene_json_path, report_out_path, max_err_mm=2.0):
    """Compare original .blend vs rebuilt .blend across cut frames + uniform frames and write reconstruction_report.json."""
    # First inspect frame range & markers from orig_blend
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(orig_blend))
    s = bpy.context.scene
    f0, f1 = int(s.frame_start), int(s.frame_end)
    cuts = sorted({int(m.frame) for m in s.timeline_markers if m.camera})
    sample_set = {f0, f1} | set(cuts)
    for c in cuts:
        if f0 <= c - 1 <= f1:
            sample_set.add(c - 1)
        if f0 <= c + 2 <= f1:
            sample_set.add(c + 2)
    step = max(1, (f1 - f0) // 24)
    for f in range(f0, f1 + 1, step):
        sample_set.add(f)
    sample_frames = sorted(sample_set)

    orig_state, _, _, _ = _sample_scene_state(orig_blend, sample_frames)
    reb_state, _, _, _ = _sample_scene_state(rebuilt_blend, sample_frames)

    max_bone_mm = 0.0
    max_mesh_mm = 0.0
    max_cam_mm = 0.0
    max_cam_deg = 0.0
    max_lens_diff = 0.0
    worst_bones = {}
    worst_meshes = {}
    missing_bones = []
    missing_meshes = []

    for f in sample_frames:
        ob, rb = orig_state[f]["bones"], reb_state[f]["bones"]
        for bk, (oh, ot) in ob.items():
            if bk not in rb:
                if bk not in missing_bones:
                    missing_bones.append(bk)
                continue
            rh, rt = rb[bk]
            err = max((Vector(rh) - Vector(oh)).length, (Vector(rt) - Vector(ot)).length) * 1000.0
            if err > max_bone_mm:
                max_bone_mm = err
            if err > worst_bones.get(bk, 0.0):
                worst_bones[bk] = err

        om, rm = orig_state[f]["meshes"], reb_state[f]["meshes"]
        for mk, (ot0, ob0, ob6) in om.items():
            if mk not in rm:
                if mk not in missing_meshes:
                    missing_meshes.append(mk)
                continue
            rt0, rb0, rb6 = rm[mk]
            err = max(
                (Vector(rt0) - Vector(ot0)).length,
                (Vector(rb0) - Vector(ob0)).length,
                (Vector(rb6) - Vector(ob6)).length,
            ) * 1000.0
            if err > max_mesh_mm:
                max_mesh_mm = err
            if err > worst_meshes.get(mk, 0.0):
                worst_meshes[mk] = err

        oc, rc = orig_state[f]["camera"], reb_state[f]["camera"]
        if oc and rc:
            c_mm = (Vector(rc[1]) - Vector(oc[1])).length * 1000.0
            q_dot = min(1.0, abs(Quaternion(oc[2]).dot(Quaternion(rc[2]))))
            c_deg = math.degrees(2.0 * math.acos(q_dot))
            l_diff = abs(rc[3] - oc[3])
            max_cam_mm = max(max_cam_mm, c_mm)
            max_cam_deg = max(max_cam_deg, c_deg)
            max_lens_diff = max(max_lens_diff, l_diff)

    top_bones = sorted(worst_bones.items(), key=lambda kv: -kv[1])[:8]
    top_meshes = sorted(worst_meshes.items(), key=lambda kv: -kv[1])[:8]
    passed = (
        not missing_bones
        and not missing_meshes
        and max_bone_mm <= float(max_err_mm)
        and max_mesh_mm <= float(max_err_mm)
        and max_cam_mm <= 1.0
        and max_cam_deg <= 0.15
        and max_lens_diff <= 0.05
    )
    report = {
        "result": "PASS" if passed else "FAIL",
        "blender_version": bpy.app.version_string,
        "input_scene_json_sha256": _sha256(scene_json_path),
        "orig_blend_sha256": _sha256(orig_blend),
        "rebuilt_blend_sha256": _sha256(rebuilt_blend),
        "frames_tested_count": len(sample_frames),
        "frames_tested": sample_frames,
        "bones_checked": len(worst_bones),
        "meshes_checked": len(worst_meshes),
        "missing_bones": missing_bones,
        "missing_meshes": missing_meshes,
        "max_bone_pos_err_mm": round(max_bone_mm, 3),
        "max_mesh_pos_err_mm": round(max_mesh_mm, 3),
        "max_cam_pos_err_mm": round(max_cam_mm, 3),
        "max_cam_rot_err_deg": round(max_cam_deg, 4),
        "max_cam_lens_err_mm": round(max_lens_diff, 4),
        "tolerance_mm": float(max_err_mm),
        "top_bone_errors_mm": [{"bone": k, "max_err_mm": round(v, 3)} for k, v in top_bones],
        "top_mesh_errors_mm": [{"mesh": k, "max_err_mm": round(v, 3)} for k, v in top_meshes],
        "uncovered_items": [
            "Compositor post-processing nodes (unused in Workbench previs)",
            "Blender viewport UI layout & non-render editor preferences",
        ],
    }
    if report_out_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_out_path)), exist_ok=True)
        with open(report_out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("RECONSTRUCT_VERIFY_PASS" if passed else "RECONSTRUCT_VERIFY_FAIL")
    if not passed:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    args = parse_cli()
    rebuild_scene(args.input, args.output)
    if args.verify_against:
        verify_reconstruction(args.verify_against, args.output, args.input, args.report_out, max_err_mm=args.max_err_mm)
