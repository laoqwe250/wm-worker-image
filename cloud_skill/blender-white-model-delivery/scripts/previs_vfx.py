"""
previs_vfx.py
True Deformable Curved & Tapered VFX Ribbon / Energy Beam / Silk Trail Engine
for Cinema-Grade Blender Workbench White-Model Previs.

Replaces stiff straight purple boxes with smooth N-bone spline-skinned 3D tapered ribbons & cones
that bend dynamically along arbitrary Catmull-Rom 3D curves every frame and round-trip 100% cleanly
through scene.json + reconstruct.py (using pure MESH + ARMATURE vertex-group deformation).
"""

import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

import blender_kit as bk


# =============================================================================
# Width Profile Presets (t in [0..1] from tip -> tail)
# =============================================================================

def width_beam_cone(t):
    """Razor-pointed spear/beam tip flaring wide toward tail (like White Snake F026..F040)."""
    return 0.015 + 0.85 * (t ** 1.35)


def width_beam_wide(t):
    """Massive cinema energy blast cone: sharp tip flaring dramatically wide toward foreground edge."""
    return 0.025 + 1.45 * (t ** 1.15)


def width_silk_ribbon(t):
    """Graceful sweeping silk ribbon: pointed tip, broad sinuous body, gentle tail taper."""
    return 0.030 + 0.42 * math.sin(math.pi * (t ** 0.72)) + 0.22 * t


def width_wisp_tail(t):
    """Ultra-fine delicate trailing silk attached to sword/scroll tip (like Shot 3 F150..F185)."""
    return 0.010 + 0.16 * math.sin(math.pi * (t ** 0.78))


def width_pillar_wipe(t):
    """Broad dynamic silk column / foreground wipe."""
    return 0.42 + 0.45 * (t ** 0.75)


WIDTH_PRESETS = {
    "beam_cone": width_beam_cone,
    "beam_wide": width_beam_wide,
    "silk_ribbon": width_silk_ribbon,
    "wisp_tail": width_wisp_tail,
    "pillar_wipe": width_pillar_wipe,
}


# =============================================================================
# Catmull-Rom 3D Spline Evaluator
# =============================================================================

def eval_catmull_rom(ctrl_pts, n_samples):
    """Sample `n_samples` evenly spaced points along a smooth centripetal Catmull-Rom 3D curve."""
    pts = [Vector(p) for p in ctrl_pts]
    if len(pts) < 2:
        return [pts[0].copy() for _ in range(n_samples)]
    if len(pts) == 2:
        return [pts[0].lerp(pts[1], i / float(max(1, n_samples - 1))) for i in range(n_samples)]

    # Pad phantom endpoints linearly so curve interpolates first & last control points cleanly
    ext = [pts[0] * 2.0 - pts[1]] + pts + [pts[-1] * 2.0 - pts[-2]]
    dense = []
    segs = len(pts) - 1
    sub = 12
    for s in range(segs):
        p0, p1, p2, p3 = ext[s], ext[s + 1], ext[s + 2], ext[s + 3]
        for k in range(sub if s < segs - 1 else sub + 1):
            t = k / float(sub)
            t2, t3 = t * t, t * t * t
            q = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            dense.append(q)

    # Arc-length reparameterize so bone segments distribute evenly along the curve
    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + (dense[i] - dense[i - 1]).length)
    total = cum[-1]
    if total < 1e-6:
        return [pts[0].copy() for _ in range(n_samples)]

    out = []
    j = 0
    for i in range(n_samples):
        target = total * (i / float(max(1, n_samples - 1)))
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        span = max(1e-6, cum[j + 1] - cum[j])
        u = (target - cum[j]) / span
        out.append(dense[j].lerp(dense[j + 1], u))
    return out


# =============================================================================
# Deformable N-Bone Curved Tapered VFX Ribbon Rig
# =============================================================================

class VFXRibbonRig:
    """
    Smooth-skinned N-bone curved tapered ribbon/beam armature.
    Animates smoothly along any 3D control-point curve via `key_curve(ctrl_pts, frame)`.
    """

    def __init__(self, arm_obj, mesh_obj, num_bones):
        self.arm_obj = arm_obj
        self.mesh_obj = mesh_obj
        self.num_bones = int(num_bones)
        self._prev_eulers = [None] * self.num_bones
        self._prev_up = None

    def park(self, frame, slot=0):
        """Hide ribbon cleanly far behind scene with constant-safe collapse."""
        arm = self.arm_obj
        arm.location = Vector((-160.0 + slot * 4.0, 120.0, -40.0))
        arm.scale = Vector((0.001, 0.001, 0.001))
        arm.keyframe_insert("location", frame=int(frame))
        arm.keyframe_insert("scale", frame=int(frame))
        for i in range(self.num_bones):
            pb = arm.pose.bones[f"带节_{i:02d}"]
            pb.location = Vector((0.0, 0.0, 0.0))
            pb.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            pb.scale = Vector((1.0, 1.0, 1.0))
            pb.keyframe_insert("location", frame=int(frame))
            pb.keyframe_insert("rotation_euler", frame=int(frame))
            pb.keyframe_insert("scale", frame=int(frame))
        self._prev_eulers = [None] * self.num_bones
        self._prev_up = None

    def key_curve(self, ctrl_pts, frame, width_scale=1.0, bank_deg=0.0, view_hint=(0.0, -1.0, 0.0)):
        """
        Bend & stretch the ribbon smoothly along the 3D Catmull-Rom spline through `ctrl_pts`.
        `view_hint`: approximate direction toward camera so the flat ribbon face stays visually broad!
        """
        f = int(frame)
        pts = eval_catmull_rom(ctrl_pts, self.num_bones + 1)
        arm = self.arm_obj
        arm.location = Vector((0.0, 0.0, 0.0))
        arm.scale = Vector((1.0, 1.0, 1.0))
        arm.keyframe_insert("location", frame=f)
        arm.keyframe_insert("scale", frame=f)

        vh = Vector(view_hint).normalized()
        bank_rad = math.radians(float(bank_deg))
        prev_z = self._prev_up

        for i in range(self.num_bones):
            p0, p1 = pts[i], pts[i + 1]
            seg = p1 - p0
            seg_len = max(0.002, seg.length)
            y_ax = seg / seg_len  # Rest bone points along +Y with rest length = 1.0

            # Keep ribbon normal (+Z) roughly facing camera (view_hint) with parallel-transport continuity
            ref = prev_z if (prev_z is not None and abs(prev_z.dot(y_ax)) < 0.94) else vh
            z_ax = ref - ref.dot(y_ax) * y_ax
            if z_ax.length < 1e-4:
                alt = Vector((0.0, 0.0, 1.0)) if abs(y_ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
                z_ax = alt - alt.dot(y_ax) * y_ax
            z_ax.normalize()
            if bank_rad != 0.0:
                z_ax = (Matrix.Rotation(bank_rad, 3, y_ax) @ z_ax).normalized()
            x_ax = y_ax.cross(z_ax).normalized()
            z_ax = x_ax.cross(y_ax).normalized()
            prev_z = z_ax

            pb = arm.pose.bones[f"带节_{i:02d}"]
            # Rest bone head is (0, i, 0) pointing +Y; world basis is Matrix((x_ax, y_ax, z_ax)).transposed()
            rot_m = Matrix((x_ax, y_ax, z_ax)).transposed()
            eul = rot_m.to_euler("XYZ")
            if self._prev_eulers[i] is not None:
                eul.make_compatible(self._prev_eulers[i])
            self._prev_eulers[i] = eul.copy()

            # Since each bone is an independent root bone (parent=None) at rest head (0, i, 0),
            # bone-local location offset from rest head (0, i, 0) is simply p0 - Vector((0, i, 0))!
            pb.location = p0 - Vector((0.0, float(i), 0.0))
            pb.rotation_euler = eul
            pb.scale = Vector((float(width_scale), seg_len, float(width_scale)))
            pb.keyframe_insert("location", frame=f)
            pb.keyframe_insert("rotation_euler", frame=f)
            pb.keyframe_insert("scale", frame=f)

        self._prev_up = prev_z

    def key_screen_curve(
        self,
        cam_loc,
        cam_tgt,
        lens,
        uvd_pts,
        frame,
        width_scale=1.0,
        bank_deg=0.0,
        aspect=408.0 / 960.0,
    ):
        """
        Key ribbon directly from screen-space `(u, v, depth)` control points so every VFX beam,
        energy cone, and sweeping silk arc aligns 1:1 with the reference video's pixel path!
        Automatically aims the broad ribbon face directly toward the camera.
        """
        loc = Vector(cam_loc)
        fwd = (Vector(cam_tgt) - loc).normalized()
        right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
        up = right.cross(fwd).normalized()
        th = 18.0 / float(lens)
        tv = th * float(aspect)
        world_pts = [
            loc + float(d) * (fwd + (2.0 * float(u) - 1.0) * th * right + (1.0 - 2.0 * float(v)) * tv * up)
            for (u, v, d) in uvd_pts
        ]
        mid = world_pts[len(world_pts) // 2]
        view_hint = (loc - mid).normalized()
        self.key_curve(world_pts, frame=frame, width_scale=width_scale, bank_deg=bank_deg, view_hint=view_hint)

    def finalize_visibility(self, active_frames):
        """
        Set LINEAR interpolation inside active windows and CONSTANT on every parked->active
        or active->parked jump so ribbons NEVER streak across frame from the park yard!
        """
        act_set = set(int(f) for f in active_frames)
        for fc in bk.iter_fcurves(self.arm_obj.animation_data):
            kps = fc.keyframe_points
            for i, kp in enumerate(kps):
                f = int(round(kp.co.x))
                f_next = int(round(kps[i + 1].co.x)) if i + 1 < len(kps) else f
                in_cur = f in act_set
                in_nxt = f_next in act_set
                kp.interpolation = "LINEAR" if (in_cur and in_nxt and (f_next - f) <= 2) else "CONSTANT"


def create_vfx_ribbon_rig(
    name="青绫飘带_01",
    num_bones=10,
    width_profile="silk_ribbon",
    thickness=0.022,
    rgba=None,
    edge_rgba=None,
    collection_name="特效占位",
):
    """
    Create a true deformable, tapered, curved 3D VFX ribbon/beam rig in `特效占位`.
    Each of the `num_bones` segments is independently positioned & scaled along any 3D Catmull-Rom
    curve with smooth linear vertex-group skinning across rings -> silky bending, zero hard kinks!
    """
    col = bk.ensure_collection(collection_name)
    w_fn = WIDTH_PRESETS.get(width_profile, width_silk_ribbon) if isinstance(width_profile, str) else width_profile
    mat_core = bk.make_material(f"{name}_主材", rgba or bk.PALETTE["VFX_LAVENDER"], roughness=0.65)
    mat_edge = bk.make_material(f"{name}_边材", edge_rgba or bk.PALETTE["VFX_LAVENDER_EDGE"], roughness=0.65)

    # 1. Build Armature: N independent unit-length bones along +Y at y = 0, 1, ..., N-1
    arm_data = bpy.data.armatures.new(f"{name}_骨架")
    arm_obj = bpy.data.objects.new(f"{name}_骨架", arm_data)
    bk.link_exclusively(arm_obj, col)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for i in range(num_bones):
        eb = arm_data.edit_bones.new(f"带节_{i:02d}")
        eb.head = Vector((0.0, float(i), 0.0))
        eb.tail = Vector((0.0, float(i + 1), 0.0))
        eb.roll = 0.0
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"

    # 2. Build tapered 6-point two-tone silk ribbon cross-section along y = 0..num_bones (2 rings per bone)
    # Outer wings use mat_core (VFX_LAVENDER); raised center stripe uses mat_edge (VFX_LAVENDER_EDGE)
    # -> matches official studio benchmark's layered pastel-lavender highlight look!
    rings_per_seg = 2
    total_rings = num_bones * rings_per_seg + 1
    bm = bmesh.new()
    rings = []
    ring_y = []
    for r in range(total_rings):
        y = r / float(rings_per_seg)
        t = y / float(num_bones)
        hw = max(0.004, float(w_fn(t)) * 0.5)
        ht = max(0.003, float(thickness) * (0.45 + 0.55 * min(1.0, hw * 2.5)))
        v_lo = bm.verts.new((-hw, y, 0.0))
        v_li = bm.verts.new((-hw * 0.42, y, ht * 0.72))
        v_fc = bm.verts.new((0.0, y, ht))
        v_ri = bm.verts.new((hw * 0.42, y, ht * 0.72))
        v_ro = bm.verts.new((hw, y, 0.0))
        v_bc = bm.verts.new((0.0, y, -ht))
        rings.append((v_lo, v_li, v_fc, v_ri, v_ro, v_bc))
        ring_y.append(y)

    for r in range(total_rings - 1):
        a = rings[r]
        b = rings[r + 1]
        for k in range(6):
            k2 = (k + 1) % 6
            f = bm.faces.new((a[k], a[k2], b[k2], b[k]))
            # Center highlight stripe on front inner facets (k=1, 2); rich lavender on outer wings & back
            f.material_index = 1 if (k in (1, 2)) else 0
            f.smooth = False

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat_core)
    mesh.materials.append(mat_edge)

    mesh_obj = bpy.data.objects.new(name, mesh)
    bk.link_exclusively(mesh_obj, col)
    mesh_obj.parent = arm_obj

    # 3. Assign smooth overlapping vertex groups across adjacent bones
    vgs = [mesh_obj.vertex_groups.new(name=f"带节_{i:02d}") for i in range(num_bones)]
    for r, y in enumerate(ring_y):
        v_base = r * 6
        v_ids = [v_base + k for k in range(6)]
        seg_f = min(float(num_bones) - 1e-4, max(0.0, y))
        idx = int(math.floor(seg_f))
        frac = seg_f - idx
        if idx == 0 and frac < 0.5:
            vgs[0].add(v_ids, 1.0, "REPLACE")
        elif idx >= num_bones - 1 and frac >= 0.5:
            vgs[num_bones - 1].add(v_ids, 1.0, "REPLACE")
        elif frac < 0.5:
            # Blend with previous bone across ring joint for silky curvature
            w_prev = 0.5 - frac
            w_cur = 1.0 - w_prev
            vgs[idx - 1].add(v_ids, w_prev, "REPLACE")
            vgs[idx].add(v_ids, w_cur, "REPLACE")
        else:
            w_next = frac - 0.5
            w_cur = 1.0 - w_next
            vgs[idx].add(v_ids, w_cur, "REPLACE")
            vgs[idx + 1].add(v_ids, w_next, "REPLACE")

    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    return VFXRibbonRig(arm_obj, mesh_obj, num_bones)
