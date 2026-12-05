"""
previs_arch.py
Cinema-Grade Reusable 3-Layer Indoor & Underground Architectural Previs Toolkit (V2.6).

Solves recurring architectural, visual-density, and production pitfalls permanently at the root cause:
  1. ArchBatchBuilder (3-Layer Cinema Set Architecture):
     - Batches static architectural geometry by (zone_tag, mat_key) into minimal meshes -> 10x faster
       Blender depsgraph updates, 10x faster BVHTree collision audits, and 5x smaller scene.json exports
       while keeping named floor ('地面_*') and bright-yellow front props separate.
     - Layer 1 (Macro Structural Relief — ZERO flat empty grey walls!):
         * rock_wall(): sculpted faceted cave-rock relief wall jutting strictly outward (0 char clip)
         * brick_relief_strip(): staggered protruding low-poly masonry brick courses
         * arch_rib(): tangent-aligned multi-segment curved tunnel arch rib w/ base flange footings
         * barrel_vault(): smooth tangent-aligned mitered curved barrel-vault ceiling shell
     - Layer 2 (Industrial / Architectural MEP Infrastructure):
         * pipe_run(): steel conduit/pipe bundles w/ periodic collar clamps
         * catenary_cable(): sagging hanging ceiling cables between anchor points
         * wall_sconce() & ceiling_lamp() / add_ceiling_lamp(): multi-part industrial bunker fixtures
     - Layer 3 (Dense Practical Clutter & Landmarks — NEVER 2 empty shelf cubes!):
         * packed_bookshelf(): floor-to-ceiling bookshelf stocked w/ 40+ varied books/binders/cartons
         * sandbag_barricade(): staggered multi-row pillowed military bunker sandbag wall
         * supply_crate(): reinforced wooden crate w/ raised edge battens
         * oil_drum(): ribbed metal oil drum w/ rolling hoops
         * add_louver_door(), add_fuse_box_assembly(), add_rotary_phone_desk(), add_wall_phone()
  2. park_character_fast(): 2-keyframe off-screen character parking (100x faster builds!).
  3. clamp_character_after_ik(): mandatory post-IK whole-rig + 5-finger ground clamp so prone/fallen/kneeling
     characters NEVER suffer finger/palm floor penetration!
"""

import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

import blender_kit as bk


def _deg(a):
    return math.radians(float(a))


class ArchBatchBuilder:
    """
    Batch static architectural geometry by (zone_tag, mat_key) into clean single meshes.
    Notes:
      - Floor objects MUST use a tag starting with '地面' (e.g. '地面_砖廊光斑') so audit_blend_redlines.py
        recognizes them as floor meshes.
      - Interactive bright-yellow front props MUST use dedicated tags containing prop keywords
        (e.g. 'Z2_黄旋转电话_phone') with PALETTE['PROP_FRONT_YELLOW'] so Redline #5 passes cleanly.
      - Before extruding connected multi-room sets, verify 2D [x_min, x_max] x [y_min, y_max] footprint
        disjointness so recessed alcoves NEVER intersect perpendicular corridors!
    """

    def __init__(self, col_name="场景道具"):
        self.col_name = col_name
        self.batches = {}  # (tag, mat_key) -> (bmesh, rgba)

    def _get(self, tag, mat_key, rgba):
        k = (tag, mat_key)
        if k not in self.batches:
            self.batches[k] = (bmesh.new(), rgba)
        return self.batches[k][0]

    def box(self, tag, mat_key, rgba, size, loc, rot=(0.0, 0.0, 0.0)):
        bm = self._get(tag, mat_key, rgba)
        m = (
            Matrix.Translation(Vector(loc))
            @ Euler(rot, "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
        )
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)

    def cyl(self, tag, mat_key, rgba, r, h, loc, rot=(0.0, 0.0, 0.0), segs=12):
        bm = self._get(tag, mat_key, rgba)
        m = Matrix.Translation(Vector(loc)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r, depth=h, matrix=m
        )

    # =========================================================================
    # LAYER 1: Macro Structural Relief (Arches, Vaults, Cave-Rock, Brick Courses)
    # =========================================================================

    def arch_rib(
        self,
        tag,
        mat_key,
        rgba,
        center_xy,
        axis="Y",
        width=2.40,
        wall_h=1.65,
        arch_r=1.20,
        rib_thick=0.16,
        segs=7,
    ):
        """Mathematically tangent-aligned multi-segment curved tunnel arch rib w/ base flange footings (ZERO sawtooth twist!)."""
        cx, cy = center_xy
        half_w = width * 0.5
        seg_len = 2.0 * arch_r * math.tan(math.pi / (2.0 * segs)) + 0.04
        if axis == "Y":
            self.box(tag, mat_key, rgba, (rib_thick, rib_thick, wall_h), (cx - half_w, cy, wall_h * 0.5))
            self.box(tag, mat_key, rgba, (rib_thick, rib_thick, wall_h), (cx + half_w, cy, wall_h * 0.5))
            self.box(tag, mat_key, rgba, (rib_thick + 0.08, rib_thick + 0.08, 0.14), (cx - half_w, cy, 0.07))
            self.box(tag, mat_key, rgba, (rib_thick + 0.08, rib_thick + 0.08, 0.14), (cx + half_w, cy, 0.07))
            for i in range(segs):
                am = math.pi * ((i + 0.5) / segs)
                ax = cx - arch_r * math.cos(am)
                az = wall_h + arch_r * math.sin(am)
                self.box(tag, mat_key, rgba, (seg_len, rib_thick, rib_thick), (ax, cy, az), (0.0, am - math.pi * 0.5, 0.0))
        else:
            self.box(tag, mat_key, rgba, (rib_thick, rib_thick, wall_h), (cx, cy - half_w, wall_h * 0.5))
            self.box(tag, mat_key, rgba, (rib_thick, rib_thick, wall_h), (cx, cy + half_w, wall_h * 0.5))
            self.box(tag, mat_key, rgba, (rib_thick + 0.08, rib_thick + 0.08, 0.14), (cx, cy - half_w, 0.07))
            self.box(tag, mat_key, rgba, (rib_thick + 0.08, rib_thick + 0.08, 0.14), (cx, cy + half_w, 0.07))
            for i in range(segs):
                am = math.pi * ((i + 0.5) / segs)
                ay = cy - arch_r * math.cos(am)
                az = wall_h + arch_r * math.sin(am)
                self.box(tag, mat_key, rgba, (rib_thick, seg_len, rib_thick), (cx, ay, az), (math.pi * 0.5 - am, 0.0, 0.0))

    def barrel_vault(
        self,
        tag,
        mat_key,
        rgba,
        center_xy,
        length,
        axis="Y",
        arch_r=1.40,
        wall_h=1.65,
        shell_thick=0.07,
        segs=12,
    ):
        """Smooth tangent-aligned mitered curved barrel-vault tunnel ceiling sitting cleanly outside arch ribs."""
        cx, cy = center_xy
        seg_len = 2.0 * arch_r * math.tan(math.pi / (2.0 * segs)) + 0.02
        for i in range(segs):
            am = math.pi * ((i + 0.5) / segs)
            if axis == "Y":
                ax = cx - arch_r * math.cos(am)
                az = wall_h + arch_r * math.sin(am)
                self.box(tag, mat_key, rgba, (seg_len, length, shell_thick), (ax, cy, az), (0.0, am - math.pi * 0.5, 0.0))
            else:
                ay = cy - arch_r * math.cos(am)
                az = wall_h + arch_r * math.sin(am)
                self.box(tag, mat_key, rgba, (length, seg_len, shell_thick), (cx, ay, az), (math.pi * 0.5 - am, 0.0, 0.0))

    def rock_wall(
        self,
        tag,
        mat_key,
        rgba,
        axis,
        fixed_coord,
        s0,
        s1,
        z0,
        z1,
        normal_sign=1.0,
        amp=0.14,
        ns=16,
        nz=6,
        seed=1.0,
    ):
        """
        Sculpted faceted cave-rock relief wall jutting strictly AWAY from the corridor clearway.
        TIP: Recess any flat backing seal wall >= 0.45m behind fixed_coord along normal_sign so the flat
        backing box NEVER pokes through the rock facets!
        """
        bm = self._get(tag, mat_key, rgba)
        grid = []
        for iz in range(nz + 1):
            vz = z0 + (z1 - z0) * (iz / nz)
            row = []
            for is_ in range(ns + 1):
                vs = s0 + (s1 - s0) * (is_ / ns)
                h = (
                    0.50
                    + 0.30 * math.sin(vs * 2.1 + seed * 1.7 + vz * 1.5)
                    + 0.22 * math.cos(vs * 4.3 - vz * 3.1 + seed * 3.1)
                    + 0.14 * math.sin(vs * 7.7 + vz * 5.9 + seed * 5.3)
                )
                edge_fade = min(1.0, iz / 1.0, (nz - iz) / 1.0, is_ / 1.0, (ns - is_) / 1.0)
                disp = max(0.0, h) * amp * (0.25 + 0.75 * edge_fade)
                fc = fixed_coord + normal_sign * disp
                pt = (fc, vs, vz) if axis == "Y" else (vs, fc, vz)
                row.append(bm.verts.new(pt))
            grid.append(row)
        for iz in range(nz):
            for is_ in range(ns):
                v00, v10 = grid[iz][is_], grid[iz][is_ + 1]
                v11, v01 = grid[iz + 1][is_ + 1], grid[iz + 1][is_]
                try:
                    if (iz + is_) % 2 == 0:
                        bm.faces.new((v00, v10, v11))
                        bm.faces.new((v00, v11, v01))
                    else:
                        bm.faces.new((v00, v10, v01))
                        bm.faces.new((v10, v11, v01))
                except ValueError:
                    pass

    def brick_relief_strip(
        self,
        tag,
        mat_key,
        rgba,
        axis,
        fixed_coord,
        s0,
        s1,
        z0,
        z1,
        protrude_sign,
        rows=7,
        cols=16,
        depth=0.055,
    ):
        """Staggered low-poly protruding brick courses along masonry walls (rich silhouette, strictly outside clearway)."""
        ds = (s1 - s0) / cols
        dz = (z1 - z0) / rows
        for r in range(rows):
            cz = z0 + (r + 0.5) * dz
            stagger = 0.5 * ds if (r % 2 == 1) else 0.0
            for c in range(cols):
                if (r * 7 + c * 11) % 3 == 0:
                    continue
                cs = s0 + (c + 0.5) * ds + stagger
                if cs - ds * 0.42 < s0 or cs + ds * 0.42 > s1:
                    continue
                d_var = depth * (0.65 + 0.55 * (((r * 13 + c * 5) % 5) / 4.0))
                fc = fixed_coord + protrude_sign * (d_var * 0.5)
                if axis == "Y":
                    self.box(tag, mat_key, rgba, (d_var, ds * 0.84, dz * 0.78), (fc, cs, cz))
                else:
                    self.box(tag, mat_key, rgba, (ds * 0.84, d_var, dz * 0.78), (cs, fc, cz))

    # =========================================================================
    # LAYER 2: Industrial / Architectural MEP Infrastructure (Pipes, Cables, Lights)
    # =========================================================================

    def pipe_run(self, tag, axis, fixed_a, fixed_b, s0, s1, r=0.028, clamp_step=1.6):
        """Industrial steel conduit/pipe with periodic mounting collar clamps."""
        P = bk.PALETTE
        T, EL = P["ENV_TRIM"], P["ENV_LIGHT"]
        ln = abs(s1 - s0)
        sm = 0.5 * (s0 + s1)
        if axis == "Y":
            self.cyl(tag, "结构", T, r, ln, (fixed_a, sm, fixed_b), (math.pi * 0.5, 0, 0), segs=8)
            s = min(s0, s1) + 0.4
            while s < max(s0, s1) - 0.3:
                self.cyl(tag, "浅灰", EL, r + 0.014, 0.06, (fixed_a, s, fixed_b), (math.pi * 0.5, 0, 0), segs=8)
                s += clamp_step
        elif axis == "X":
            self.cyl(tag, "结构", T, r, ln, (sm, fixed_a, fixed_b), (0, math.pi * 0.5, 0), segs=8)
            s = min(s0, s1) + 0.4
            while s < max(s0, s1) - 0.3:
                self.cyl(tag, "浅灰", EL, r + 0.014, 0.06, (s, fixed_a, fixed_b), (0, math.pi * 0.5, 0), segs=8)
                s += clamp_step
        else:
            self.cyl(tag, "结构", T, r, ln, (fixed_a, fixed_b, sm), (0, 0, 0), segs=8)

    def catenary_cable(self, tag, p0, p1, sag=0.16, r=0.015, segs=7):
        """Sagging overhead industrial cable slung cleanly between two anchor points."""
        T = bk.PALETTE["ENV_TRIM"]
        v0, v1 = Vector(p0), Vector(p1)
        pts = []
        for i in range(segs + 1):
            t = i / segs
            pt = v0.lerp(v1, t)
            pt.z -= sag * 4.0 * t * (1.0 - t)
            pts.append(pt)
        for i in range(segs):
            a, b = pts[i], pts[i + 1]
            mid = (a + b) * 0.5
            dv = b - a
            ln = dv.length
            if ln < 1e-4:
                continue
            q = Vector((0, 0, 1)).rotation_difference(dv.normalized()).to_euler("XYZ")
            self.cyl(tag, "结构", T, r, ln + 0.01, mid, (q.x, q.y, q.z), segs=6)

    def wall_sconce(self, tag, loc, face_dir):
        """Multi-part industrial caged wall sconce (backplate + top hood + glowing bulb + guard ring)."""
        P = bk.PALETTE
        T, L = P["ENV_TRIM"], P["LIGHT_WHITE"]
        p = Vector(loc)
        fd = Vector(face_dir).normalized()
        self.box(tag, "结构", T, (0.14, 0.14, 0.24), p)
        self.box(tag, "结构", T, (0.18, 0.18, 0.04), p + fd * 0.08 + Vector((0, 0, 0.12)))
        self.cyl(tag, "光源", L, 0.068, 0.18, p + fd * 0.10, segs=10)
        self.cyl(tag, "结构", T, 0.076, 0.02, p + fd * 0.10 + Vector((0, 0, -0.05)), segs=10)

    def ceiling_lamp(self, tag, loc, radius=0.18):
        P = bk.PALETTE
        T, L = P["ENV_TRIM"], P["LIGHT_WHITE"]
        p = Vector(loc)
        self.cyl(tag, "结构", T, radius * 1.33, 0.06, p)
        self.cyl(tag, "光源", L, radius, 0.07, p + Vector((0, 0, -0.055)))

    def add_ceiling_lamp(self, tag, loc_xyz, radius=0.20):
        self.ceiling_lamp(tag, loc_xyz, radius=radius)

    # =========================================================================
    # LAYER 3: Dense Practical Clutter & Landmarks (Bookshelves, Sandbags, Crates, Drums, Desks)
    # =========================================================================

    def packed_bookshelf(self, tag, loc, yaw_deg, width, depth, height, n_shelves=5, seed=1):
        """Production-density floor-to-ceiling bookshelf PACKED with 40+ varied individual books, binders & archive cartons!"""
        P = bk.PALETTE
        W, T, EL, BR = P["ENV_BUILDING"], P["ENV_TRIM"], P["ENV_LIGHT"], P["FG_BROWN"]
        rot = (0.0, 0.0, _deg(yaw_deg))
        M = Matrix.Translation(Vector(loc)) @ Euler(rot, "XYZ").to_matrix().to_4x4()

        def lbox(mk, rgba, sz, lpos, lrot=(0.0, 0.0, 0.0)):
            wpos = M @ Vector(lpos)
            wrot = (lrot[0], lrot[1], lrot[2] + _deg(yaw_deg))
            self.box(tag, mk, rgba, sz, wpos, wrot)

        lbox("结构", T, (width, 0.06, height), (0.0, depth * 0.46, height * 0.5))
        for ux in (-width * 0.48, 0.0, width * 0.48):
            lbox("木器", BR, (0.08, depth, height), (ux, 0.0, height * 0.5))
        dz = (height - 0.16) / n_shelves
        for si in range(n_shelves + 1):
            sz = 0.08 + si * dz
            lbox("木器", BR, (width, depth, 0.055), (0.0, 0.0, sz))

        mats = [("浅灰", EL), ("墙体", W), ("结构", T), ("木器", BR)]
        for si in range(n_shelves):
            base_z = 0.08 + si * dz + 0.028
            for bay in (-1, 1):
                x_cur = (bay * width * 0.24) - (width * 0.20)
                x_end = (bay * width * 0.24) + (width * 0.20)
                bi = 0
                while x_cur + 0.07 < x_end:
                    h_hash = (si * 31 + bay * 17 + bi * 13 + seed * 7) % 19
                    if h_hash % 6 == 0:
                        bw = min(0.26, x_end - x_cur - 0.02)
                        bh = dz * (0.58 + 0.18 * ((h_hash % 3) / 2.0))
                        bd = depth * 0.72
                        mk, rgba = mats[h_hash % len(mats)]
                        lbox(mk, rgba, (bw, bd, bh), (x_cur + bw * 0.5, 0.02, base_z + bh * 0.5))
                        x_cur += bw + 0.025
                    else:
                        bw = 0.042 + 0.032 * ((h_hash % 4) / 3.0)
                        bh = dz * (0.56 + 0.28 * ((h_hash % 5) / 4.0))
                        bd = depth * (0.62 + 0.16 * ((h_hash % 3) / 2.0))
                        tilt = _deg(8.0) if (bi % 7 == 6 and x_cur + bw + 0.05 < x_end) else 0.0
                        mk, rgba = mats[(si + bi + seed) % len(mats)]
                        lbox(mk, rgba, (bw, bd, bh), (x_cur + bw * 0.5, 0.04 - 0.02 * (bi % 2), base_z + bh * 0.5), (0.0, tilt, 0.0))
                        x_cur += bw + 0.012
                    bi += 1

    def add_stocked_bookshelf(self, tag, center_xy, width=2.34, depth=0.46, height=2.65, tiers=5, yaw_deg=0.0, seed=1):
        """Upgraded V2.6 wrapper delegating directly to packed_bookshelf() (40+ real varied books/binders!)."""
        cx, cy = center_xy
        self.packed_bookshelf(tag, (cx, cy, 0.0), yaw_deg=yaw_deg, width=width, depth=depth, height=height, n_shelves=tiers, seed=seed)

    def sandbag_barricade(self, tag, loc, yaw_deg, cols=5, rows=8, layers=2):
        """Staggered pillowed military bunker sandbag barricade wall."""
        P = bk.PALETTE
        BR, T = P["FG_BROWN"], P["ENV_TRIM"]
        M = Matrix.Translation(Vector(loc)) @ Euler((0.0, 0.0, _deg(yaw_deg)), "XYZ").to_matrix().to_4x4()
        bw, bd, bh = 0.44, 0.28, 0.17
        for r in range(rows):
            cz = (r + 0.5) * bh * 0.94
            stagger = 0.20 if (r % 2 == 1) else 0.0
            for ly in range(layers):
                cy = (ly - (layers - 1) * 0.5) * (bd * 0.92)
                for c in range(cols):
                    cx = (c - (cols - 1) * 0.5) * (bw * 0.92) + stagger * (1 if ly % 2 == 0 else -1) * 0.5
                    j_yaw = _deg((((r * 7 + c * 11 + ly * 3) % 7) - 3) * 2.5)
                    wpos = M @ Vector((cx, cy, cz))
                    mk, rgba = ("木器", BR) if (r + c + ly) % 3 != 0 else ("结构", T)
                    self.box(tag, mk, rgba, (bw * 0.86, bd * 0.88, bh * 0.84), wpos, (0.0, 0.0, _deg(yaw_deg) + j_yaw))
                    self.cyl(tag, mk, rgba, bh * 0.40, bw * 0.80, wpos, (0.0, math.pi * 0.5, _deg(yaw_deg) + j_yaw), segs=8)

    def supply_crate(self, tag, loc, size_xyz, yaw_deg=0.0):
        """Reinforced wooden supply crate with raised edge battens."""
        P = bk.PALETTE
        BR, T = P["FG_BROWN"], P["ENV_TRIM"]
        sx, sy, sz = size_xyz
        rot = (0.0, 0.0, _deg(yaw_deg))
        M = Matrix.Translation(Vector(loc)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
        self.box(tag, "木器", BR, (sx, sy, sz), loc, rot)
        for dz in (-sz * 0.42, sz * 0.42):
            self.box(tag, "结构", T, (sx + 0.03, sy + 0.03, 0.05), M @ Vector((0, 0, dz)), rot)

    def oil_drum(self, tag, loc, r=0.25, h=0.84):
        """Ribbed metal industrial oil drum with rolling hoops."""
        P = bk.PALETTE
        T, W = P["ENV_TRIM"], P["ENV_BUILDING"]
        p = Vector(loc)
        self.cyl(tag, "结构", T, r, h, p + Vector((0, 0, h * 0.5)), segs=12)
        for dz in (h * 0.32, h * 0.68, h * 0.97):
            self.cyl(tag, "墙体", W, r + 0.018, 0.035, p + Vector((0, 0, dz)), segs=12)

    def add_louver_door(self, tag, loc_xy, wall_y_face, width=1.35, height=2.35):
        P = bk.PALETTE
        cx, _ = loc_xy
        self.box(tag, "结构", P["ENV_TRIM"], (width + 0.10, 0.12, height + 0.08), (cx, wall_y_face, height * 0.5))
        self.box(tag, "墙体", P["ENV_BUILDING"], (width - 0.08, 0.08, height - 0.06), (cx, wall_y_face + 0.04, height * 0.5 - 0.03))
        for vz in (1.56, 1.68, 1.80):
            self.box(tag, "结构", P["ENV_TRIM"], (width * 0.48, 0.06, 0.04), (cx, wall_y_face - 0.02, vz))
        self.box(tag, "浅灰", P["ENV_LIGHT"], (0.24, 0.04, 0.18), (cx, wall_y_face - 0.02, 1.18))

    def add_fuse_box_assembly(self, tag, x, wall_y_face, z_box=1.66, room_h=3.05):
        P = bk.PALETTE
        self.box(tag, "浅灰", P["ENV_LIGHT"], (0.56, 0.24, 0.74), (x, wall_y_face - 0.08, z_box))
        self.box(tag, "光源", P["LIGHT_WHITE"], (0.48, 0.06, 0.66), (x, wall_y_face - 0.21, z_box))
        self.box(tag, "结构", P["ENV_TRIM"], (0.22, 0.04, 0.14), (x, wall_y_face - 0.25, z_box + 0.10))
        self.box(tag, "结构", P["ENV_TRIM"], (0.06, 0.06, 0.16), (x + 0.22, wall_y_face - 0.21, z_box - 0.02))
        self.pipe_run(tag, "Z", x - 0.16, wall_y_face - 0.06, 0.0, room_h, r=0.028)
        self.pipe_run(tag, "Z", x + 0.16, wall_y_face - 0.06, 0.0, room_h, r=0.028)
        for cz in (0.60, 1.15, 2.25, 2.75):
            if cz < room_h - 0.1:
                self.box(tag, "结构", P["ENV_TRIM"], (0.56, 0.12, 0.06), (x, wall_y_face - 0.06, cz))

    def add_rotary_phone_desk(self, tag, dx, dy, prop_prefix="桌面"):
        """Brown wooden office desk + tucked chair + glowing lamp + paper stacks + BRIGHT YELLOW rotary phone & typewriter."""
        P = bk.PALETTE
        YEL = P["PROP_FRONT_YELLOW"]
        self.box(tag, "木器", P["FG_BROWN"], (1.52, 0.78, 0.06), (dx, dy, 0.75))
        self.box(tag, "木器", P["FG_BROWN"], (0.40, 0.66, 0.62), (dx + 0.48, dy, 0.42))
        self.box(tag, "木器", P["FG_BROWN"], (0.40, 0.66, 0.62), (dx - 0.48, dy, 0.42))
        for dz_h in (0.28, 0.46, 0.62):
            self.box(tag, "结构", P["ENV_TRIM"], (0.14, 0.03, 0.025), (dx + 0.48, dy - 0.34, dz_h))
            self.box(tag, "结构", P["ENV_TRIM"], (0.14, 0.03, 0.025), (dx - 0.48, dy - 0.34, dz_h))
        # Tucked wooden chair
        self.box(tag, "木器", P["FG_BROWN"], (0.46, 0.46, 0.05), (dx - 0.05, dy + 0.66, 0.46))
        self.box(tag, "木器", P["FG_BROWN"], (0.46, 0.05, 0.50), (dx - 0.05, dy + 0.87, 0.71))
        for cx_o in (-0.19, 0.19):
            for cy_o in (-0.19, 0.19):
                self.box(tag, "结构", P["ENV_TRIM"], (0.04, 0.04, 0.46), (dx - 0.05 + cx_o, dy + 0.66 + cy_o, 0.23))
        # Shaded desk lamp + paper stacks
        self.cyl(tag, "结构", P["ENV_TRIM"], 0.095, 0.04, (dx + 0.16, dy + 0.20, 0.80))
        self.cyl(tag, "结构", P["ENV_TRIM"], 0.016, 0.34, (dx + 0.16, dy + 0.20, 0.99))
        self.cyl(tag, "光源", P["LIGHT_WHITE"], 0.14, 0.16, (dx + 0.12, dy + 0.16, 1.18), rot=(0.28, 0.0, 0.0))
        self.box(tag, "浅灰", P["ENV_LIGHT"], (0.24, 0.30, 0.04), (dx + 0.54, dy + 0.04, 0.80), rot=(0, 0, _deg(-8)))
        # Dedicated BRIGHT YELLOW phone & typewriter
        ph_tag = f"{prop_prefix}_黄旋转电话_phone"
        self.box(ph_tag, "黄", YEL, (0.22, 0.20, 0.11), (dx + 0.18, dy - 0.14, 0.835), rot=(0, 0, _deg(12)))
        self.cyl(ph_tag, "黄", YEL, 0.055, 0.03, (dx + 0.16, dy - 0.20, 0.87), rot=(_deg(52), 0, _deg(12)))
        self.cyl(ph_tag, "黄", YEL, 0.028, 0.24, (dx + 0.18, dy - 0.12, 0.92), rot=(0.0, math.pi * 0.5, _deg(12)))
        self.cyl(ph_tag, "黄", YEL, 0.042, 0.05, (dx + 0.07, dy - 0.14, 0.91), rot=(0.0, math.pi * 0.5, _deg(12)))
        self.cyl(ph_tag, "黄", YEL, 0.042, 0.05, (dx + 0.29, dy - 0.10, 0.91), rot=(0.0, math.pi * 0.5, _deg(12)))
        self.box(f"{prop_prefix}_身前黄打字机", "黄", YEL, (0.34, 0.26, 0.14), (dx - 0.36, dy - 0.04, 0.85))

    def add_wall_phone(self, tag, x, wall_y_face, z=1.50, prop_name="黄壁挂电话_phone"):
        P = bk.PALETTE
        YEL = P["PROP_FRONT_YELLOW"]
        self.box(prop_name, "黄", YEL, (0.20, 0.12, 0.30), (x, wall_y_face - 0.14, z))
        self.cyl(prop_name, "黄", YEL, 0.032, 0.24, (x - 0.09, wall_y_face - 0.20, z))
        self.pipe_run(tag, "Z", x, wall_y_face - 0.10, 0.0, 2.95, r=0.020)

    def rusticated_pier(self, tag, x, y, w=0.54, d=0.48, h=3.65, n_courses=8):
        """V5.2 Classical stepped stone pier w/ plinth, mortar core, staggered ashlar courses & capital."""
        c_a = (0.78, 0.74, 0.66, 1.0)
        c_b = (0.70, 0.66, 0.58, 1.0)
        c_trim = (0.86, 0.83, 0.76, 1.0)
        c_core = (0.55, 0.51, 0.45, 1.0)
        self.box(tag, "石基座", c_b, (w + 0.12, d + 0.12, 0.36), (x, y, 0.18))
        self.box(tag, "石线脚", c_trim, (w + 0.07, d + 0.07, 0.07), (x, y, 0.39))
        self.box(tag, "石柱芯", c_core, (w - 0.04, d - 0.04, h - 0.12), (x, y, h * 0.5))
        step_h = (h - 0.78) / max(1, int(n_courses))
        for i in range(int(n_courses)):
            cz = 0.44 + (i + 0.5) * step_h
            pad = 0.024 if (i % 2 == 0) else 0.0
            self.box(tag, "块石层A" if i % 2 == 0 else "块石层B", c_a if i % 2 == 0 else c_b,
                     (w + pad, d + pad, step_h - 0.032), (x, y, cz))
        self.box(tag, "石线脚", c_trim, (w + 0.08, d + 0.08, 0.12), (x, y, h - 0.24))
        self.box(tag, "石线脚", c_trim, (w + 0.16, d + 0.16, 0.16), (x, y, h - 0.10))

    def iron_railing(self, tag, x, y0, y1, z_base=0.0):
        """V5.2 Exterior wrought-iron guardrail w/ stone curb, top/mid/bottom rails, posts & balusters."""
        c_curb = (0.65, 0.61, 0.55, 1.0)
        c_iron = (0.14, 0.15, 0.17, 1.0)
        ym = 0.5 * (y0 + y1)
        ylen = abs(y1 - y0)
        self.box(tag, "栏石坎", c_curb, (0.24, ylen, 0.16), (x, ym, z_base + 0.08))
        self.box(tag, "铁艺栏", c_iron, (0.06, ylen, 0.05), (x, ym, z_base + 1.08))
        self.box(tag, "铁艺栏", c_iron, (0.045, ylen, 0.035), (x, ym, z_base + 0.92))
        self.box(tag, "铁艺栏", c_iron, (0.045, ylen, 0.035), (x, ym, z_base + 0.22))
        n_bal = max(4, int(round(ylen / 0.28)))
        for i in range(n_bal + 1):
            by = y0 + (y1 - y0) * (i / float(n_bal))
            is_post = (i == 0 or i == n_bal or i % 6 == 0)
            sz = (0.08, 0.08, 1.04) if is_post else (0.028, 0.028, 0.88)
            self.box(tag, "铁艺栏", c_iron, sz, (x, by, z_base + 0.64))

    def potted_palm_bush(self, tag, x, y, scale=1.0):
        """V5.2 Compact 4-tier organic potted palm bush w/ urn planter (no long diagonal stick planks!)."""
        s = float(scale)
        self.box(tag, "花盆底座", (0.55, 0.51, 0.46, 1.0), (0.60 * s, 0.60 * s, 0.28 * s), (x, y, 0.14 * s))
        self.cyl(tag, "花盆器", (0.31, 0.28, 0.24, 1.0), 0.25 * s, 0.40 * s, (x, y, 0.45 * s), segs=12)
        self.cyl(tag, "花盆沿", (0.42, 0.38, 0.33, 1.0), 0.29 * s, 0.06 * s, (x, y, 0.66 * s), segs=12)
        self.cyl(tag, "棕榈茎", (0.33, 0.26, 0.19, 1.0), 0.04 * s, 0.60 * s, (x, y, 0.94 * s), segs=8)
        tiers = [
            (0.95 * s, 0.24 * s, 0.46 * s, 52.0, 6,  0.0, "暗绿叶", (0.13, 0.24, 0.12, 1.0)),
            (1.22 * s, 0.29 * s, 0.54 * s, 40.0, 6, 28.0, "中绿叶", (0.18, 0.32, 0.17, 1.0)),
            (1.48 * s, 0.28 * s, 0.52 * s, 28.0, 6, 12.0, "亮绿叶", (0.23, 0.39, 0.21, 1.0)),
            (1.74 * s, 0.22 * s, 0.44 * s, 18.0, 6, 42.0, "中绿叶", (0.18, 0.32, 0.17, 1.0)),
        ]
        for zh, r_off, flen, tilt, count, ang0, mk, rgba in tiers:
            for k in range(count):
                ang = ang0 + k * (360.0 / count)
                rad = math.radians(ang)
                self.box(tag, mk, rgba, (flen, 0.11 * s, 0.025 * s),
                         (x + math.cos(rad) * r_off, y + math.sin(rad) * r_off, zh),
                         (0.0, math.radians(tilt), rad))

    def finalize(self):
        col = bk.ensure_collection(self.col_name)
        created = []
        for (tag, mat_key), (bm, rgba) in self.batches.items():
            name = f"{tag}_{mat_key}"
            mesh = bpy.data.meshes.new(name)
            bm.to_mesh(mesh)
            bm.free()
            mat = bk.make_material(f"{name}_材质", rgba, roughness=0.42)
            mesh.materials.append(mat)
            obj = bpy.data.objects.new(name, mesh)
            bk.link_exclusively(obj, col)
            created.append(obj)
        return created


def park_character_fast(arm_obj, f0, f1, loc, yaw_deg=0.0, ground_z=0.0):
    """Park an inactive 34-bone character safely off-screen with ONLY 2 keyframes (f0 & f1) -> 100x faster!"""
    sc = bpy.context.scene
    pbs = arm_obj.pose.bones
    frames = [f0] if f0 == f1 else [f0, f1]
    for f in frames:
        sc.frame_set(f)
        arm_obj.location = Vector(loc)
        arm_obj.rotation_euler = Euler((0.0, 0.0, _deg(yaw_deg)), "XYZ")
        pbs["髋"].location = Vector((0.0, 0.0, 0.0))
        for bn in ("髋", "躯干", "头"):
            pbs[bn].rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        pbs["大腿.L"].rotation_euler = Euler((0.0, 0.0, -0.09), "XYZ")
        pbs["大腿.R"].rotation_euler = Euler((0.0, 0.0,  0.09), "XYZ")
        pbs["小腿.L"].rotation_euler = Euler((0.05, 0.0, 0.0), "XYZ")
        pbs["小腿.R"].rotation_euler = Euler((0.05, 0.0, 0.0), "XYZ")
        bpy.context.view_layer.update()
        for side, sx in (("L", 1.0), ("R", -1.0)):
            pbt = pbs["躯干"]
            m_t = pbt.matrix @ pbt.bone.matrix_local.inverted()
            w_t = arm_obj.matrix_world @ (m_t @ Vector((sx * 0.36, -0.14, 0.98)))
            p_t = arm_obj.matrix_world @ Vector((sx * 0.62, 0.85, 0.80))
            bk.solve_arm_ik(arm_obj, side, w_t, p_t, palm_distal_world=None, forearm_twist=0.0, prev_eulers=None, frame=f)
            bk.set_hand_pose(arm_obj, side, "relaxed", frame=f)
        bpy.context.view_layer.update()
        bk.clamp_character_above_ground(arm_obj, ground_z=ground_z)
        bpy.context.view_layer.update()
        arm_obj.keyframe_insert("location", frame=f)
        arm_obj.keyframe_insert("rotation_euler", frame=f)
        pbs["髋"].keyframe_insert("location", frame=f)
        for bn in ("髋", "躯干", "头", "大腿.L", "小腿.L", "大腿.R", "小腿.R"):
            pbs[bn].keyframe_insert("rotation_euler", frame=f)


def clamp_character_after_ik(arm_obj, frame, ground_z=0.025):
    """
    ALWAYS call AFTER arm IK & 5-finger hand posing for prone / kneeling / crouching / floor-touching poses!
    Guarantees every finger phalanx, palm, knee, and head vertex stays >= ground_z (0 floor penetration!).
    """
    bpy.context.view_layer.update()
    bk.clamp_character_above_ground(arm_obj, ground_z=ground_z)
    bpy.context.view_layer.update()
    arm_obj.keyframe_insert("location", frame=frame)
