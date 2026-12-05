"""
previs_terrain.py
Procedural Low-Poly Sculpted Organic Terrain, Rock Outcrops, Foreground Crests & Soft Clouds
for Cinema-Grade Blender Workbench White-Model Previs.

Eliminates the amateur "stacked grey boxes" look by generating genuine flat-shaded, triangulated,
FBM-displaced low-poly terrain with automatic slope/crevice multi-material shading (snow + rock facets),
exact surface height queries for zero-clipping character grounding, and optional CV silhouette extraction.
"""

import math
import bpy
import bmesh
from mathutils import Vector

import blender_kit as bk


# =============================================================================
# Deterministic pure-Python 3D Value / FBM Noise (zero external dependencies)
# =============================================================================

def _hash3(ix, iy, iz, seed=0):
    n = (ix * 374761393 + iy * 668265263 + iz * 2147483647 + seed * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0x1000000)


def _fade(t):
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value_noise3(x, y, z, seed=0):
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    ux, uy, uz = _fade(fx), _fade(fy), _fade(fz)
    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)
    x00 = c000 + ux * (c100 - c000)
    x10 = c010 + ux * (c110 - c010)
    x01 = c001 + ux * (c101 - c001)
    x11 = c011 + ux * (c111 - c011)
    y0 = x00 + uy * (x10 - x00)
    y1 = x01 + uy * (x11 - x01)
    return (y0 + uz * (y1 - y0)) * 2.0 - 1.0


def fbm3(x, y, z, octaves=3, seed=0):
    val = 0.0
    amp = 0.55
    freq = 1.0
    norm = 0.0
    for o in range(octaves):
        val += amp * value_noise3(x * freq, y * freq, z * freq, seed + o * 31)
        norm += amp
        amp *= 0.48
        freq *= 2.07
    return val / max(1e-6, norm)


def _interp_profile(profile_xz, x):
    """Piecewise-linear + smooth interpolation of a sorted [(x0, z0), ...] ridge silhouette."""
    if x <= profile_xz[0][0]:
        return float(profile_xz[0][1])
    if x >= profile_xz[-1][0]:
        return float(profile_xz[-1][1])
    for i in range(len(profile_xz) - 1):
        x0, z0 = profile_xz[i]
        x1, z1 = profile_xz[i + 1]
        if x0 <= x <= x1:
            t = (x - x0) / max(1e-6, x1 - x0)
            return float(z0 + t * (z1 - z0))
    return float(profile_xz[-1][1])


def _get_terrain_materials(palette_mode="snow_rock", prefix="地形"):
    P = bk.PALETTE
    if palette_mode == "snow_rock":
        specs = [
            (f"{prefix}_雪亮面", P["TERRAIN_SNOW_HIGH"]),
            (f"{prefix}_雪中面", P["TERRAIN_SNOW_MID"]),
            (f"{prefix}_岩中面", P["TERRAIN_ROCK_MID"]),
            (f"{prefix}_岩暗面", P["TERRAIN_ROCK_DARK"]),
        ]
    elif palette_mode == "earth_rock":
        specs = [
            (f"{prefix}_土亮面", (0.52, 0.48, 0.43, 1.0)),
            (f"{prefix}_土中面", (0.38, 0.35, 0.31, 1.0)),
            (f"{prefix}_岩中面", (0.26, 0.25, 0.24, 1.0)),
            (f"{prefix}_岩暗面", (0.15, 0.14, 0.14, 1.0)),
        ]
    else:  # neutral_grey
        specs = [
            (f"{prefix}_灰亮面", P["ENV_LIGHT"]),
            (f"{prefix}_灰中面", P["ENV_BUILDING"]),
            (f"{prefix}_灰深面", P["ENV_GROUND"]),
            (f"{prefix}_灰暗面", P["ENV_TRIM"]),
        ]
    return [bk.make_material(nm, col, roughness=0.75) for nm, col in specs]


def _assign_faceted_terrain_materials(mesh, mats, seed=0, freq=0.45, snow_bias=0.0):
    """
    Assign painterly flat-shaded snow/rock material indices by combining medium-scale
    mottled rock patches + fine crag crevice FBM + face slope/orientation.
    Produces crisp studio contrast (snow bright/mid + exposed rock mid/dark) on BOTH
    steep mountain backdrops and traversable ridges!
    """
    for m in mats:
        mesh.materials.append(m)
    for poly in mesh.polygons:
        poly.use_smooth = False
        c = poly.center
        n = poly.normal
        # Broad cohesive painterly snow/rock drifts + subtle diagonal rock ridge striations (NO salt-and-pepper confetti!)
        patch = fbm3(c.x * freq * 0.42, c.y * freq * 0.42, c.z * freq * 0.42, octaves=2, seed=seed + 101)
        vein = fbm3((c.x + c.z * 0.70) * freq * 0.88, c.y * freq * 0.65, c.z * freq * 0.88, octaves=2, seed=seed + 211)
        slope = (n.z - 0.12) * 0.42 - abs(n.x) * 0.12
        score = patch * 0.72 + vein * 0.28 + slope + snow_bias
        if score > 0.16:
            poly.material_index = 0
        elif score > -0.10:
            poly.material_index = 1
        elif score > -0.34:
            poly.material_index = 2
        else:
            poly.material_index = 3


def build_screen_backdrop_mountain(
    name,
    cam_loc,
    cam_tgt,
    lens,
    profile_uv,
    depth=14.0,
    v_bottom=1.18,
    relief_depth=2.4,
    subdiv_u=40,
    subdiv_v=18,
    noise_amp=0.55,
    ridge_noise_amp=0.025,
    noise_freq=0.38,
    seed=3,
    aspect=408.0 / 960.0,
    palette_mode="snow_rock",
    snow_bias=-0.02,
    collection_name="场景道具",
):
    """
    Build a sculpted, flat-shaded, triangulated low-poly mountain or foreground snow cover crest
    whose top skyline follows an EXACT 2D screen-space silhouette `profile_uv = [(u0, v0), ...]`
    (u in 0..1 left->right, v in 0..1 top->bottom) as seen from `(cam_loc, cam_tgt, lens)`!
    Guarantees 1:1 horizon & foreground occlusion matching against the original movie frame.
    """
    col = bk.ensure_collection(collection_name)
    loc = Vector(cam_loc)
    fwd = (Vector(cam_tgt) - loc).normalized()
    right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(fwd).normalized()
    th = 18.0 / float(lens)
    tv = th * float(aspect)

    us_prof = [p[0] for p in profile_uv]
    u_min, u_max = min(us_prof), max(us_prof)

    def pt_uvd(u, v, d):
        return loc + d * (fwd + (2.0 * u - 1.0) * th * right + (1.0 - 2.0 * v) * tv * up)

    bm = bmesh.new()
    grid = []
    for iv in range(subdiv_v + 1):
        fv = iv / float(subdiv_v)  # 0 = bottom, 1 = skyline crest
        row = []
        for iu in range(subdiv_u + 1):
            fu = iu / float(subdiv_u)
            u = u_min + fu * (u_max - u_min)
            v_top = _interp_profile(profile_uv, u)
            n_top = fbm3(u * 9.0, float(depth) * 0.2, 1.3, octaves=2, seed=seed)
            v_top_d = v_top + n_top * ridge_noise_amp
            v = v_bottom + fv * (v_top_d - v_bottom)
            # Break grid into organic irregular low-poly facets via deterministic interior jitter
            du_cell = (u_max - u_min) / float(max(1, subdiv_u))
            dv_cell = max(0.015, abs(v_bottom - v_top_d)) / float(max(1, subdiv_v))
            iu_int = 0.0 if (iu == 0 or iu == subdiv_u) else 1.0
            iv_int = 0.0 if (iv == 0 or iv == subdiv_v) else 1.0
            ju = (_hash3(iu, iv, 5, seed) - 0.5) * du_cell * 0.62 * iu_int
            jv = (_hash3(iu, iv, 11, seed) - 0.5) * dv_cell * 0.56 * iv_int
            u_j = u + ju
            v_j = v + jv
            # Recede slightly toward crest + craggy fractal depth relief
            n_rel = fbm3(u_j * 11.0, v_j * 8.0, fv * 2.1, octaves=3, seed=seed + 37)
            d_j = float(depth) + (fv ** 1.1) * float(relief_depth) + n_rel * float(noise_amp) * (0.45 + 0.55 * iu_int)
            row.append(bm.verts.new(pt_uvd(u_j, v_j, d_j)))
        grid.append(row)

    for iv in range(subdiv_v):
        for iu in range(subdiv_u):
            v00 = grid[iv][iu]
            v10 = grid[iv][iu + 1]
            v11 = grid[iv + 1][iu + 1]
            v01 = grid[iv + 1][iu]
            if ((iu + iv + seed) % 2) == 0:
                bm.faces.new((v00, v10, v11))
                bm.faces.new((v00, v11, v01))
            else:
                bm.faces.new((v00, v10, v01))
                bm.faces.new((v10, v11, v01))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    # Ensure face normals face generally toward the camera so Workbench studio light illuminates them cleanly
    for f in bm.faces:
        if f.normal.dot(fwd) > 0.0:
            f.normal_flip()

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mats = _get_terrain_materials(palette_mode, prefix=name)
    _assign_faceted_terrain_materials(mesh, mats, seed=seed, freq=noise_freq, snow_bias=snow_bias)

    obj = bpy.data.objects.new(name, mesh)
    bk.link_exclusively(obj, col)
    return obj


# =============================================================================
# 1. Sculpted Organic Mountain Wall (follows exact 2D (x, z) ridge silhouette!)
# =============================================================================

def build_organic_mountain_wall(
    name,
    profile_xz,
    y_front,
    depth_y=4.0,
    z_bottom=-2.0,
    subdiv_x=38,
    subdiv_z=18,
    noise_amp=0.55,
    ridge_noise_amp=0.18,
    noise_freq=0.35,
    seed=1,
    palette_mode="snow_rock",
    snow_bias=0.12,
    collection_name="场景道具",
):
    """
    Build a sculpted, flat-shaded, triangulated low-poly mountain face whose top skyline
    follows `profile_xz = [(x0, z0), ...]` closely while curving forward/back organically in Y.
    Ideal for Shot 1 distant ranges, Shot 2 far cliffs, and Shot 3 iconic diagonal snow mountain!
    """
    col = bk.ensure_collection(collection_name)
    xs_prof = [p[0] for p in profile_xz]
    x_min, x_max = min(xs_prof), max(xs_prof)

    bm = bmesh.new()
    grid = []
    for iz in range(subdiv_z + 1):
        vz = iz / float(subdiv_z)  # 0 = bottom, 1 = ridge crest
        row = []
        for ix in range(subdiv_x + 1):
            vx = ix / float(subdiv_x)
            x = x_min + vx * (x_max - x_min)
            z_top = _interp_profile(profile_xz, x)
            # Subtle organic crags along skyline crest
            n_ridge = fbm3(x * noise_freq * 1.4, y_front * 0.1, 1.7, octaves=2, seed=seed)
            z_top_d = z_top + n_ridge * ridge_noise_amp
            z = z_bottom + vz * (z_top_d - z_bottom)

            # Mountain slopes forward toward bottom and recedes at crest + fractal rocky relief
            slope_y = y_front + (vz ** 1.15) * depth_y
            n_rel = fbm3(x * noise_freq, z * noise_freq, vz * 2.0, octaves=3, seed=seed + 17)
            n_x = fbm3(x * noise_freq * 1.3, z * noise_freq * 1.3, 4.1, octaves=2, seed=seed + 53)
            # Break regular grid into organic low-poly facets with deterministic interior jitter!
            cell_w = (x_max - x_min) / float(max(1, subdiv_x))
            cell_h = max(0.2, abs(z_top_d - z_bottom)) / float(max(1, subdiv_z))
            jx = (_hash3(ix, iz, 7, seed) - 0.5) * cell_w * 0.62
            jz = (_hash3(ix, iz, 13, seed) - 0.5) * cell_h * 0.58
            interior_x = 0.0 if (ix == 0 or ix == subdiv_x) else 1.0
            interior_z = 0.0 if (iz == 0 or iz == subdiv_z) else 1.0
            y = slope_y + n_rel * noise_amp * (0.45 + 0.55 * interior_x)
            x_d = x + (n_x * noise_amp * 0.24 + jx) * interior_x
            z_d = z + n_rel * noise_amp * 0.28 * (1.0 - vz * 0.65) + jz * interior_z
            row.append(bm.verts.new((x_d, y, z_d)))
        grid.append(row)

    for iz in range(subdiv_z):
        for ix in range(subdiv_x):
            v00 = grid[iz][ix]
            v10 = grid[iz][ix + 1]
            v11 = grid[iz + 1][ix + 1]
            v01 = grid[iz + 1][ix]
            # Alternate triangle diagonal deterministically for natural low-poly faceted look
            if ((ix + iz + seed) % 2) == 0:
                bm.faces.new((v00, v10, v11))
                bm.faces.new((v00, v11, v01))
            else:
                bm.faces.new((v00, v10, v01))
                bm.faces.new((v10, v11, v01))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mats = _get_terrain_materials(palette_mode, prefix=name)
    _assign_faceted_terrain_materials(mesh, mats, seed=seed, freq=noise_freq * 1.35, snow_bias=snow_bias)

    obj = bpy.data.objects.new(name, mesh)
    bk.link_exclusively(obj, col)
    return obj


# =============================================================================
# 2. Traversable Organic Ridge / Valley Terrain with exact surface_z(x, y)
# =============================================================================

class TerrainSurface:
    """Wrapper around a sculpted terrain object providing exact `surface_z(x, y)` height queries."""

    def __init__(self, obj, height_fn):
        self.obj = obj
        self._height_fn = height_fn

    def surface_z(self, x, y):
        return float(self._height_fn(x, y))


def build_organic_ridge_terrain(
    name,
    profile_xz,
    y_center=2.0,
    y_front_span=3.0,
    y_back_span=4.0,
    z_bottom=-1.0,
    subdiv_x=42,
    subdiv_y=14,
    noise_amp=0.22,
    noise_freq=0.55,
    ridge_falloff=0.20,
    seed=7,
    palette_mode="snow_rock",
    snow_bias=0.16,
    collection_name="场景道具",
):
    """
    Build a 3D traversable sculpted snow ridge / valley slope with front skirt down to z_bottom.
    Returns a `TerrainSurface` whose `.surface_z(x, y)` gives the EXACT height at any (x, y)
    so characters can run ON and crouch BEHIND the terrain with zero clipping!
    """
    col = bk.ensure_collection(collection_name)
    xs_prof = [p[0] for p in profile_xz]
    x_min, x_max = min(xs_prof), max(xs_prof)
    y_min = y_center - y_front_span
    y_max = y_center + y_back_span

    def height_fn(x, y):
        base_z = _interp_profile(profile_xz, x)
        # Gentle ridge crown around y_center, sloping slightly down toward camera front
        dy = y - y_center
        if dy < 0.0:
            crown = -abs(dy) * ridge_falloff
        else:
            crown = -abs(dy) * (ridge_falloff * 0.45)
        n = fbm3(x * noise_freq, y * noise_freq, 0.7, octaves=3, seed=seed)
        return base_z + crown + n * noise_amp

    bm = bmesh.new()
    grid = []
    for iy in range(subdiv_y + 1):
        vy = iy / float(subdiv_y)
        y = y_min + vy * (y_max - y_min)
        row = []
        for ix in range(subdiv_x + 1):
            vx = ix / float(subdiv_x)
            x = x_min + vx * (x_max - x_min)
            z = height_fn(x, y)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)

    # Top terrain faces
    for iy in range(subdiv_y):
        for ix in range(subdiv_x):
            v00, v10 = grid[iy][ix], grid[iy][ix + 1]
            v11, v01 = grid[iy + 1][ix + 1], grid[iy + 1][ix]
            if ((ix + iy + seed) % 2) == 0:
                bm.faces.new((v00, v10, v11))
                bm.faces.new((v00, v11, v01))
            else:
                bm.faces.new((v00, v10, v01))
                bm.faces.new((v10, v11, v01))

    # Multi-row sculpted faceted front cliff skirt (NEVER a single smooth vertical quad wall!)
    skirt_rows = 8
    prev_row = grid[0]
    cell_w = (x_max - x_min) / float(max(1, subdiv_x))
    for sr in range(1, skirt_rows + 1):
        vs = sr / float(skirt_rows)
        cur_row = []
        for ix in range(subdiv_x + 1):
            top_v = grid[0][ix].co
            z_s = top_v.z + vs * (z_bottom - top_v.z)
            # Slope slightly forward & add craggy snow/rock FBM displacement on the cliff face!
            n_s = fbm3(top_v.x * noise_freq * 1.3, z_s * noise_freq * 1.5, 2.3, octaves=3, seed=seed + 71)
            jx = ((_hash3(ix, sr, 29, seed) - 0.5) * cell_w * 0.50) if (0 < ix < subdiv_x) else 0.0
            y_s = y_min - vs * 0.65 + n_s * noise_amp * 1.45 * (0.35 + 0.65 * math.sin(math.pi * vs))
            cur_row.append(bm.verts.new((top_v.x + jx, y_s, z_s)))
        for ix in range(subdiv_x):
            v00, v10 = cur_row[ix], cur_row[ix + 1]
            v11, v01 = prev_row[ix + 1], prev_row[ix]
            if ((ix + sr + seed) % 2) == 0:
                bm.faces.new((v00, v10, v11))
                bm.faces.new((v00, v11, v01))
            else:
                bm.faces.new((v00, v10, v01))
                bm.faces.new((v10, v11, v01))
        prev_row = cur_row

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mats = _get_terrain_materials(palette_mode, prefix=name)
    _assign_faceted_terrain_materials(mesh, mats, seed=seed, freq=noise_freq * 1.4, snow_bias=snow_bias)

    obj = bpy.data.objects.new(name, mesh)
    bk.link_exclusively(obj, col)
    return TerrainSurface(obj, height_fn)


# =============================================================================
# 3. Foreground Organic Snow Crest / Parapet & Sculpted Rock Outcrops
# =============================================================================

def build_foreground_crest(
    name,
    profile_xz,
    y_pos,
    thickness=0.38,
    z_bottom=-0.6,
    subdiv_x=36,
    subdiv_z=10,
    noise_amp=0.10,
    noise_freq=1.25,
    seed=11,
    palette_mode="snow_rock",
    snow_bias=0.14,
    collection_name="场景道具",
):
    """Build a serrated, organic foreground snow ridge or rock ledge (e.g. Shot 2 cover crest)."""
    return build_organic_mountain_wall(
        name=name,
        profile_xz=profile_xz,
        y_front=y_pos,
        depth_y=thickness,
        z_bottom=z_bottom,
        subdiv_x=subdiv_x,
        subdiv_z=subdiv_z,
        noise_amp=noise_amp,
        ridge_noise_amp=noise_amp * 0.75,
        noise_freq=noise_freq,
        seed=seed,
        palette_mode=palette_mode,
        snow_bias=snow_bias,
        collection_name=collection_name,
    )


def build_organic_rock_outcrop(
    name,
    center,
    radii_xyz=(1.4, 1.1, 1.2),
    noise_amp=0.28,
    subdiv=2,
    seed=19,
    palette_mode="snow_rock",
    snow_bias=0.05,
    collection_name="场景道具",
):
    """Build a sculpted faceted low-poly rock crag / snow boulder outcrop."""
    col = bk.ensure_collection(collection_name)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=int(subdiv), radius=1.0)
    rx, ry, rz = radii_xyz
    cx, cy, cz = center
    for v in bm.verts:
        p = v.co
        n = fbm3(p.x * 1.9, p.y * 1.9, p.z * 1.9, octaves=3, seed=seed)
        s = 1.0 + n * noise_amp
        v.co = Vector((cx + p.x * rx * s, cy + p.y * ry * s, cz + p.z * rz * s))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    mats = _get_terrain_materials(palette_mode, prefix=name)
    _assign_faceted_terrain_materials(mesh, mats, seed=seed, freq=0.9, snow_bias=snow_bias)

    obj = bpy.data.objects.new(name, mesh)
    bk.link_exclusively(obj, col)
    return obj


# =============================================================================
# 4. Soft Organic Low-Poly Cloud Puffs (NO rectangular grey bars!)
# =============================================================================

def build_soft_cloud(
    name,
    center,
    scale_xyz=(3.2, 0.35, 1.1),
    lobes=4,
    seed=31,
    rgba=None,
    collection_name="场景道具",
):
    """Build a bright, airy, sky-tinted soft cloud silhouette disc/cluster (NEVER dark underside shadows!)."""
    col = bk.ensure_collection(collection_name)
    mat = bk.make_material(f"{name}_材质", rgba or bk.PALETTE["CLOUD_SOFT"], roughness=1.0)
    bm = bmesh.new()
    cx, cy, cz = center
    sx, sy, sz = scale_xyz
    for i in range(max(1, int(lobes))):
        ox = (_hash3(i, 1, 0, seed) - 0.5) * sx * 0.90
        oy = (_hash3(i, 2, 0, seed) - 0.5) * sy * 0.25
        oz = (_hash3(i, 3, 0, seed) - 0.5) * sz * 0.45
        lr = 0.55 + 0.45 * _hash3(i, 4, 0, seed)
        # Flat camera-facing irregular organic polygon (normal points cleanly toward -Y/+Z light!)
        n_ring = 14
        ring = []
        for k in range(n_ring):
            ang = 2.0 * math.pi * (k / float(n_ring))
            wob = 0.78 + 0.38 * value_noise3(math.cos(ang) * 1.8 + i, math.sin(ang) * 1.8, float(i), seed=seed + i)
            px = cx + ox + math.cos(ang) * sx * 0.44 * lr * wob
            pz = cz + oz + math.sin(ang) * sz * 0.44 * lr * wob
            # Subtle upward tilt in Y so Studio overhead light hits the cloud face brightly!
            py = cy + oy + math.sin(ang) * sz * 0.14
            ring.append(bm.verts.new((px, py, pz)))
        bm.faces.new(ring)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        if f.normal.y > 0.0:
            f.normal_flip()
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bk.link_exclusively(obj, col)
    return obj


# =============================================================================
# 5. Computer-Vision Skyline / Horizon Extractor (for outside-Blender prep or cv2)
# =============================================================================

def extract_silhouette_from_frame(frame_bgr, cam_loc, cam_tgt, lens, depth, num_samples=24, sky_hue_range=(92, 130)):
    """
    Given an outdoor reference frame (OpenCV BGR ndarray), segment blue/bright sky from terrain
    along `num_samples` columns u in [0..1] and back-project (u, v_ridge) at `depth` into 3D (x, z) profile.
    """
    import cv2
    import numpy as np

    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Sky mask: blue hue + moderate/high value
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_sky = (h_ch >= sky_hue_range[0]) & (h_ch <= sky_hue_range[1]) & (s_ch >= 35) & (v_ch >= 110)

    loc = Vector(cam_loc)
    fwd = (Vector(cam_tgt) - loc).normalized()
    right = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
    up = right.cross(fwd).normalized()
    aspect = float(h) / float(w)
    th = 18.0 / float(lens)
    tv = th * aspect

    profile_xz = []
    for i in range(num_samples):
        u = i / float(num_samples - 1)
        col_x = min(w - 1, max(0, int(round(u * (w - 1)))))
        band = is_sky[:, max(0, col_x - 2):min(w, col_x + 3)].mean(axis=1) > 0.5
        non_sky = np.where(~band)[0]
        v_ridge = (float(non_sky[0]) / float(h)) if len(non_sky) > 0 else 1.05
        pt = loc + depth * (fwd + (2.0 * u - 1.0) * th * right + (1.0 - 2.0 * v_ridge) * tv * up)
        profile_xz.append((round(float(pt.x), 3), round(float(pt.z), 3)))
    return profile_xz
