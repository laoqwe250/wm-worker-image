"""
previs_autoset.py — V12.5 Automatic Colored 3D Background builder (Blender 4.x / 5.x side, pure bmesh).

Consumes `scene_bundle_v12.json` (scene_extract_v12.py) and builds a layered, color-card-safe set:
  * ground  (`地面_*`, palette ground colors, patchwork grid slightly larger than the footprint, top at Z=0)
  * slope ramps (`地面_坡道_*`) when no terrain mesh is built
  * wall planes as thin beveled slabs with architectural layering (plinth, string course, window band,
    pilasters, recessed upper band, cornice) colored from the palette zones
  * horizon backdrop (hazy hills, skyline blocks, tree clumps) + world sky gradient (camera rays only;
    ambient light stays neutral white -> Color Card calibration untouched; view transform/exposure untouched)
  * low-poly terrain (`地面_地形网格`, flat shaded, 3 layer materials) for uneven scenes
  * auto-layout props via previs_props builders + the extra builders defined here
    (sofa, bed, street lamp, pillar, door, window, bench, bicycle, potted plant, bus)
  * lighting: `主柔光_Key` rotated to the estimated sun azimuth/elevation and tinted <= 15% toward the
    estimated Kelvin color (energy unchanged).

All bases at Z >= 0 (terrain flats are sunk 12 mm under the Z=0 ground plane to avoid z-fighting; terrain is a
ground-class `地面_` object). Deterministic (crc32-seeded RNG). Env names never contain front-prop keywords.

API:
  build_auto_set(bundle_or_path, shot_key=None, zone_offset=(0,0,0), collection_name="场景环境",
                 with_terrain=True, with_layout=True, apply_lighting=True, scene=None,
                 hero_clear_xy=None, with_backdrop=True) -> dict summary
  apply_camera_from_bundle(cam_obj, shot) -> sets the canonical shot camera (location/rotation/lens).
"""
from __future__ import annotations

import json
import math
import random
import sys
import zlib
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import blender_kit as bk  # noqa: E402
import previs_props as pp  # noqa: E402
from previs_props import _bm_add_bevel_box, _bm_add_cyl, _bm_add_torus, _finish_mesh_obj  # noqa: E402

FRONT_PROP_KEYWORDS = ("水杯", "茶杯", "咖啡杯", "品鉴杯", "酒杯", "饮料", "手机", "手持", "身前", "面包", "衣物", "柠檬", "prop_", "cup", "mug", "phone", "pretzel")
SAT_CAP = 0.55
ACTOR_SAT_CAP = 0.40
TERRAIN_SINK = 0.012


# =============================================================================
# Color-card helpers (pure python mirror of extract_scene_palette.sanitize_env_rgb)
# =============================================================================

def _sat(c):
    mx, mn = max(c[:3]), min(c[:3])
    return (mx - mn) / max(1e-5, mx)


def _classify_char(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    if (mx - mn) / max(1e-5, mx) < 0.32:
        return None
    if r >= 0.35 and r > g * 1.9 and r > b * 1.9:
        return "RED"
    if b >= 0.30 and b > r * 1.9 and b > g * 1.25:
        return "BLUE"
    if g >= 0.20 and g > r * 1.35 and g > b * 1.25:
        return "GREEN"
    if r >= 0.45 and g >= 0.22 and b <= 0.12 and r > b * 3.5 and g > b * 2.2:
        return "YELLOW"
    if r >= 0.14 and b >= 0.25 and g < min(r, b) * 0.78 and b > g * 1.65:
        return "PURPLE"
    return None


def _desat(c, cap):
    s = _sat(c)
    if s <= cap:
        return list(c[:3])
    mx = max(c[:3])
    k = max(0.0, cap - 0.003) / s
    return [mx - (mx - x) * k for x in c[:3]]


def safe_env_rgba(c, sat_cap=SAT_CAP, veg=False):
    """Clamp to an audit-safe environment color (linear RGBA). Deterministic, never raises for finite input."""
    rgb = [min(1.0, max(0.0, float(x))) for x in list(c)[:3]]
    mx = max(rgb)
    if mx < 0.035:
        rgb = [0.035, 0.035, 0.035] if mx < 1e-6 else [x * 0.035 / mx for x in rgb]
    elif mx > 0.86:
        rgb = [x * 0.86 / mx for x in rgb]
    cap = sat_cap
    r, g, b = rgb
    if veg or (g >= max(r, b) and g > r * 1.08 and g > b * 1.04):
        cap = min(cap, ACTOR_SAT_CAP)
    rgb = _desat(rgb, cap)
    if _classify_char(*rgb) is not None:
        rgb = _desat(rgb, ACTOR_SAT_CAP)
    return (round(rgb[0], 4), round(rgb[1], 4), round(rgb[2], 4), 1.0)


def _mix(a, b, t):
    return tuple(a[i] * (1.0 - t) + b[i] * t for i in range(3)) + (1.0,)


def _foliage(c, lo=0.12, hi=0.34):
    """Lift/limit a vegetation palette color into a readable muted-green range (hue kept, sat <= 0.40)."""
    mx = max(c[:3])
    k = 1.0 if mx < 1e-6 else (lo / mx if mx < lo else (hi / mx if mx > hi else 1.0))
    return safe_env_rgba(tuple(x * k for x in c[:3]) + (1.0,), veg=True)


def _scale(c, k):
    return tuple(min(1.0, c[i] * k) for i in range(3)) + (1.0,)


def _srgb_to_lin(x):
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def kelvin_to_linear_rgb(k):
    t = max(10.0, min(400.0, float(k) / 100.0))
    r = 255.0 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    g = (99.4708025861 * math.log(t) - 161.1195681661) if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    lin = [_srgb_to_lin(min(1.0, max(0.0, v / 255.0))) for v in (r, g, b)]
    m = max(lin)
    return tuple(v / m for v in lin)


def _check_name(name):
    nl = str(name).lower()
    bad = [kw for kw in FRONT_PROP_KEYWORDS if kw in nl]
    if bad:
        raise ValueError(f"previs_autoset: env object name '{name}' contains front-prop keyword(s) {bad} (would be forced yellow)")
    return name


class _Mats:
    """Per-shot material cache: identical (name) -> same material; colors always sanitized."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.cache = {}

    def get(self, key, rgba, veg=False, roughness=0.72):
        nm = _check_name(f"{self.prefix}_{key}")
        if nm in self.cache:
            return self.cache[nm]
        m = bk.make_material(nm, safe_env_rgba(rgba, veg=veg), roughness=roughness, specular=0.22, coat_weight=0.0, ao_darken=0.20)
        self.cache[nm] = m
        return m


# =============================================================================
# Extra multi-part builders (forward = +Y like previs_props, face -Y toward camera with yaw; bottoms at Z>=0.001)
# =============================================================================

def _root_empty(name, col, location, yaw, size=0.4):
    root = bpy.data.objects.new(_check_name(name), None)
    root.empty_display_type = "ARROWS"
    root.empty_display_size = size
    root.rotation_mode = "XYZ"
    root.location = Vector(location)
    root.rotation_euler = Euler((0.0, 0.0, float(yaw)), "XYZ")
    bk.link_exclusively(root, col)
    return root


def _env_mat(name, rgba, roughness=0.6, metallic=0.0):
    return bk.make_material(_check_name(name), safe_env_rgba(rgba), roughness=roughness, metallic=metallic, specular=0.25, coat_weight=0.02)


def add_sofa_prop(name="沙发", style="three_seat", location=(0.0, 0.0, 0.0), yaw=0.0, width=2.0,
                  rgba=(0.36, 0.30, 0.26, 1.0), cushion_rgba=(0.58, 0.52, 0.45, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_f = _env_mat(f"{mp}_框架材", rgba)
    m_c = _env_mat(f"{mp}_坐垫材", cushion_rgba, roughness=0.8)
    m_l = _env_mat(f"{mp}_脚材", (0.20, 0.17, 0.15, 1.0))
    w = float(width)
    d = 0.90
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (w, d, 0.24), center=(0.0, 0.0, 0.10 + 0.12), bevel=0.04, segs=2, mat_idx=0)
    _bm_add_bevel_box(bm, (w, 0.24, 0.50), center=(0.0, d * 0.5 - 0.12, 0.34 + 0.25), bevel=0.06, segs=2, mat_idx=0)
    for sx in (-1.0, 1.0):
        _bm_add_bevel_box(bm, (0.18, d, 0.30), center=(sx * (w * 0.5 - 0.09), 0.0, 0.34 + 0.15), bevel=0.06, segs=2, mat_idx=0)
    n = 3 if style == "three_seat" else 2
    cw = (w - 0.40) / n
    for k in range(n):
        cx = -0.5 * (w - 0.40) + cw * (k + 0.5)
        _bm_add_bevel_box(bm, (cw - 0.02, d - 0.30, 0.14), center=(cx, -0.08, 0.34 + 0.07), bevel=0.045, segs=2, mat_idx=1)
        _bm_add_bevel_box(bm, (cw - 0.04, 0.16, 0.36), center=(cx, d * 0.5 - 0.30, 0.48 + 0.18), rot_xyz=(-0.12, 0.0, 0.0), bevel=0.05, segs=2, mat_idx=1)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            _bm_add_cyl(bm, 0.03, 0.025, 0.10, center=(sx * (w * 0.5 - 0.10), sy * (d * 0.5 - 0.10), 0.051), segs=10, mat_idx=2)
    return _finish_mesh_obj(_check_name(mp), bm, [m_f, m_c, m_l], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=True)


def add_bed_prop(name="床铺", style="double", location=(0.0, 0.0, 0.0), yaw=0.0,
                 frame_rgba=(0.42, 0.30, 0.22, 1.0), sheet_rgba=(0.74, 0.72, 0.68, 1.0), duvet_rgba=(0.46, 0.50, 0.56, 1.0),
                 collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_f = _env_mat(f"{mp}_床架材", frame_rgba)
    m_s = _env_mat(f"{mp}_床单材", sheet_rgba, roughness=0.85)
    m_d = _env_mat(f"{mp}_被褥材", duvet_rgba, roughness=0.85)
    w = 1.60 if style == "double" else 1.00
    L = 2.05
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (w + 0.08, L + 0.06, 0.26), center=(0.0, 0.0, 0.08 + 0.13), bevel=0.03, segs=2, mat_idx=0)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            _bm_add_bevel_box(bm, (0.07, 0.07, 0.09), center=(sx * (w * 0.5 - 0.02), sy * (L * 0.5 - 0.02), 0.046), bevel=0.01, segs=1, mat_idx=0)
    _bm_add_bevel_box(bm, (w + 0.10, 0.08, 0.62), center=(0.0, L * 0.5 + 0.04, 0.34 + 0.31), bevel=0.03, segs=2, mat_idx=0)
    _bm_add_bevel_box(bm, (w, L - 0.04, 0.20), center=(0.0, 0.0, 0.34 + 0.10), bevel=0.06, segs=3, mat_idx=1)
    for k in range(2 if style == "double" else 1):
        px = (k - 0.5) * 0.70 if style == "double" else 0.0
        _bm_add_bevel_box(bm, (0.60, 0.36, 0.13), center=(px, L * 0.5 - 0.30, 0.54 + 0.06), bevel=0.05, segs=2, mat_idx=1)
    _bm_add_bevel_box(bm, (w + 0.04, L * 0.62, 0.08), center=(0.0, -L * 0.17, 0.54 + 0.04), bevel=0.035, segs=2, mat_idx=2)
    return _finish_mesh_obj(_check_name(mp), bm, [m_f, m_s, m_d], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=True)


def add_street_lamp_prop(name="路灯", location=(0.0, 0.0, 0.0), yaw=0.0, height=5.5,
                         pole_rgba=(0.24, 0.26, 0.28, 1.0), lamp_rgba=(0.90, 0.88, 0.80, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_p = _env_mat(f"{mp}_灯杆材", pole_rgba, roughness=0.4, metallic=0.3)
    m_l = _env_mat(f"{mp}_灯罩材", lamp_rgba, roughness=0.3)
    h = float(height)
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (0.34, 0.34, 0.30), center=(0.0, 0.0, 0.151), bevel=0.03, segs=2, mat_idx=0)
    _bm_add_cyl(bm, 0.10, 0.09, 0.20, center=(0.0, 0.0, 0.40), segs=14, mat_idx=0)
    _bm_add_cyl(bm, 0.075, 0.05, h - 0.5, center=(0.0, 0.0, 0.5 + (h - 0.5) * 0.5), segs=14, mat_idx=0)
    _bm_add_cyl(bm, 0.035, 0.03, 1.0, center=(0.0, -0.42, h - 0.10), rot_xyz=(math.pi * 0.5 - 0.10, 0.0, 0.0), segs=10, mat_idx=0)
    _bm_add_bevel_box(bm, (0.30, 0.52, 0.12), center=(0.0, -0.92, h - 0.12), bevel=0.04, segs=2, mat_idx=0, top_scale_xy=(0.7, 0.8))
    _bm_add_bevel_box(bm, (0.24, 0.44, 0.04), center=(0.0, -0.92, h - 0.19), bevel=0.012, segs=1, mat_idx=1)
    return _finish_mesh_obj(_check_name(mp), bm, [m_p, m_l], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=False)


def add_pillar_prop(name="立柱", style="square", location=(0.0, 0.0, 0.0), yaw=0.0, height=3.6, radius=0.28,
                    rgba=(0.62, 0.58, 0.52, 1.0), trim_rgba=(0.48, 0.45, 0.41, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_s = _env_mat(f"{mp}_柱身材", rgba)
    m_t = _env_mat(f"{mp}_柱础材", trim_rgba)
    h, r = float(height), float(radius)
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (r * 2.7, r * 2.7, 0.28), center=(0.0, 0.0, 0.141), bevel=0.03, segs=2, mat_idx=1)
    _bm_add_bevel_box(bm, (r * 2.35, r * 2.35, 0.12), center=(0.0, 0.0, 0.34), bevel=0.025, segs=2, mat_idx=1)
    shaft_h = h - 0.40 - 0.42
    if style == "round":
        _bm_add_cyl(bm, r, r * 0.92, shaft_h, center=(0.0, 0.0, 0.40 + shaft_h * 0.5), segs=20, mat_idx=0)
    else:
        _bm_add_bevel_box(bm, (r * 2.0, r * 2.0, shaft_h), center=(0.0, 0.0, 0.40 + shaft_h * 0.5), bevel=0.03, segs=2, mat_idx=0)
    _bm_add_bevel_box(bm, (r * 2.4, r * 2.4, 0.14), center=(0.0, 0.0, h - 0.35), bevel=0.03, segs=2, mat_idx=1)
    _bm_add_bevel_box(bm, (r * 2.9, r * 2.9, 0.22), center=(0.0, 0.0, h - 0.11), bevel=0.03, segs=2, mat_idx=1)
    return _finish_mesh_obj(_check_name(mp), bm, [m_s, m_t], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=(style == "round"))


def add_door_prop(name="门扇", location=(0.0, 0.0, 0.0), yaw=0.0, width=1.0, height=2.15,
                  leaf_rgba=(0.40, 0.28, 0.20, 1.0), frame_rgba=(0.70, 0.66, 0.60, 1.0), collection_name="场景环境"):
    """Wall-mounted door (front face toward local -Y). Place `location` ON the wall front plane."""
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_l = _env_mat(f"{mp}_门板材", leaf_rgba)
    m_f = _env_mat(f"{mp}_门框材", frame_rgba)
    m_h = _env_mat(f"{mp}_把手材", (0.62, 0.60, 0.56, 1.0), roughness=0.3, metallic=0.4)
    w, h = float(width), float(height)
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (w, 0.06, h - 0.02), center=(0.0, -0.025, 0.011 + (h - 0.02) * 0.5), bevel=0.008, segs=1, mat_idx=0)
    for zc, ph in ((h * 0.30, h * 0.36), (h * 0.73, h * 0.36)):
        _bm_add_bevel_box(bm, (w * 0.70, 0.03, ph * 0.80), center=(0.0, -0.060, zc), bevel=0.012, segs=2, mat_idx=0)
    for sx in (-1.0, 1.0):
        _bm_add_bevel_box(bm, (0.09, 0.12, h + 0.06), center=(sx * (w * 0.5 + 0.045), -0.05, 0.001 + (h + 0.06) * 0.5), bevel=0.012, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (w + 0.27, 0.13, 0.11), center=(0.0, -0.055, h + 0.06 + 0.055), bevel=0.015, segs=1, mat_idx=1)
    _bm_add_cyl(bm, 0.022, 0.022, 0.06, center=(w * 0.36, -0.085, h * 0.47), rot_xyz=(math.pi * 0.5, 0.0, 0.0), segs=10, mat_idx=2)
    return _finish_mesh_obj(_check_name(mp), bm, [m_l, m_f, m_h], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=False)


def add_window_prop(name="窗户", location=(0.0, 0.0, 0.0), yaw=0.0, width=1.2, height=1.3, sill_z=0.9,
                    glass_rgba=(0.20, 0.25, 0.30, 1.0), frame_rgba=(0.78, 0.76, 0.72, 1.0), collection_name="场景环境"):
    """Wall-mounted framed window with mullions + sill (front toward local -Y), bottom at `sill_z`."""
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_g = _env_mat(f"{mp}_玻璃材", glass_rgba, roughness=0.15)
    m_f = _env_mat(f"{mp}_窗框材", frame_rgba)
    w, h, z0 = float(width), float(height), max(0.05, float(sill_z))
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (w, 0.03, h), center=(0.0, -0.012, z0 + h * 0.5), bevel=0.004, segs=1, mat_idx=0)
    t = 0.07
    for sx in (-1.0, 1.0):
        _bm_add_bevel_box(bm, (t, 0.07, h + t), center=(sx * (w * 0.5 + t * 0.5 - 0.01), -0.035, z0 + h * 0.5), bevel=0.01, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (w + 2 * t, 0.07, t), center=(0.0, -0.035, z0 + h + t * 0.5 - 0.01), bevel=0.01, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (0.04, 0.05, h), center=(0.0, -0.040, z0 + h * 0.5), bevel=0.006, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (w, 0.05, 0.04), center=(0.0, -0.040, z0 + h * 0.55), bevel=0.006, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (w + 0.24, 0.17, 0.06), center=(0.0, -0.075, z0 - 0.03), bevel=0.012, segs=1, mat_idx=1)
    return _finish_mesh_obj(_check_name(mp), bm, [m_g, m_f], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=False)


def add_bench_prop(name="长椅", location=(0.0, 0.0, 0.0), yaw=0.0, length=1.6,
                   wood_rgba=(0.50, 0.36, 0.24, 1.0), iron_rgba=(0.20, 0.21, 0.22, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_w = _env_mat(f"{mp}_木条材", wood_rgba)
    m_i = _env_mat(f"{mp}_铁架材", iron_rgba, roughness=0.45, metallic=0.3)
    L = float(length)
    bm = bmesh.new()
    for k in range(3):
        _bm_add_bevel_box(bm, (L, 0.11, 0.035), center=(0.0, -0.15 + 0.13 * k, 0.45), bevel=0.008, segs=1, mat_idx=0)
    for k in range(2):
        _bm_add_bevel_box(bm, (L, 0.035, 0.10), center=(0.0, 0.25 + 0.01 * k, 0.62 + 0.15 * k), rot_xyz=(-0.18, 0.0, 0.0), bevel=0.008, segs=1, mat_idx=0)
    for sx in (-1.0, 1.0):
        x = sx * (L * 0.5 - 0.12)
        _bm_add_bevel_box(bm, (0.06, 0.08, 0.43), center=(x, -0.17, 0.216), bevel=0.01, segs=1, mat_idx=1)
        _bm_add_bevel_box(bm, (0.06, 0.08, 0.86), center=(x, 0.22, 0.431), rot_xyz=(-0.10, 0.0, 0.0), bevel=0.01, segs=1, mat_idx=1)
        _bm_add_bevel_box(bm, (0.06, 0.46, 0.05), center=(x, 0.02, 0.41), bevel=0.01, segs=1, mat_idx=1)
        _bm_add_bevel_box(bm, (0.06, 0.40, 0.04), center=(x, 0.0, 0.66), bevel=0.01, segs=1, mat_idx=1)
    return _finish_mesh_obj(_check_name(mp), bm, [m_w, m_i], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=False)


def add_bicycle_prop(name="自行车", location=(0.0, 0.0, 0.0), yaw=0.0, frame_rgba=(0.30, 0.34, 0.40, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    root = _root_empty(name, col, location, yaw, size=0.3)
    mp = pp._safe_env_prefix(name)
    m_f = _env_mat(f"{mp}_车架材", frame_rgba, roughness=0.4, metallic=0.2)
    m_t = _env_mat(f"{mp}_轮胎材", (0.12, 0.12, 0.13, 1.0), roughness=0.8)
    m_s = _env_mat(f"{mp}_座材", (0.22, 0.18, 0.16, 1.0))
    R, r = 0.31, 0.022
    bm_w = bmesh.new()
    for wy in (0.52, -0.52):
        _bm_add_torus(bm_w, R, r, major_segs=24, minor_segs=8, center=(0.0, wy, R + r + 0.002), rot_xyz=(0.0, math.pi * 0.5, 0.0), mat_idx=0)
        _bm_add_cyl(bm_w, 0.03, 0.03, 0.08, center=(0.0, wy, R + r + 0.002), rot_xyz=(0.0, math.pi * 0.5, 0.0), segs=8, mat_idx=0)
    _finish_mesh_obj(_check_name(f"{mp}_车轮"), bm_w, [m_t], col, parent=root, smooth=True)
    hub = R + r + 0.002
    bm = bmesh.new()

    def tube(p0, p1, rad=0.017):
        v0, v1 = Vector(p0), Vector(p1)
        dvec = v1 - v0
        q = dvec.to_track_quat("Z", "Y")
        _bm_add_cyl(bm, rad, rad, dvec.length, center=tuple((v0 + v1) * 0.5), rot_xyz=tuple(q.to_euler("XYZ")), segs=8, mat_idx=0)

    bb = (0.0, 0.0, 0.30)
    seat = (0.0, -0.12, 0.86)
    head = (0.0, 0.40, 0.92)
    tube(bb, seat)
    tube(bb, head)
    tube(seat, head)
    tube(bb, (0.0, -0.52, hub))
    tube(seat, (0.0, -0.52, hub), 0.013)
    tube(head, (0.0, 0.52, hub))
    tube((0.0, 0.40, 0.92), (0.0, 0.36, 1.02))
    _bm_add_cyl(bm, 0.013, 0.013, 0.54, center=(0.0, 0.36, 1.02), rot_xyz=(0.0, math.pi * 0.5, 0.0), segs=8, mat_idx=0)
    _bm_add_bevel_box(bm, (0.12, 0.24, 0.05), center=(0.0, -0.13, 0.90), bevel=0.02, segs=2, mat_idx=1)
    _finish_mesh_obj(_check_name(f"{mp}_车架"), bm, [m_f, m_s], col, parent=root, smooth=False)
    return root


def add_potted_plant_prop(name="盆栽", location=(0.0, 0.0, 0.0), yaw=0.0, height=1.0,
                          pot_rgba=(0.55, 0.36, 0.26, 1.0), foliage_rgba=(0.26, 0.36, 0.22, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    mp = pp._safe_env_prefix(name)
    m_p = _env_mat(f"{mp}_花盆材", pot_rgba)
    m_g = bk.make_material(_check_name(f"{mp}_叶材"), safe_env_rgba(foliage_rgba, veg=True), roughness=0.75, specular=0.2, coat_weight=0.0)
    m_g2 = bk.make_material(_check_name(f"{mp}_叶亮材"), safe_env_rgba(_scale(foliage_rgba, 1.18), veg=True), roughness=0.75, specular=0.2, coat_weight=0.0)
    h = float(height)
    ph = 0.30 * h
    bm = bmesh.new()
    _bm_add_cyl(bm, 0.13 * h + 0.05, 0.17 * h + 0.06, ph, center=(0.0, 0.0, ph * 0.5 + 0.001), segs=16, mat_idx=0)
    _bm_add_cyl(bm, 0.18 * h + 0.07, 0.18 * h + 0.07, 0.04, center=(0.0, 0.0, ph - 0.02), segs=16, mat_idx=0)
    rng = random.Random(zlib.crc32(name.encode("utf-8")))
    for k in range(5):
        rr = (0.16 + 0.06 * rng.random()) * h + 0.05
        a = 2.0 * math.pi * k / 5.0
        cx, cy = math.cos(a) * 0.10 * h, math.sin(a) * 0.10 * h
        cz = ph + rr * 0.9 + (0.30 * h if k == 4 else 0.0)
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rr)
        bmesh.ops.scale(bm, vec=(1.0, 1.0, 1.15), verts=ret["verts"])
        bmesh.ops.translate(bm, vec=(cx if k < 4 else 0.0, cy if k < 4 else 0.0, cz), verts=ret["verts"])
        for f in {f for v in ret["verts"] for f in v.link_faces}:
            f.material_index = 1 + (k % 2)
    return _finish_mesh_obj(_check_name(mp), bm, [m_p, m_g, m_g2], col, location=location, rotation_euler=(0.0, 0.0, float(yaw)), smooth=False)


def add_bus_prop(name="巴士", location=(0.0, 0.0, 0.0), yaw=0.0, scale=1.0, body_rgba=(0.55, 0.52, 0.46, 1.0), collection_name="场景环境"):
    col = bk.ensure_collection(collection_name)
    root = _root_empty(name, col, location, yaw, size=0.8)
    root.scale = (float(scale),) * 3
    mp = pp._safe_env_prefix(name)
    m_b = _env_mat(f"{mp}_车身材", body_rgba, roughness=0.4, metallic=0.1)
    m_g = _env_mat(f"{mp}_车窗材", (0.15, 0.19, 0.24, 1.0), roughness=0.2)
    m_t = _env_mat(f"{mp}_轮胎材", (0.12, 0.12, 0.13, 1.0), roughness=0.8)
    m_s = _env_mat(f"{mp}_腰线材", (0.30, 0.32, 0.36, 1.0))
    L, W, H = 11.0, 2.5, 3.0
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (W, L, H - 0.35), center=(0.0, 0.0, 0.35 + (H - 0.35) * 0.5), bevel=0.14, segs=3, mat_idx=0)
    _bm_add_bevel_box(bm, (W + 0.02, L * 0.92, 0.85), center=(0.0, -0.1, 2.05), bevel=0.05, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (W * 0.86, 0.04, 1.1), center=(0.0, L * 0.5 + 0.005, 1.95), bevel=0.04, segs=1, mat_idx=1)
    _bm_add_bevel_box(bm, (W + 0.03, L * 0.97, 0.12), center=(0.0, 0.0, 1.25), bevel=0.02, segs=1, mat_idx=2)
    bus_obj = _finish_mesh_obj(_check_name(f"{mp}_车身"), bm, [m_b, m_g, m_s], col, parent=root, smooth=False)
    _ = bus_obj
    bm_w = bmesh.new()
    for sx in (-1.0, 1.0):
        for wy in (3.6, -2.9, -4.0):
            _bm_add_cyl(bm_w, 0.50, 0.50, 0.30, center=(sx * (W * 0.5 - 0.12), wy, 0.502), rot_xyz=(0.0, math.pi * 0.5, 0.0), segs=18, mat_idx=0)
    _finish_mesh_obj(_check_name(f"{mp}_车轮"), bm_w, [m_t], col, parent=root, smooth=True)
    return root


EXTRA_BUILDERS = {
    "add_sofa_prop": add_sofa_prop, "add_bed_prop": add_bed_prop, "add_street_lamp_prop": add_street_lamp_prop,
    "add_pillar_prop": add_pillar_prop, "add_door_prop": add_door_prop, "add_window_prop": add_window_prop,
    "add_bench_prop": add_bench_prop, "add_bicycle_prop": add_bicycle_prop, "add_potted_plant_prop": add_potted_plant_prop,
    "add_bus_prop": add_bus_prop,
}


# =============================================================================
# Set pieces
# =============================================================================

def _load_bundle(bundle_or_path):
    if isinstance(bundle_or_path, dict):
        return bundle_or_path
    p = Path(str(bundle_or_path))
    return json.loads(p.read_text(encoding="utf-8"))


def _pick_shot(bundle, shot_key):
    shots = bundle.get("shots") or []
    if not shots:
        raise ValueError("previs_autoset: bundle has no shots")
    if shot_key is None:
        return shots[0]
    for s in shots:
        if s.get("shot_key") == shot_key:
            return s
    raise KeyError(f"previs_autoset: shot '{shot_key}' not in bundle ({[s.get('shot_key') for s in shots]})")


def _zone(pal, zone, key="dominant", default=(0.5, 0.5, 0.5, 1.0)):
    z = (pal or {}).get(zone) or {}
    c = z.get(key) or z.get("dominant") or default
    return tuple(float(x) for x in c[:3]) + (1.0,)


def _distinct(c, others, min_d=0.035):
    """Nudge lightness until rounded color differs from `others` (keeps Guard B layering countable)."""
    c = tuple(c)
    k = 1.0
    for _ in range(12):
        cc = safe_env_rgba(_scale(c, k))
        if all(max(abs(cc[i] - o[i]) for i in range(3)) >= min_d for o in others):
            return cc
        k = k * 1.10 if max(c[:3]) * k < 0.70 else k * 0.88
    return safe_env_rgba(_scale(c, k))


def _grid_ground(name, x0, x1, y0, y1, cell, mats, col, rng, accent_thr=0.80, variant_thr=0.52):
    """Ground grid at Z=0 with coherent (sum-of-sines) patches: main / variant / accent (paths, dirt, paving)."""
    nx = max(2, int(math.ceil((x1 - x0) / cell)))
    ny = max(2, int(math.ceil((y1 - y0) / cell)))
    waves = [(rng.uniform(0.05, 0.16), rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28), rng.uniform(0.0, 6.28)) for _ in range(4)]

    def noise(x, y):
        s = 0.0
        for f, a, p, q in waves:
            s += math.sin(f * (x * math.cos(a) + y * math.sin(a)) + p) * 0.5 + 0.25 * math.sin(1.7 * f * (x * math.sin(a) - y * math.cos(a)) + q)
        return 0.5 + s / (len(waves) * 1.5)

    bm = bmesh.new()
    verts = [[bm.verts.new((x0 + (x1 - x0) * i / nx, y0 + (y1 - y0) * j / ny, 0.0)) for i in range(nx + 1)] for j in range(ny + 1)]
    for j in range(ny):
        for i in range(nx):
            f = bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
            cxp = x0 + (x1 - x0) * (i + 0.5) / nx
            cyp = y0 + (y1 - y0) * (j + 0.5) / ny
            v = noise(cxp, cyp)
            f.material_index = 2 if v > accent_thr else (1 if v > variant_thr else 0)
    return _finish_mesh_obj(_check_name(name), bm, mats, col, smooth=False)


def _wall_part(bm_list, size, center, mat_idx, bevel=0.012, top_scale=(1.0, 1.0)):
    _bm_add_bevel_box(bm_list, size, center=center, bevel=bevel, segs=1, mat_idx=mat_idx, top_scale_xy=top_scale)


def build_layered_wall(tag, p_left, p_right, n_xy, height, colors, col, extend=1.0, thickness=0.28, windows=True, avoid_xy=None):
    """Thin beveled wall slab + architectural layers. Front face lies on the line p_left->p_right, facing n_xy.
    `avoid_xy`: world XY points (detected windows/doors) where the generated window band leaves a gap."""
    pl, pr = Vector((p_left[0], p_left[1], 0.0)), Vector((p_right[0], p_right[1], 0.0))
    n = Vector((n_xy[0], n_xy[1], 0.0)).normalized()
    c = (pl + pr) * 0.5
    W = (pr - pl).length + 2.0 * extend
    yaw = math.atan2(n.x, -n.y)
    H = float(height)
    H1 = round(0.60 * H, 3) if H > 4.2 else round(min(H - 0.6, 2.9), 3)
    T = float(thickness)
    loc = (c.x, c.y, 0.0)
    rot = (0.0, 0.0, yaw)
    objs = []
    m = colors

    def mk(name, mats, build, smooth=False):
        bm = bmesh.new()
        build(bm)
        o = _finish_mesh_obj(_check_name(name), bm, mats, col, location=loc, rotation_euler=rot, smooth=smooth)
        objs.append(o)
        return o

    mk(f"墙体_主墙_{tag}", [m["main"]], lambda bm: _wall_part(bm, (W, T, H1), (0.0, T * 0.5, H1 * 0.5), 0, bevel=0.015))
    if H - H1 > 0.3:
        mk(f"墙体_上层_{tag}", [m["upper"]], lambda bm: _wall_part(bm, (W, T - 0.06, H - H1), (0.0, T * 0.5 + 0.03, H1 + (H - H1) * 0.5), 0, bevel=0.012))
    mk(f"墙体_踢脚_{tag}", [m["plinth"]], lambda bm: _wall_part(bm, (W + 0.04, 0.12, 0.42), (0.0, -0.02, 0.211), 0, bevel=0.02))
    mk(f"墙体_腰线_{tag}", [m["trim"]], lambda bm: _wall_part(bm, (W + 0.06, 0.18, 0.16), (0.0, -0.03, H1), 0, bevel=0.025))
    mk(f"墙体_檐口_{tag}", [m["trim2"]], lambda bm: _wall_part(bm, (W + 0.14, T + 0.26, 0.24), (0.0, T * 0.5 - 0.08, H - 0.12), 0, bevel=0.03))
    nw = max(1, int(W / 2.9))
    xs = [-0.5 * W + W * (k + 0.5) / nw for k in range(nw)]
    ax = Vector((math.cos(yaw), math.sin(yaw), 0.0))  # local +X in world
    if avoid_xy:
        xs = [x for x in xs if all(abs((Vector((p[0], p[1], 0.0)) - c).dot(ax) - x) > 1.25 for p in avoid_xy)]

    def b_pil(bm):
        for k in range(nw + 1):
            x = -0.5 * W + W * k / nw
            x = max(-0.5 * W + 0.2, min(0.5 * W - 0.2, x))
            _wall_part(bm, (0.32, 0.12, H1 - 0.42), (x, -0.04, 0.42 + (H1 - 0.42) * 0.5), 0, bevel=0.02)

    mk(f"墙体_壁柱_{tag}", [m["pilaster"]], b_pil)
    if windows and xs:
        def b_win(bm):
            for x in xs:
                wz0 = 0.95
                wh = max(0.6, min(1.35, H1 - 1.35))
                _wall_part(bm, (1.10, 0.05, wh), (x, -0.015, wz0 + wh * 0.5), 0, bevel=0.004)
                for sx in (-1.0, 1.0):
                    _wall_part(bm, (0.08, 0.07, wh + 0.08), (x + sx * 0.59, -0.03, wz0 + wh * 0.5), 1, bevel=0.01)
                _wall_part(bm, (1.26, 0.07, 0.08), (x, -0.03, wz0 + wh + 0.04), 1, bevel=0.01)
                _wall_part(bm, (0.04, 0.06, wh), (x, -0.035, wz0 + wh * 0.5), 1, bevel=0.005)
                _wall_part(bm, (1.34, 0.16, 0.06), (x, -0.06, wz0 - 0.03), 1, bevel=0.01)
                if H - H1 > 1.6:
                    uz = H1 + 0.45
                    uh = min(1.1, H - H1 - 0.9)
                    _wall_part(bm, (0.90, 0.05, uh), (x, 0.02, uz + uh * 0.5), 0, bevel=0.004)
                    _wall_part(bm, (1.02, 0.07, 0.07), (x, 0.0, uz - 0.035), 1, bevel=0.01)
        mk(f"墙体_窗带_{tag}", [m["glass"], m["frame"]], b_win)
    return objs, {"width": W, "height": H, "yaw": yaw, "center": [c.x, c.y]}


def _hill(name, center, radius, height, mat, col, seed):
    bm = bmesh.new()
    ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    rng = random.Random(seed)
    for v in ret["verts"]:
        jit = 1.0 + 0.10 * (rng.random() - 0.5)
        v.co.x *= radius * jit
        v.co.y *= radius * 0.55 * jit
        v.co.z = max(0.0, v.co.z) * height * jit
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    return _finish_mesh_obj(_check_name(name), bm, [mat], col, location=(center[0], center[1], 0.0),
                            rotation_euler=(0.0, 0.0, math.atan2(-center[0], center[1])), smooth=False)


def _skyline_block(name, center, w, d, h, mats, col, rng):
    bm = bmesh.new()
    _bm_add_bevel_box(bm, (w, d, h), center=(0.0, 0.0, h * 0.5 + 0.001), bevel=0.06, segs=1, mat_idx=0)
    _bm_add_bevel_box(bm, (w * 0.82, d * 0.82, min(1.6, 0.12 * h)), center=(0.0, 0.0, h + min(1.6, 0.12 * h) * 0.5), bevel=0.05, segs=1, mat_idx=1)
    n_floors = max(1, int(h / 3.2) - 1)
    for k in range(n_floors):
        z = 2.2 + k * 3.2
        if z + 1.0 > h:
            break
        _bm_add_bevel_box(bm, (w * 0.84, 0.06, 1.0), center=(0.0, -d * 0.5 - 0.01, z), bevel=0.01, segs=1, mat_idx=2)
    return _finish_mesh_obj(_check_name(name), bm, mats, col, location=(center[0], center[1], 0.0),
                            rotation_euler=(0.0, 0.0, math.atan2(-center[0], center[1])), smooth=False)


def _terrain_height_fn(tg_mod):
    if tg_mod is None:
        return lambda x, y: 0.0
    nx, ny = tg_mod["nx"], tg_mod["ny"]
    x0, x1 = tg_mod["x_range"]
    y0, y1 = tg_mod["y_range"]
    Z = tg_mod["Z"]

    def h(x, y):
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return 0.0
        fx = (x - x0) / max(1e-9, x1 - x0) * (nx - 1)
        fy = (y - y0) / max(1e-9, y1 - y0) * (ny - 1)
        i0, j0 = min(nx - 2, int(fx)), min(ny - 2, int(fy))
        tx, ty = fx - i0, fy - j0
        z = (Z[j0][i0] * (1 - tx) * (1 - ty) + Z[j0][i0 + 1] * tx * (1 - ty) + Z[j0 + 1][i0] * (1 - tx) * ty + Z[j0 + 1][i0 + 1] * tx * ty)
        return max(0.0, z)
    return h


def _point_seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


# =============================================================================
# Lighting & sky
# =============================================================================

def _apply_sky(scene, sky_top, sky_bot, report):
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World_AutoSet")
        scene.world = world
    world.color = sky_bot[:3]
    scene.display.shading.background_color = sky_bot[:3]
    nt = world.node_tree if getattr(world, "use_nodes", False) or world.node_tree else None
    if nt is None:
        report["sky"] = "world has no node tree -> only world.color set"
        return
    mix = next((n for n in nt.nodes if n.type == "MIX_SHADER"), None)
    bg_cam = None
    if mix is not None:
        for ln in nt.links:
            if ln.to_node == mix and ln.to_socket == mix.inputs[2] and ln.from_node.type == "BACKGROUND":
                bg_cam = ln.from_node
    if bg_cam is None:
        bgs = [n for n in nt.nodes if n.type == "BACKGROUND"]
        if len(bgs) != 1:
            report["sky"] = f"unexpected world graph ({len(bgs)} background nodes, no camera mix) -> only world.color set"
            return
        bg_cam = bgs[0]
        report["sky_warning"] = "single Background node: sky gradient also feeds ambient light"
    for old in ("WM_Sky_TexCo", "WM_Sky_Sep", "WM_Sky_Ramp"):
        o = nt.nodes.get(old)
        if o is not None:
            nt.nodes.remove(o)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.name = "WM_Sky_TexCo"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.name = "WM_Sky_Sep"
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.name = "WM_Sky_Ramp"
    els = ramp.color_ramp.elements
    els[0].position = 0.0
    els[0].color = tuple(sky_bot[:3]) + (1.0,)
    els[1].position = 0.38
    els[1].color = tuple(sky_top[:3]) + (1.0,)
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg_cam.inputs["Color"])
    report["sky"] = "camera-ray gradient (world direction Z) bottom->top; ambient fill untouched"


def apply_estimated_lighting(scene, light, report, max_tint=0.15):
    key = scene.objects.get("主柔光_Key") or bpy.data.objects.get("主柔光_Key")
    if key is None or key.type != "LIGHT":
        raise RuntimeError("apply_estimated_lighting: '主柔光_Key' sun not found — call bk.setup_soft_ao_scene() first or pass apply_lighting=False")
    az = math.radians(float(light.get("sun_azimuth_deg", 210.0)))
    el = math.radians(float(np_clip(light.get("sun_elevation_deg", 45.0), 8.0, 80.0)))
    s = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).normalized()
    if "wm_orig_rot" not in key:
        key["wm_orig_rot"] = list(key.rotation_euler)
        key["wm_orig_color"] = list(key.data.color)
    key.rotation_mode = "XYZ"
    key.rotation_euler = s.to_track_quat("Z", "Y").to_euler("XYZ")
    conf = float(light.get("confidence", 0.5))
    blend = min(max_tint, max_tint * max(0.3, min(1.0, conf)))
    kc = kelvin_to_linear_rgb(float(light.get("key_kelvin", 6500.0)))
    base = (1.0, 1.0, 1.0)
    col = tuple(base[i] * (1.0 - blend) + kc[i] * blend for i in range(3))
    energy_before = float(key.data.energy)
    key.data.color = col
    report["lighting"] = {
        "key": key.name, "sun_dir_world": [round(x, 4) for x in s], "azimuth_deg": round(math.degrees(az), 2),
        "elevation_deg": round(math.degrees(el), 2), "kelvin": float(light.get("key_kelvin", 6500.0)),
        "tint_blend": round(blend, 3), "key_color": [round(x, 4) for x in col],
        "energy_unchanged": abs(float(key.data.energy) - energy_before) < 1e-9,
    }


def np_clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


def apply_camera_from_bundle(cam_obj, shot):
    cam = shot["camera"]
    M = Matrix([list(r) for r in cam["matrix_world_3x3"]])
    cam_obj.location = Vector(cam["location"])
    cam_obj.rotation_mode = "XYZ"
    cam_obj.rotation_euler = M.to_euler("XYZ")
    cam_obj.data.lens = float(cam.get("lens_mm", 35.0))
    cam_obj.data.sensor_width = float(cam.get("sensor_width_mm", 36.0))
    return cam_obj


# =============================================================================
# Main entry
# =============================================================================

def build_auto_set(bundle_or_path, shot_key=None, zone_offset=(0.0, 0.0, 0.0), collection_name="场景环境",
                   with_terrain=True, with_layout=True, apply_lighting=True, scene=None, hero_clear_xy=None,
                   with_backdrop=True, hero_clear_margin=0.6):
    """Build the automatic colored 3D set for one shot. Returns a summary dict (objects, polys, colors, skips)."""
    scene = scene or bpy.context.scene
    bundle = _load_bundle(bundle_or_path)
    shot = _pick_shot(bundle, shot_key)
    key = str(shot.get("shot_key", "S01"))
    rng = random.Random(zlib.crc32(f"wm_autoset_{key}".encode("utf-8")))
    pal = shot.get("palette") or bundle.get("palette_global") or {}
    planes = shot.get("env_planes") or {}
    light = shot.get("light_estimate") or {}
    terrain = shot.get("terrain_grid") or {}
    layout = shot.get("auto_layout") or {}
    scene_type = light.get("scene_type", "day")
    cam = shot.get("camera") or {"lens_mm": 35.0}
    hfov = 2.0 * math.atan(18.0 / float(cam.get("lens_mm", 35.0)))
    report = {"shot_key": key, "skipped": [], "objects": [], "warnings": []}

    col = bk.ensure_collection(collection_name)
    root = bpy.data.objects.new(_check_name(f"自动场景根_{key}"), None)
    root.empty_display_type = "PLAIN_AXES"
    root.location = Vector(zone_offset)
    bk.link_exclusively(root, col)
    before = set(bpy.data.objects.keys())
    mats = _Mats(f"自动景_{key}")

    # ---------------- palette-derived colors ----------------
    g_dom = _zone(pal, "ground")
    g_acc = _zone(pal, "ground", "accent")
    mid_d = _zone(pal, "mid_wall")
    mid_a = _zone(pal, "mid_wall", "accent")
    up_d = _zone(pal, "upper_wall")
    veg_d = _foliage(_zone(pal, "vegetation", default=(0.20, 0.28, 0.16, 1.0)))
    veg_a = _foliage(_zone(pal, "vegetation", "accent", default=(0.30, 0.34, 0.22, 1.0)))
    sky_top = tuple(light.get("sky_top_rgba") or _zone(pal, "sky"))
    sky_bot = tuple(light.get("sky_bottom_rgba") or _zone(pal, "sky"))
    sky_top, sky_bot = safe_env_rgba(sky_top), safe_env_rgba(sky_bot)
    if scene_type == "day" and _sat(sky_top) < 0.12:
        # Hazy/overcast near-neutral sky: give the zenith a gentle daylight-blue so the backdrop is not a flat grey card.
        sky_top = safe_env_rgba(_mix(_scale(sky_top, 0.92), bk.PALETTE["SKY_DAYLIGHT"], 0.40))
        report["sky_zenith_tint"] = "neutral day sky -> zenith mixed 40% toward SKY_DAYLIGHT"
    elif max(abs(sky_top[i] - sky_bot[i]) for i in range(3)) < 0.03:
        sky_top = safe_env_rgba(_scale(sky_top, 0.86))
        report["sky_zenith_tint"] = "flat sky -> zenith darkened 14%"

    used = []
    c_main = _distinct(mid_d, used); used.append(c_main)
    c_upper = _distinct(up_d, used); used.append(c_upper)
    c_trim = _distinct(_mix(_scale(mid_a, 1.0), (0.80, 0.78, 0.74), 0.55), used); used.append(c_trim)
    c_trim2 = _distinct(_scale(c_trim, 0.86), used); used.append(c_trim2)
    c_plinth = _distinct(_mix(_scale(c_main, 0.55), g_acc, 0.35), used); used.append(c_plinth)
    c_pil = _distinct(_mix(c_main, c_trim, 0.5), used); used.append(c_pil)
    c_glass = _distinct(_mix(sky_bot, (0.09, 0.11, 0.14), 0.62), used); used.append(c_glass)
    wall_colors = {
        "main": mats.get("墙体主色", c_main), "upper": mats.get("墙体上层色", c_upper), "trim": mats.get("腰线色", c_trim),
        "trim2": mats.get("檐口色", c_trim2), "plinth": mats.get("踢脚色", c_plinth), "pilaster": mats.get("壁柱色", c_pil),
        "glass": mats.get("窗玻璃色", c_glass, roughness=0.2), "frame": mats.get("窗框色", _scale(c_trim, 1.05)),
    }

    # ---------------- footprint ----------------
    backdrop = float(planes.get("backdrop_distance_m") or 25.0)
    walls = list(planes.get("walls") or [])
    heroes = [list(h[:3]) for h in (shot.get("hero_footprints") or [])]
    for h in hero_clear_xy or []:
        heroes.append([float(h[0]), float(h[1]), float(h[2]) if len(h) > 2 else 0.6])
    report["hero_clear"] = heroes
    fp = planes.get("ground_footprint_xy")
    far = min(70.0, max(14.0, backdrop * 1.15))
    half_w = max(10.0, far * math.tan(min(1.3, hfov * 0.5 + 0.35)))
    gx0, gx1, gy0, gy1 = -half_w, half_w, -8.0, far + 6.0
    if fp:
        gx0, gx1 = min(gx0, fp[0][0] - 4.0), max(gx1, fp[1][0] + 4.0)
        gy1 = max(gy1, fp[1][1] + 6.0)

    # ---------------- ground ----------------
    gm = [mats.get("地面主色", g_dom), mats.get("地面变化色", _distinct(_scale(g_dom, 0.88), [safe_env_rgba(g_dom)])),
          mats.get("地面点缀色", _distinct(_mix(g_acc, g_dom, 0.45), [safe_env_rgba(g_dom)]))]
    cell = 1.5 if (gx1 - gx0) * (gy1 - gy0) < 3000 else 2.5
    ground = _grid_ground(f"地面_主地坪_{key}", gx0, gx1, gy0, gy1, cell, gm, col, rng)
    report["ground"] = {"x": [round(gx0, 2), round(gx1, 2)], "y": [round(gy0, 2), round(gy1, 2)], "cell": cell, "polys": len(ground.data.polygons)}

    # ---------------- terrain ----------------
    tg_mod = None
    terrain_built = False
    if with_terrain and terrain.get("is_uneven") and terrain.get("vertices"):
        nx, ny = int(terrain["nx"]), int(terrain["ny"])
        V = [list(v) for v in terrain["vertices"]]
        Z = [[0.0] * nx for _ in range(ny)]
        flattened = 0
        for j in range(ny):
            for i in range(nx):
                v = V[j * nx + i]
                z = max(0.0, float(v[2]))
                w_all = 1.0
                for hx, hy, hr in heroes:
                    dd = math.hypot(v[0] - hx, v[1] - hy)
                    clear_r = hr + hero_clear_margin
                    w_all *= max(0.0, min(1.0, (dd - clear_r) / 1.0))
                if w_all < 1.0:
                    flattened += 1
                Z[j][i] = z * w_all
        tg_mod = {"nx": nx, "ny": ny, "x_range": terrain["x_range"], "y_range": terrain["y_range"], "Z": Z}
        lay_map = {"low": 0, "mid": 1, "high": 2}
        lay = [lay_map.get(s, 0) for s in terrain.get("layer", ["low"] * (nx * ny))]
        bm = bmesh.new()
        bv = []
        for j in range(ny):
            for i in range(nx):
                v = V[j * nx + i]
                z = Z[j][i]
                bv.append(bm.verts.new((float(v[0]), float(v[1]), z if z >= TERRAIN_SINK else -TERRAIN_SINK)))
        for f in terrain["faces"]:
            try:
                face = bm.faces.new((bv[f[0]], bv[f[1]], bv[f[2]]))
            except ValueError as e:
                report["warnings"].append(f"terrain face {f} skipped: {e}")
                continue
            face.material_index = max(lay[f[0]], lay[f[1]], lay[f[2]])
        tmats = [gm[0],  # low layer == ground main material -> seamless blend into the flat ground
                 mats.get("地形中层色", _scale(_mix(veg_d, g_dom, 0.55), 1.05), veg=True),
                 mats.get("地形高层色", _scale(_mix(g_dom, _scale(up_d, 0.6), 0.30), 0.82))]
        tobj = _finish_mesh_obj(_check_name(f"地面_地形网格_{key}"), bm, tmats, col, smooth=False)
        terrain_built = True
        report["terrain"] = {"tris": len(tobj.data.polygons), "flattened_vertices_near_heroes": flattened}

    # ---------------- slopes (only when terrain mesh not built) ----------------
    for s in planes.get("slopes") or []:
        if terrain_built:
            report["skipped"].append({"what": f"slope {s.get('index')}", "reason": "covered by terrain mesh"})
            continue
        cs = s.get("corners_world") or []
        if len(cs) != 4:
            continue
        nw = s["normal_world"]
        dw = float(s["d_world"])

        def zf(x, y):
            return max(0.0, -(nw[0] * x + nw[1] * y + dw) / nw[2])

        bm = bmesh.new()
        top = [bm.verts.new((c[0], c[1], zf(c[0], c[1]) + 0.004)) for c in cs]
        bot = [bm.verts.new((c[0], c[1], 0.0)) for c in cs]
        bm.faces.new(top)
        bm.faces.new(list(reversed(bot)))
        for k in range(4):
            k2 = (k + 1) % 4
            bm.faces.new((bot[k], bot[k2], top[k2], top[k]))
        _finish_mesh_obj(_check_name(f"地面_坡道_{key}_{s.get('index', 0)}"), bm, [gm[2]], col, smooth=False)

    # ---------------- walls ----------------
    walls_built = []
    wall_items_xy = [tuple(it["location"][:2]) for it in (layout.get("items") or []) if with_layout and it.get("builder") in ("add_window_prop", "add_door_prop")]
    for wl in walls[:3]:
        dist = float(wl.get("distance_m", 0.0))
        if dist < 1.5:
            report["skipped"].append({"what": f"wall {wl.get('index')}", "reason": f"too close to camera ({dist:.2f} m)"})
            continue
        nx_, ny_ = wl["normal_world"][0], wl["normal_world"][1]
        pL, pR = list(wl["p_left_xy"]), list(wl["p_right_xy"])
        push = 0.0
        for hx, hy, hr in heroes:
            dseg = _point_seg_dist((hx, hy), pL, pR)
            if dseg < hr + 0.35:
                push = max(push, hr + 0.35 - dseg)
        if push > 0:
            pL = [pL[0] - nx_ * push, pL[1] - ny_ * push]
            pR = [pR[0] - nx_ * push, pR[1] - ny_ * push]
            report["warnings"].append(f"wall {wl.get('index')} pushed back {push:.2f} m to clear hero footprint")
        H = max(3.2, min(12.0, float(wl.get("z_max_m", 3.0)) + 0.4))
        objs, info = build_layered_wall(f"{key}_W{wl.get('index', 0)}", pL, pR, (nx_, ny_), H, wall_colors, col, extend=1.2,
                                        avoid_xy=wall_items_xy)
        info["distance_m"] = dist + push
        walls_built.append(info)
    report["walls"] = walls_built

    # ---------------- backdrop ----------------
    if with_backdrop:
        D = max(10.0, min(60.0, backdrop * 1.6)) if scene_type != "indoor" else max(4.0, min(12.0, backdrop))
        if scene_type == "indoor" and not walls_built:
            W_room = 2.0 * D * math.tan(hfov * 0.5) + 4.0
            build_layered_wall(f"{key}_后墙", (-W_room * 0.5, D), (W_room * 0.5, D), (0.0, -1.0), 3.4, wall_colors, col, extend=0.4)
            for sx in (-1.0, 1.0):
                build_layered_wall(f"{key}_侧墙{'左' if sx < 0 else '右'}", (sx * W_room * 0.5, -1.0), (sx * W_room * 0.5, D - 0.3),
                                   (-sx, 0.0), 3.4, wall_colors, col, extend=0.2, windows=(sx > 0))
            report["backdrop"] = {"type": "indoor_room", "distance_m": round(D, 2), "width_m": round(W_room, 2)}
        elif scene_type != "indoor":
            veg_area = float(((pal.get("vegetation") or {}).get("area_frac")) or 0.0)
            wall_area = float(((pal.get("mid_wall") or {}).get("area_frac")) or 0.0) + float(((pal.get("upper_wall") or {}).get("area_frac")) or 0.0)
            # V12.5: palette "wall" bands are just image bands (a dark treeline counts too), so a skyline of
            # buildings is only built on real evidence: MoGe wall planes or YOLO-World urban objects.
            lay_items = (layout.get("items") or []) if with_layout else []
            urban_builders = {"add_window_prop", "add_door_prop", "add_street_lamp_prop", "add_pillar_prop",
                              "add_car_prop", "add_bus_prop"}
            n_urban = sum(1 for it in lay_items if it.get("builder") in urban_builders)
            n_veg = sum(1 for it in lay_items if it.get("builder") == "add_layered_tree_prop")
            if not walls_built and n_urban == 0:
                urban = 0.0
                print(f"[previs_autoset] {key}: backdrop = nature (no MoGe walls, no urban layout objects) -> no skyline")
            else:
                urban = max(0.15, min(1.0, (wall_area + 0.05 * n_urban + 0.10 * len(walls_built))
                                      / max(1e-3, wall_area + 0.05 * n_urban + 0.10 * len(walls_built)
                                            + 2.5 * veg_area + 0.05 * n_veg)))
            ang_half = hfov * 0.5 + math.radians(22.0)
            ang_half_t = hfov * 0.5 + math.radians(6.0)
            wall_far = max([w_["distance_m"] for w_ in walls_built], default=0.0)
            D = max(D, wall_far + 6.0)
            haze_k = 0.30
            # hills (far, hazy)
            n_h = 6
            hill_cols = [mats.get(f"远山色{k}", _mix(_mix(veg_d if k % 2 == 0 else veg_a, up_d, 0.30), sky_bot, haze_k + 0.06 * k), veg=True) for k in range(3)]
            for k in range(n_h):
                a = -ang_half + 2.0 * ang_half * (k + 0.5) / n_h + (rng.random() - 0.5) * 0.12
                dist = D * (1.9 + 0.5 * rng.random())
                cxy = (math.sin(a) * dist, math.cos(a) * dist)
                _hill(f"远景_山丘_{key}_{k}", cxy, dist * (0.30 + 0.12 * rng.random()), dist * (0.07 + 0.06 * rng.random()), hill_cols[k % 3], col, seed=k + 11)
            # skyline blocks
            n_b = int(round(4 + 10 * urban)) if urban > 0.0 else 0
            bcols = [_mix(c_main, sky_bot, haze_k * 0.6), _mix(c_upper, sky_bot, haze_k * 0.5), _mix(_scale(mid_a, 1.1), sky_bot, haze_k * 0.6),
                     _mix(c_trim, sky_bot, haze_k * 0.4)]
            roof = mats.get("远楼屋顶色", _mix(_scale(c_plinth, 0.9), sky_bot, 0.3))
            winb = mats.get("远楼窗带色", _mix(c_glass, sky_bot, 0.25))
            for k in range(n_b):
                a = -ang_half + 2.0 * ang_half * (k + rng.random()) / n_b
                dist = D * (1.0 + 0.35 * rng.random())
                sc = dist / 25.0
                w_ = (4.0 + 5.0 * rng.random()) * sc
                h_ = (5.0 + 16.0 * rng.random() * urban) * sc
                body = mats.get(f"远楼色{k % 4}", bcols[k % 4])
                _skyline_block(f"远景_楼群_{key}_{k}", (math.sin(a) * dist, math.cos(a) * dist), w_, 5.0 * sc, h_, [body, roof, winb], col, rng)
            # tree clumps (mid-far ring)
            n_t = int(round(3 + 9 * (1.0 - urban)))
            styles = ("broadleaf", "pine", "coastal_bush", "broadleaf")
            for k in range(n_t):
                a = -ang_half_t + 2.0 * ang_half_t * (k + rng.random()) / n_t
                dist = max(8.0, wall_far + 3.5, D * 0.62) * (1.0 + 0.30 * rng.random())
                x, y = math.sin(a) * dist, math.cos(a) * dist
                if any(math.hypot(x - hx, y - hy) < hr + 3.0 for hx, hy, hr in heroes):
                    continue
                st = styles[k % 4]
                fol = safe_env_rgba(_mix(veg_d if k % 2 else veg_a, sky_bot, 0.06), veg=True)
                pp.add_layered_tree_prop(name=_check_name(f"远景_树丛_{key}_{k}"), style=st, height=(2.2 if st == "coastal_bush" else 4.5 + 4.0 * rng.random()),
                                         location=(x, y, 0.0), yaw=rng.random() * 6.28, seed=k + 3, trunk_rgba=safe_env_rgba((0.30, 0.23, 0.18, 1.0)),
                                         foliage_rgba=fol, collection_name=collection_name)
            report["backdrop"] = {"type": "outdoor_ring", "distance_m": round(D, 2), "hills": n_h, "blocks": n_b, "tree_clumps": n_t, "urban_score": round(urban, 3)}

    # ---------------- auto layout props ----------------
    placed = []
    th = _terrain_height_fn(tg_mod)
    car_cols = [(0.52, 0.55, 0.58, 1.0), (0.16, 0.19, 0.25, 1.0), (0.42, 0.36, 0.30, 1.0), (0.66, 0.66, 0.64, 1.0), (0.30, 0.16, 0.14, 1.0)]
    if with_layout:
        for idx, it in enumerate(layout.get("items") or [], 1):
            b = it.get("builder")
            x, y = float(it["location"][0]), float(it["location"][1])
            fr = float(it.get("footprint_radius_m", 0.6))
            nm = _check_name(f"{it.get('name_cn', '物件')}_自动{idx:02d}_{key}")
            why = None
            if y < 1.5:
                why = f"too close to camera (y={y:.2f})"
            wall_mounted = b in ("add_window_prop", "add_door_prop")
            for hx, hy, hr in heroes:
                if why is None and math.hypot(x - hx, y - hy) < hr + fr + hero_clear_margin * 0.5:
                    why = f"inside hero clear zone ({math.hypot(x - hx, y - hy):.2f} m)"
            for (px, py, pr_, pn, pwm) in placed:
                if why is None and pwm == wall_mounted and math.hypot(x - px, y - py) < fr + pr_ - 0.1:
                    why = f"overlaps {pn}"
            if why is None and b == "add_door_prop":
                if not walls_built:
                    why = "door needs a wall plane (none built)"
            if why:
                report["skipped"].append({"what": nm, "reason": why})
                continue
            base_z = 0.0
            if tg_mod is not None:
                samples = [th(x + fr * math.cos(a), y + fr * math.sin(a)) for a in (0.0, 1.57, 3.14, 4.71)] + [th(x, y)]
                base_z = max(samples)
                if base_z < TERRAIN_SINK:
                    base_z = 0.0
            loc = (x, y, base_z)
            yaw = float(it.get("yaw", 0.0))
            st = it.get("style")
            if b == "add_car_prop":
                pp.add_car_prop(name=nm, style=st or "sedan", location=loc, yaw=yaw, scale=float(it.get("scale", 1.0)),
                                body_rgba=safe_env_rgba(car_cols[idx % len(car_cols)]), collection_name=collection_name)
            elif b == "add_motorcycle_prop":
                pp.add_motorcycle_prop(name=nm, location=loc, yaw=yaw, collection_name=collection_name)
            elif b == "add_layered_tree_prop":
                fol = safe_env_rgba(veg_d if idx % 2 else veg_a, veg=True)
                pp.add_layered_tree_prop(name=nm, style=st or "broadleaf", height=float(it.get("height", 4.5)), location=loc, yaw=rng.random() * 6.28,
                                         seed=idx, trunk_rgba=safe_env_rgba((0.34, 0.25, 0.19, 1.0)), foliage_rgba=fol, collection_name=collection_name)
            elif b == "add_chair_prop":
                pp.add_chair_prop(name=nm, style=st or "dining", location=loc, yaw=yaw, collection_name=collection_name)
            elif b == "add_table_prop":
                pp.add_table_prop(name=nm, style=st or "rect", size_xyz=tuple(it.get("size_xyz", (1.2, 0.7, 0.75))), location=loc, yaw=yaw, collection_name=collection_name)
            elif b == "add_window_prop":
                add_window_prop(name=nm, location=(x, y, 0.0), yaw=yaw, width=float(it.get("width", 1.2)), height=float(it.get("height", 1.3)),
                                sill_z=float(it.get("sill_z", 0.9)), glass_rgba=c_glass, frame_rgba=_scale(c_trim, 1.05), collection_name=collection_name)
            elif b == "add_door_prop":
                # snap onto the nearest built wall front line
                best = None
                for wl in walls[:3]:
                    d_ = _point_seg_dist((x, y), wl["p_left_xy"], wl["p_right_xy"])
                    if best is None or d_ < best[0]:
                        best = (d_, wl)
                wl = best[1]
                nwx, nwy = wl["normal_world"][0], wl["normal_world"][1]
                dist_w = float(wl["distance_m"])
                s_ = x * nwx + y * nwy + dist_w
                dx_, dy_ = x - s_ * nwx, y - s_ * nwy
                add_door_prop(name=nm, location=(dx_, dy_, 0.0), yaw=math.atan2(nwx, -nwy), width=float(it.get("width", 1.0)),
                              height=float(it.get("height", 2.15)), collection_name=collection_name)
            elif b in EXTRA_BUILDERS:
                fn = EXTRA_BUILDERS[b]
                kw = {"name": nm, "location": loc, "yaw": yaw, "collection_name": collection_name}
                for k_ in ("height", "radius", "width", "length", "style", "scale"):
                    if k_ in it and k_ in fn.__code__.co_varnames:
                        kw[k_] = it[k_]
                if b == "add_potted_plant_prop":
                    kw["foliage_rgba"] = veg_d
                fn(**kw)
            else:
                report["skipped"].append({"what": nm, "reason": f"unknown builder {b}"})
                continue
            placed.append((x, y, fr, nm, wall_mounted))
    report["layout_placed"] = [p[3] for p in placed]

    # ---------------- parent everything new under the zone root ----------------
    new_objs = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before and n != root.name]
    for o in new_objs:
        if o.parent is None:
            o.parent = root
    bpy.context.view_layer.update()

    # ---------------- lighting & sky ----------------
    _apply_sky(scene, sky_top, sky_bot, report)
    if apply_lighting:
        apply_estimated_lighting(scene, light, report)

    # ---------------- summary + self-check (floor & color card) ----------------
    meshes = [o for o in new_objs if o.type == "MESH"]
    min_z_nonground = min((min((o.matrix_world @ v.co).z for v in o.data.vertices) for o in meshes if not o.name.startswith("地面")), default=0.0)
    colors = set()
    bad = []
    for o in meshes:
        m0 = o.active_material or (o.data.materials[0] if o.data.materials else None)
        if m0 is None:
            continue
        c = tuple(round(float(x), 2) for x in m0.diffuse_color[:3])
        if not o.name.startswith("地面"):
            colors.add(c)
        for m in o.data.materials:
            r, g, b_ = m.diffuse_color[:3]
            if _sat((r, g, b_)) > 0.72 and max(r, g, b_) > 0.45 and not (r >= 0.45 and g >= 0.12) and not (b_ >= 0.25 and g >= 0.15):
                bad.append(m.name)
    report.update({
        "n_objects": len(new_objs), "n_meshes": len(meshes),
        "polys_total": sum(len(o.data.polygons) for o in meshes),
        "polys_non_ground": sum(len(o.data.polygons) for o in meshes if not o.name.startswith("地面")),
        "distinct_env_colors_non_ground": len(colors),
        "min_z_non_ground": round(min_z_nonground - float(zone_offset[2]), 5),
        "color_card_violations": bad,
        "scene_type": scene_type,
        "sources": {"planes": planes.get("source"), "palette_keys": sorted(pal.keys())},
    })
    report["objects"] = [o.name for o in new_objs]
    if bad:
        raise RuntimeError(f"previs_autoset: color card violation(s) {bad}")
    if min_z_nonground - float(zone_offset[2]) < -1e-4:
        raise RuntimeError(f"previs_autoset: non-ground object below Z=0 ({min_z_nonground:.4f})")
    print(f"[previs_autoset] {key}: {report['n_meshes']} meshes, {report['polys_total']} polys "
          f"({report['polys_non_ground']} non-ground), {report['distinct_env_colors_non_ground']} env colors, "
          f"walls={len(walls_built)}, terrain={'yes' if terrain_built else 'no'}, layout={len(placed)} placed / "
          f"{len(report['skipped'])} skipped, min_z={report['min_z_non_ground']}", flush=True)
    return report
