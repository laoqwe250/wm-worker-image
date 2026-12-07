"""
audit_blend_redlines.py
Automated Blender 5-Red-Line Preflight Auditor for White-Model Delivery (.blend).

Usage (inside Blender headless):
  blender -b <model.blend> -y -P audit_blend_redlines.py [-- --json-out <report.json> --strict]

Audits all 5 Studio Rejection Red Lines across frames frame_start..frame_end:
  1. Red Line #1 (1穿模):
     - Full 3D BVHTree mesh interpenetration (char-vs-env, char-vs-char, self non-adjacent) at 0.5mm precision;
     - Distal-shaft BVHTree check on connected limb joints (`上臂 <-> 躯干`, `前臂 <-> 上臂`, `手掌 <-> 前臂`, `大腿 <-> 骨盆`, `小腿 <-> 大腿`)
       so arms crossing through a character's own chest/back or folding inside upper arms are ALWAYS caught!
     - Ground floor penetration (`min_z < -0.005m`).
  2. Red Line #2 (2胳膊分离): Presence of shoulder/elbow/wrist/knee bridge spheres + zero bone head/tail separation across all frames.
  3. Red Line #3 (3镜头不到位): BLENDER_WORKBENCH engine, Standard view transform, active camera & multi-shot marker integrity.
  4. Red Line #4 (4站位错误): Multi-character root XY collapse check (dist >= 0.24m).
  5. Red Line #5 (5胸贴眼睛纯白色 + 身前道具明黄色):
     - All *胸口面片* & *眼睛面片* materials MUST be pure white (no blue/green/yellow/tinted colors!).
     - All front interactive props (*水杯* / *茶杯* / *手机* / *手持* / *身前* / *cup* / *phone*) MUST be yellow/warm-yellow!
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
import sys
import time
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree


FRONT_PROP_KEYWORDS = ("水杯", "茶杯", "咖啡杯", "品鉴杯", "酒杯", "饮料", "手机", "手持", "身前", "面包", "衣物", "柠檬", "prop_", "cup", "mug", "phone", "pretzel")
GROUND_PREFIXES = ("地面", "地板", "地砖", "地板缝", "马路", "草地", "ground", "floor")

# Connected joint pairs where ONLY the shared ball-joint cap (within trim_dist of bone head) may touch;
# any intersection on the remaining distal shaft (e.g. upper arm slicing through torso!) is flagged!
SHAFT_TRIM_PAIRS = {
    frozenset({"躯干", "上臂.L"}): ("上臂.L", 0.088),
    frozenset({"躯干", "上臂.R"}): ("上臂.R", 0.088),
    frozenset({"上臂.L", "前臂.L"}): ("前臂.L", 0.070),
    frozenset({"上臂.R", "前臂.R"}): ("前臂.R", 0.070),
    frozenset({"前臂.L", "手掌.L"}): ("手掌.L", 0.048),
    frozenset({"前臂.R", "手掌.R"}): ("手掌.R", 0.048),
    frozenset({"骨盆", "大腿.L"}): ("大腿.L", 0.088),
    frozenset({"骨盆", "大腿.R"}): ("大腿.R", 0.088),
    frozenset({"大腿.L", "小腿.L"}): ("小腿.L", 0.084),
    frozenset({"大腿.R", "小腿.R"}): ("小腿.R", 0.084),
}


def classify_prop_fast_steps(
    hist: list[tuple[int, tuple[float, float, float], str | None, float | None, bool]],
    teleport_thresh_m: float = 0.35,
    max_arc_speed_m: float = 0.90,
    max_grip_drift_m: float = 0.045,
    min_neighbor_speed_m: float = 0.14,
    max_speed_ratio: float = 2.5,
    min_arc_cos: float = 0.35,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """V12.15 Pure-physics discriminator between TRUE prop teleport (`if f < F: ... else: ...` /
    single-frame snap / hand-swap jump) and genuine continuous fast hand-held swing (e.g. aerial
    sword slash / whip arc at 24fps).

    Each item in `hist` is `(frame, (x, y, z), holder_hand_name_or_None, grip_radius_m_or_None, is_cut)`.
    A fast step `(i-1 -> i)` with `spd > teleport_thresh_m` is accepted as a physical arc swing ONLY if:
      1. `spd <= max_arc_speed_m` (hard ceiling 90 cm/f — cross-stage jumps always rejected);
      2. Both `i-1` and `i` are rigidly held (gap <= 6mm) by the EXACT SAME ball hand (`holder_name`);
      3. Grip offset radius drift `|r[i] - r[i-1]| <= max_grip_drift_m` (4.5 cm — rejects sliding/snapping onto hand);
      4. At least one contiguous same-shot 3-frame triple `(i-2, i-1, i)` or `(i-1, i, i+1)` shares
         the SAME rigid hand across all 3 frames, has both neighbor steps `>= min_neighbor_speed_m`
         (14 cm/f — rejects `0 -> 45cm -> 0` isolated jumps!), speed ratio `<= max_speed_ratio` (2.5x),
         and smooth curve cosine `dot(u1, u2) >= min_arc_cos` (0.35, turning angle <= ~69.5 deg/f).

    Returns `(teleports, valid_arc_swings)` as lists of `(frame, speed_cm)`.
    """
    def _dist(a, b):
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _triple_smooth(ia: int, ib: int, ic: int) -> bool:
        if ia < 0 or ic >= len(hist):
            return False
        fa, pa, ha, ra, _ = hist[ia]
        fb, pb, hb, rb, cb = hist[ib]
        fc, pc, hc, rc, cc = hist[ic]
        if fb != fa + 1 or fc != fb + 1 or cb or cc:
            return False
        if not ha or ha != hb or hb != hc:
            return False
        if ra is None or rb is None or rc is None:
            return False
        if abs(rb - ra) > max_grip_drift_m or abs(rc - rb) > max_grip_drift_m:
            return False
        v1 = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        v2 = (pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2])
        s1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
        s2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
        if s1 < min_neighbor_speed_m or s2 < min_neighbor_speed_m:
            return False
        if max(s1, s2) / max(min(s1, s2), 1e-6) > max_speed_ratio:
            return False
        cos_ang = (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (s1 * s2)
        return cos_ang >= min_arc_cos

    teleports: list[tuple[int, float]] = []
    arc_swings: list[tuple[int, float]] = []
    for i in range(1, len(hist)):
        f0, p0, h0, r0, _ = hist[i - 1]
        f1, p1, h1, r1, c1 = hist[i]
        if c1 or f1 != f0 + 1:
            continue
        spd = _dist(p0, p1)
        if spd <= teleport_thresh_m:
            continue
        spd_cm = round(spd * 100.0, 1)
        is_arc = (
            spd <= max_arc_speed_m
            and bool(h0)
            and h0 == h1
            and r0 is not None
            and r1 is not None
            and abs(r1 - r0) <= max_grip_drift_m
            and (_triple_smooth(i - 2, i - 1, i) or _triple_smooth(i - 1, i, i + 1))
        )
        if is_arc:
            arc_swings.append((f1, spd_cm))
        else:
            teleports.append((f1, spd_cm))
    return teleports, arc_swings


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="", help="Optional path to write JSON audit report")
    ap.add_argument("--step", type=int, default=1, help="Frame step (default 1 = audit every single frame)")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if any red-line violation is found")
    ap.add_argument("--contacts-json", default="", help="Optional JSON spec verifying physical hand/target surface contact gap (cm)")
    ap.add_argument("--allow-legacy-rig", action="store_true", help="Skip V4 feet/waist/neck/IK rig requirement for legacy .blend files")
    ap.add_argument("--freeze-limit", type=int, default=0, help="Max consecutive frozen frames allowed for an in-frame character (0 = tier default: G1=36, G2/G3/G4=22)")
    ap.add_argument("--frame-range", default="", help="Optional 'F0:F1' sub-range for 10x faster single-shot auditing (e.g. '382:465')")
    ap.add_argument("--tier", default="G4", help="Optional complexity tier G1|G2|G3|G4 (adjusts freeze limit for slow G1 scenes without relaxing redlines)")
    return ap.parse_args(argv)


def _sha256_file(path):
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def compress_ranges(flist):
    if not flist:
        return ""
    ranges = []
    s = p = flist[0]
    for x in flist[1:]:
        if x == p + 1:
            p = x
        else:
            ranges.append(f"{s}" if s == p else f"{s}-{p}")
            s = p = x
    ranges.append(f"{s}" if s == p else f"{s}-{p}")
    return ",".join(ranges)


def build_strict_adjacent_pairs():
    """Only true fixed/ball-socket bridge pairs; NEVER exempt `躯干 <-> 上臂` or `上臂 <-> 前臂`!"""
    adj = {
        frozenset({"骨盆", "躯干"}),
        frozenset({"骨盆", "腰"}), frozenset({"腰", "躯干"}),
        frozenset({"骨盆", "髋球.L"}), frozenset({"骨盆", "髋球.R"}),
        frozenset({"腰", "髋球.L"}), frozenset({"腰", "髋球.R"}),
        frozenset({"躯干", "髋球.L"}), frozenset({"躯干", "髋球.R"}),
        frozenset({"髋球.L", "大腿.L"}), frozenset({"髋球.R", "大腿.R"}),
        frozenset({"躯干", "颈部"}), frozenset({"颈部", "头"}), frozenset({"躯干", "头"}),
        frozenset({"躯干", "胸口面片"}), frozenset({"腰", "胸口面片"}),
        frozenset({"头", "眼睛面片"}), frozenset({"头", "帽檐"}), frozenset({"眼睛面片", "帽檐"}),
        frozenset({"躯干", "肩球.L"}), frozenset({"躯干", "肩球.R"}),
        frozenset({"颈部", "肩球.L"}), frozenset({"颈部", "肩球.R"}),
        frozenset({"头", "肩球.L"}), frozenset({"头", "肩球.R"}),
        frozenset({"眼睛面片", "肩球.L"}), frozenset({"眼睛面片", "肩球.R"}),
        frozenset({"肩球.L", "上臂.L"}), frozenset({"肩球.R", "上臂.R"}),
        frozenset({"上臂.L", "肘球.L"}), frozenset({"上臂.R", "肘球.R"}),
        frozenset({"肘球.L", "前臂.L"}), frozenset({"肘球.R", "前臂.R"}),
        frozenset({"前臂.L", "腕球.L"}), frozenset({"前臂.R", "腕球.R"}),
        frozenset({"腕球.L", "手掌.L"}), frozenset({"腕球.R", "手掌.R"}),
        frozenset({"大腿.L", "膝球.L"}), frozenset({"大腿.R", "膝球.R"}),
        frozenset({"膝球.L", "小腿.L"}), frozenset({"膝球.R", "小腿.R"}),
        frozenset({"小腿.L", "踝球.L"}), frozenset({"小腿.R", "踝球.R"}),
        frozenset({"踝球.L", "脚.L"}), frozenset({"踝球.R", "脚.R"}),
        frozenset({"小腿.L", "脚.L"}), frozenset({"小腿.R", "脚.R"}),
    }
    for side in ("L", "R"):
        adj.update({
            frozenset({f"手掌.{side}", f"拇指1.{side}"}),
            frozenset({f"腕球.{side}", f"拇指1.{side}"}),
            frozenset({f"前臂.{side}", f"拇指1.{side}"}),
            frozenset({f"拇指1.{side}", f"拇指2.{side}"}),
            frozenset({f"拇指1.{side}", f"食指1.{side}"}),
        })
        fns = ["食指", "中指", "无名指", "小指"]
        for i, fn in enumerate(fns):
            adj.add(frozenset({f"手掌.{side}", f"{fn}1.{side}"}))
            adj.add(frozenset({f"{fn}1.{side}", f"{fn}2.{side}"}))
            if i + 1 < len(fns):
                adj.add(frozenset({f"{fn}1.{side}", f"{fns[i + 1]}1.{side}"}))
                adj.add(frozenset({f"{fn}2.{side}", f"{fns[i + 1]}2.{side}"}))
    # V6.0 Volumetric Clothed Garment Blocks (suit/coat/skirt/cloak) naturally wrap torso/pelvis/thighs
    for gpart in ("外套", "大衣", "裙摆", "披风"):
        for basep in ("骨盆", "腰", "躯干", "胸口面片", "髋球.L", "髋球.R", "肩球.L", "肩球.R", "大腿.L", "大腿.R", "膝球.L", "膝球.R"):
            adj.add(frozenset({gpart, basep}))
        if gpart in ("外套", "大衣", "披风"):
            for armp in ("上臂.L", "上臂.R", "颈部"):
                adj.add(frozenset({gpart, armp}))
    # V12.5 hairstyle (`发型`) / headwear (`头饰`) shells wrap the head and may brush neck, upper back & shoulder caps
    for hpart in ("发型", "头饰"):
        for basep in ("头", "眼睛面片", "颈部", "帽檐", "躯干", "肩球.L", "肩球.R", "披风", "外套", "大衣"):
            adj.add(frozenset({hpart, basep}))
    adj.add(frozenset({"发型", "头饰"}))
    return adj


def _find_empty_collections(scene):
    empty = []

    def _has_content(col):
        if len(col.objects) > 0:
            return True
        return any(_has_content(ch) for ch in col.children)

    def _walk(col):
        for ch in col.children:
            if not _has_content(ch):
                empty.append(ch.name)
            else:
                _walk(ch)

    _walk(scene.collection)
    return empty


def run_audit(step=1, contacts_spec=None, allow_legacy_rig=False, freeze_limit=0, frame_range=None, tier="G4"):
    t_start = time.time()
    scene = bpy.context.scene
    t_code = str(tier or "G4").upper()[:2]
    eff_freeze_limit = int(freeze_limit) if int(freeze_limit) > 0 else (36 if t_code == "G1" else 22)
    f_lo = int(frame_range[0]) if frame_range is not None else int(scene.frame_start)
    f_hi = int(frame_range[1]) if frame_range is not None else int(scene.frame_end)
    f_lo = max(int(scene.frame_start), f_lo)
    f_hi = min(int(scene.frame_end), f_hi)
    errors = []
    warnings = []

    if scene.render.engine not in ("BLENDER_WORKBENCH", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        errors.append(f"[红线3-渲染器] 必须使用 BLENDER_EEVEE（V6.0 柔光AO）或 BLENDER_WORKBENCH，当前为 {scene.render.engine}")
    if max(int(scene.render.resolution_x), int(scene.render.resolution_y)) < 1920:
        errors.append(
            f"[交付规范-分辨率低于1080p] 工程渲染分辨率为 {scene.render.resolution_x}x{scene.render.resolution_y}，规范要求不低于 1080p（如 1920x1080）！"
        )
    if scene.view_settings.view_transform != "Standard":
        warnings.append(f"[红线3-色彩变换] 建议使用 Standard，当前为 {scene.view_settings.view_transform}")
    cam_objs = [o for o in bpy.data.objects if o.type == "CAMERA"]
    if not cam_objs or (scene.camera is None and not any(m.camera for m in scene.timeline_markers)):
        errors.append("[红线3-镜头] 场景缺少有效摄像机！")

    # Guard 0 (V4.0): Zero Empty Collections Blocker (Fixes Delivery QA #10!)
    empty_cols = _find_empty_collections(scene)
    if empty_cols:
        errors.append(f"[工程整洁-空集合未删] 场景残留空集合 {empty_cols}，请在保存前调用 bk.purge_empty_collections() 清理！")

    # Guard A: Indoor / Enclosed Architectural Flat-Render Blocker
    # V6.0 allows BLENDER_EEVEE Soft-AO lighting (checked for >=1 light) OR Workbench studio.sl!
    sh = scene.display.shading
    bg = tuple(float(c) for c in sh.background_color[:3])
    is_outdoor_sky = (bg[2] > bg[0] + 0.12 and bg[2] > 0.35) or (min(bg) > 0.72)
    if scene.render.engine == "BLENDER_WORKBENCH":
        if not is_outdoor_sky:
            if sh.studio_light == "paint.sl" or (not sh.show_cavity):
                errors.append(
                    f"[红线3-室内光照发平] 室内/封闭场景严禁使用平涂 paint.sl 或完全关闭 Cavity（当前 light={sh.studio_light}, "
                    f"cavity={sh.show_cavity}/{sh.cavity_ridge_factor:.2f}）！请使用 setup_soft_ao_scene() 或 setup_workbench_scene(..., style='indoor_clean')！"
                )
    else:
        lights = [o for o in bpy.data.objects if o.type == "LIGHT" and not o.hide_render]
        if not lights:
            errors.append("[红线3-柔光照明缺失] EEVEE 柔光模式缺少有效灯光对象，请使用 bk.setup_soft_ao_scene() 初始化三点柔光与 AO！")

    # Only treat humanoid armatures (containing '躯干' bone) as character rigs; exclude VFX ribbon armatures!
    arm_objs = [
        o for o in bpy.data.objects
        if o.type == "ARMATURE" and not o.hide_render and ("躯干" in o.pose.bones)
    ]
    char_map = {}
    for ao in arm_objs:
        prefix = ao.name[:-3] if ao.name.endswith("_骨架") else ao.name
        char_map[prefix] = ao

    for prefix, ao in char_map.items():
        # Guard #2b (V11.8): Full body-part completeness check (blocks missing/deleted/hidden limbs, head, hands, feet, markers!)
        has_single_mesh = any(
            o.type == "MESH" and o.parent == ao and len(o.vertex_groups) >= 5 and len(o.data.polygons) >= 100
            for o in bpy.data.objects
        )
        if not has_single_mesh:
            req_body_parts = (
                "头", "躯干", "骨盆", "胸口面片", "眼睛面片",
                "上臂.L", "上臂.R", "前臂.L", "前臂.R",
                "大腿.L", "大腿.R", "小腿.L", "小腿.R",
            )
            if not allow_legacy_rig:
                req_body_parts = req_body_parts + ("脚.L", "脚.R")
            if ("手掌.L" in ao.pose.bones) and ("手掌.R" in ao.pose.bones):
                req_body_parts = req_body_parts + ("手掌.L", "手掌.R")
            for bp in req_body_parts:
                bo = bpy.data.objects.get(f"{prefix}_{bp}")
                if bo is None or bo.type != "MESH" or not bo.data or len(bo.data.polygons) == 0:
                    errors.append(f"[红线2-肢体缺失] 角色 '{prefix}' 缺少必需身体部件网格 '{prefix}_{bp}'！")
                elif bo.hide_render and not (bo.animation_data and bo.animation_data.action):
                    errors.append(f"[红线2-肢体隐藏] 角色 '{prefix}' 部件 '{prefix}_{bp}' 被静态隐藏 (hide_render=True)！")
        for req_part in ("肩球.L", "肩球.R", "肘球.L", "肘球.R", "膝球.L", "膝球.R"):
            if f"{prefix}_{req_part}" not in bpy.data.objects:
                errors.append(f"[红线2-防胳膊分离] 角色 '{prefix}' 缺少防脱节关节球 '{prefix}_{req_part}'")
        has_palm = ("手掌.L" in ao.pose.bones) and ("手掌.R" in ao.pose.bones)
        if not has_palm:
            warnings.append(f"[手部规范] 角色 '{prefix}' 未启用五指手部 (with_hands=True)")
        else:
            for wp in ("腕球.L", "腕球.R"):
                if f"{prefix}_{wp}" not in bpy.data.objects:
                    errors.append(f"[红线2-防手腕分离] 角色 '{prefix}' 缺少腕球 '{prefix}_{wp}'")
        if not allow_legacy_rig:
            for req_bone in ("腰", "颈", "脚.L", "脚.R", "CTRL_手_IK.L", "CTRL_手_IK.R"):
                if req_bone not in ao.pose.bones:
                    errors.append(f"[工程规范-V4骨架缺失] 角色 '{prefix}' 缺少必需骨骼/控件 '{req_bone}'（需含脚部、多段脊柱腰/颈与实时 IK 控制器）")
            for side in ("L", "R"):
                pb_f = ao.pose.bones.get(f"前臂.{side}")
                if pb_f is None or not any(c.type == "IK" for c in pb_f.constraints):
                    errors.append(f"[工程规范-缺少IK约束] 角色 '{prefix}' 前臂.{side} 缺少实时 Blender IK 约束！")

    def _classify_char_color(r, g, b):
        """Strict Studio Character Color Card: ONLY Red, Blue, Green, Yellow, Purple allowed!"""
        mx, mn = max(r, g, b), min(r, g, b)
        sat = (mx - mn) / max(1e-5, mx)
        if sat < 0.32:
            return None  # Grey / beige / white / desaturated forbidden for character bodies!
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

    def _classify_env_color(r, g, b):
        """V8.1 Rich Natural Environment Palette:
        Allows rich natural architectural & landscape colors (warm beige/sandstone, wood browns,
        warm cream/amber windows, coastal blue/teal water & sky, natural muted foliage greens,
        terracotta/ochre storefronts, neutral greys & whites) so sets are NEVER monochrome B&W!
        Only rejects neon/hyper-saturated primary colors that collide identically with vivid characters."""
        mx, mn = max(r, g, b), min(r, g, b)
        sat = (mx - mn) / max(1e-5, mx)
        # Allow any natural/architectural color (low-to-medium saturation, or warm wood/amber/stone/foliage/water)
        if sat <= 0.72 or mx <= 0.45:
            return "ENV_NATURAL"
        # Allow bright warm architectural/sky/window glows & warm wood/amber/terracotta accents
        if r >= 0.45 and g >= 0.12:
            return "ENV_WARM"
        # Allow natural deep coastal/sky blues
        if b >= 0.25 and g >= 0.15:
            return "ENV_COOL"
        return None

    def _has_anim_or_parent_anim(o):
        cur = o
        while cur is not None:
            if (cur.animation_data and (cur.animation_data.action or cur.animation_data.drivers)) or len(cur.constraints) > 0:
                return True
            cur = cur.parent
        return False

    # Include meshes currently visible OR animated (e.g. hide_render toggled mid-shot such as passing vehicles!)
    # Per-frame loop dynamically respects `o.hide_render` at every frame so temporarily hidden objects are
    # never audited while invisible, AND never silently skipped once they appear mid-video!
    mesh_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and ((not o.hide_render) or _has_anim_or_parent_anim(o))
    ]
    # Also ensure every character mesh belonging to active armatures is tracked cleanly.
    seen_char_color_err = set()
    seen_env_color_err = set()
    for o in mesh_objs:
        nl = o.name.lower()
        mat = o.active_material or (o.data.materials[0] if o.data and o.data.materials else None)
        if mat is None:
            continue
        r, g, b = float(mat.diffuse_color[0]), float(mat.diffuse_color[1]), float(mat.diffuse_color[2])
        actor_pref = next((p for p in char_map if o.name.startswith(p + "_")), None)
        is_vfx_mesh = any(c.name == "特效占位" for c in o.users_collection)
        if ("胸口面片" in o.name) or ("眼睛面片" in o.name):
            if min(r, g, b) < 0.80 or (max(r, g, b) - min(r, g, b)) > 0.08:
                errors.append(
                    f"[红线5-胸贴眼睛必须纯白] '{o.name}' 颜色违规 RGB=({r:.3f},{g:.3f},{b:.3f})，严禁用蓝绿黄等杂色！"
                )
        elif actor_pref is not None:
            if _classify_char_color(r, g, b) is None and (actor_pref, mat.name) not in seen_char_color_err:
                seen_char_color_err.add((actor_pref, mat.name))
                errors.append(
                    f"[红线5-角色配色违规] 角色 '{actor_pref}' (材质 '{mat.name}') RGB=({r:.3f},{g:.3f},{b:.3f}) 不在色卡五色（红/蓝/绿/黄/紫）内！禁止给群演或主角使用灰/棕/米/青色。"
                )
        elif any(kw in nl for kw in FRONT_PROP_KEYWORDS):
            if not (r >= 0.60 and g >= 0.20 and b <= 0.20 and r > b * 3.0):
                errors.append(
                    f"[红线5-身前道具必须黄色] '{o.name}' 颜色违规 RGB=({r:.3f},{g:.3f},{b:.3f})，水杯/手机等身前道具必须使用黄色 PROP_FRONT_YELLOW！"
                )
        elif not is_vfx_mesh:
            if _classify_env_color(r, g, b) is None and mat.name not in seen_env_color_err:
                seen_env_color_err.add(mat.name)
                errors.append(
                    f"[红线5-环境配色违规] 静态环境/植物/窗面 '{o.name}' (材质 '{mat.name}') RGB=({r:.3f},{g:.3f},{b:.3f}) 不在环境色卡（灰/白/棕/橙/粉）内！严禁深绿植物（易混绿角色）或奶油黄窗户。"
                )

    adj_pairs = build_strict_adjacent_pairs()

    def char_of(name):
        for p in char_map:
            if name.startswith(p + "_"):
                return p, name[len(p) + 1 :]
        return "ENV", name

    # Guard B (V2.6): 3-Layer Set-Density & Material-Stratification Blocker!
    # Prevents shipping a lazy bare-box shell or monochrome flat wall room with zero architectural layers.
    env_all_meshes = [o for o in mesh_objs if char_of(o.name)[0] == "ENV" and o.data]
    env_polys = sum(len(o.data.polygons) for o in env_all_meshes)
    non_ground_env = [
        o for o in env_all_meshes
        if not any(c.name == "特效占位" for c in o.users_collection)
        and not o.name.lower().startswith(tuple(x.lower() for x in GROUND_PREFIXES))
    ]
    non_ground_polys = sum(len(o.data.polygons) for o in non_ground_env)
    env_mat_colors = set()
    for eo in non_ground_env:
        m = eo.active_material or (eo.data.materials[0] if eo.data and eo.data.materials else None)
        if m is not None:
            env_mat_colors.add(tuple(round(float(c), 2) for c in m.diffuse_color[:3]))
    if env_polys < 260:
        errors.append(
            f"[场景完整度-过于简陋] 静态场景环境总面数仅 {env_polys} 面（<260），禁止用极少数光秃方盒子敷衍场景！"
            "请使用 previs_arch.py（三层建筑：凹凸岩壁/砖墙 + 管线线缆灯具 + 满载书架/沙袋/箱桶设备）或 previs_terrain.py 完整构建三维场景。"
        )
    if len(char_map) >= 4 and (non_ground_polys < 420 or len(env_mat_colors) < 4):
        errors.append(
            f"[场景完整度-多人复杂背景不足] 多人场景（{len(char_map)}名角色）非地面建筑面数={non_ground_polys}（需>=420）且材质分层={len(env_mat_colors)}（需>=4），"
            "禁止用简陋灰盒子走廊敷衍复杂公共/门厅/街景背景！请按前景框景+中景门柱护栏+远景拱廊灯球三景深精装（调用 previs_arch.rusticated_pier/iron_railing/potted_palm_bush）。"
        )
    if (not is_outdoor_sky) and len(env_mat_colors) < 3:
        errors.append(
            f"[场景完整度-材质分层不足] 室内封闭场景非地面环境仅有 {len(env_mat_colors)} 种色彩分层（<3），"
            "缺乏墙体/深灰结构/木器/光源/明黄交互道具的影视级三层层次！"
        )

    local_geo = {}
    for o in mesh_objs:
        vs = [v.co.copy() for v in o.data.vertices]
        if vs:
            c = sum(vs, Vector((0.0, 0.0, 0.0))) / len(vs)
            ivs = [v - (v - c).normalized() * 0.0006 if (v - c).length > 0.003 else v for v in vs]
        else:
            ivs = []
        polys = [tuple(p.vertices) for p in o.data.polygons]
        bb = [Vector(pt) for pt in o.bound_box]
        local_geo[o.name] = (ivs, polys, bb, vs)

    def get_aabb(o):
        mw = o.matrix_world
        pts = [mw @ p for p in local_geo[o.name][2]]
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        zs = [p.z for p in pts]
        return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))

    def aabb_hit(a, b):
        return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2] or a[5] < b[4] or b[5] < a[4])

    def build_bvh(o):
        mw = o.matrix_world
        ivs, polys, _, _ = local_geo[o.name]
        return BVHTree.FromPolygons([mw @ v for v in ivs], polys, all_triangles=False)

    def build_shaft_bvh(arm_obj, limb_obj, bone_name, trim_dist):
        pb = arm_obj.pose.bones.get(bone_name)
        if pb is None:
            return None
        p_head = arm_obj.matrix_world @ pb.head
        p_tail = arm_obj.matrix_world @ pb.tail
        axis = p_tail - p_head
        if axis.length <= trim_dist + 0.015:
            return None
        u = axis.normalized()
        mw = limb_obj.matrix_world
        ivs, polys, _, _ = local_geo[limb_obj.name]
        wvs = []
        for v in ivs:
            wv = mw @ v
            proj = (wv - p_head).dot(u)
            if proj < trim_dist:
                wv = wv + u * (trim_dist - proj)
            wvs.append(wv)
        return BVHTree.FromPolygons(wvs, polys, all_triangles=False)

    def is_vfx_obj(o):
        return any(c.name == "特效占位" for c in o.users_collection)

    env_objs = [
        o for o in mesh_objs
        if char_of(o.name)[0] == "ENV"
        and not is_vfx_obj(o)
        and not o.name.lower().startswith(tuple(x.lower() for x in GROUND_PREFIXES))
    ]
    char_objs = [o for o in mesh_objs if char_of(o.name)[0] != "ENV"]

    env_animated = {o.name: _has_anim_or_parent_anim(o) for o in env_objs}
    env_aabbs = {o.name: get_aabb(o) for o in env_objs if not env_animated[o.name]}
    env_bvhs = {o.name: build_bvh(o) for o in env_objs if not env_animated[o.name]}
    dyn_env_objs = [o for o in env_objs if env_animated[o.name]]

    clip_hits = defaultdict(list)
    floor_pen = defaultdict(list)
    detach_frames = defaultdict(list)
    xy_collapse = defaultdict(list)
    cam_occlude = defaultdict(list)
    hero_sight_runs = defaultdict(list)
    cur_sight_consec = 0
    cur_sight_blocker = ""
    cam_locs_xy = []
    # V2.8 Per-Shot Quantitative Motion & Framing Diagnostics (exposes treadmill flat-hfrac & missing heroes!)
    shot_diag = defaultdict(lambda: {"frames": 0, "hero_vis_frames": 0, "hfracs": []})

    def active_cam_for(frame):
        best = scene.camera
        best_f = -10**9
        for m in scene.timeline_markers:
            if m.camera is not None and m.frame <= frame and m.frame >= best_f:
                best = m.camera
                best_f = m.frame
        return best

    # Detect cut-start frames from timeline camera markers so smoothness check skips intentional shot cuts
    cut_frames = {int(scene.frame_start)}
    for m in scene.timeline_markers:
        if m.camera is not None:
            cut_frames.add(int(m.frame))
    traj_loc = {p: {"wL": [], "wR": [], "eL": [], "eR": []} for p in char_map}
    traj_root = {p: [] for p in char_map}
    traj_rot = {p: {"hL": [], "hR": [], "uL": [], "uR": []} for p in char_map}
    traj_head_fwd = {p: [] for p in char_map}
    traj_vis = {p: [] for p in char_map}
    # V12.6 Guard K: Automatic floating/telekinetic handheld-prop detector (groups parent-child multi-part props!)
    _PROP_TOKENS = (
        "PROP_", "手持", "茶碗", "茶杯", "咖啡杯", "水杯", "酒杯", "杯", "碗", "瓶", "罐",
        "脆饼", "卷饼", "面包", "食物", "热狗", "汉堡", "手机", "话筒", "伞", "包", "鞋",
        "刀", "剑", "枪", "棒", "书", "信", "纸", "笔", "盒", "袋",
        "cup", "bowl", "mug", "bottle", "pretzel", "food", "drink", "phone", "bag", "knife", "sword",
    )
    _PROP_SKIP_TOKENS = ("轮滑", "滑板", "摩托", "汽车", "单车", "自行车", "skate", "car", "moto", "bike", "vehicle", "chair", "table", "door", "window", "curtain", "wall", "floor", "ground", "tree", "lamp", "poster", "sign", "shelf", "rack", "counter", "sink")

    def _is_yellow_prop_mat(obj) -> bool:
        for sl in obj.material_slots:
            mt = sl.material
            if not mt:
                continue
            if any(k in mt.name.upper() for k in ("PROP_FRONT_YELLOW", "YELLOW_PROP")):
                return True
            col = None
            if mt.use_nodes and mt.node_tree:
                for nd in mt.node_tree.nodes:
                    if nd.type == "BSDF_PRINCIPLED":
                        col = nd.inputs["Base Color"].default_value
                        break
            if col is None:
                col = mt.diffuse_color
            if col[0] > 0.68 and col[1] > 0.45 and col[2] < 0.12:
                return True
        return False

    def _prop_group_root(o):
        cur = o
        while cur.parent is not None and cur.parent.type != "ARMATURE":
            cur = cur.parent
        return cur

    all_char_prefixes = sorted(char_map.keys(), key=len, reverse=True)
    hand_mesh_objs = [o for o in mesh_objs if ("_手掌.L" in o.name or "_手掌.R" in o.name)]
    prop_groups: dict[str, list] = defaultdict(list)
    for mo in mesh_objs:
        if any(mo.name.startswith(ap + "_") for ap in all_char_prefixes):
            continue
        if mo.get("_wm_projectile") or mo.get("_wm_skip_float_audit"):
            continue
        nm_lo = mo.name.lower()
        if any(sk in nm_lo for sk in _PROP_SKIP_TOKENS):
            continue
        is_env_pref = mo.name.startswith("ENV_") and ("手持" not in mo.name) and ("PROP_" not in mo.name)
        if is_env_pref:
            continue
        by_name = any(tk.lower() in nm_lo for tk in _PROP_TOKENS)
        if not (by_name or _is_yellow_prop_mat(mo)):
            continue
        # Must be animated (itself or any ancestor up to non-armature root) or parented to armature
        rt = _prop_group_root(mo)
        rt_lo = rt.name.lower()
        if any(sk in rt_lo for sk in _PROP_SKIP_TOKENS):
            continue
        has_anim = bool((mo.animation_data and mo.animation_data.action) or (rt.animation_data and rt.animation_data.action) or (rt.parent and rt.parent.type == "ARMATURE"))
        if not has_anim:
            continue
        if rt.get("_wm_projectile") or rt.get("_wm_skip_float_audit") or mo.get("_wm_wall_mounted") or rt.get("_wm_wall_mounted"):
            continue
        prop_groups[rt.name].append(mo)
    prev_prop_center = {}
    prop_track_hist = defaultdict(list)  # gname -> [(f, (x,y,z), holder_name_or_None, grip_r_m_or_None, is_cut)]
    floating_prop_frames = defaultdict(list)
    static_floating_prop_frames = defaultdict(list)
    prop_teleport_frames = defaultdict(list)
    prop_fast_arc_swing_frames = defaultdict(list)
    # V4.0 Frozen-character static-span tracker & physical contact gap audit
    prev_pose_sig = {}
    frozen_consec = defaultdict(int)
    frozen_spans = defaultdict(list)
    contact_results = []
    contacts_by_frame = defaultdict(list)
    for ci, cspec in enumerate(contacts_spec or []):
        if not isinstance(cspec, dict):
            continue
        _fr = cspec.get("frames")
        if not isinstance(_fr, (list, tuple)) or len(_fr) < 2:
            warnings.append(f"contacts_spec[{ci}] missing valid 'frames' pair -> skipped")
            continue
        f0_c, f1_c = int(_fr[0]), int(_fr[1])
        for fc_i in range(f0_c, f1_c + 1):
            contacts_by_frame[fc_i].append((ci, cspec))
    contact_gaps = defaultdict(list)
    cup_tilt_errors = defaultdict(list)
    cup_height_low_errors = defaultdict(list)
    cup_height_high_errors = defaultdict(list)
    prop_flip_errors = defaultdict(list)
    self_clip_hits = defaultdict(list)
    prev_prop_axes = {}
    frame_seq = []

    # V5.3 Guard H pre-pass: detect single-mesh skinned characters and map polygons by body-part vertex groups!
    _SM_PART_MAP = {
        "base_1": "TORSO", "base2": "TORSO", "hand": "TORSO", "躯干": "TORSO", "胸": "TORSO", "腰": "TORSO", "骨骼.006": "TORSO",
        "tou": "HEAD", "头": "HEAD",
        "XIAOBI_L": "UARM_L", "上臂.L": "UARM_L", "DABI_L": "FARM_L", "前臂.L": "FARM_L",
        "XIAOBI_R": "UARM_R", "上臂.R": "UARM_R", "DABI_R": "FARM_R", "前臂.R": "FARM_R",
        "DATUI_L": "THIGH_L", "大腿.L": "THIGH_L", "XIAOTUI_L": "SHIN_L", "小腿.L": "SHIN_L",
        "DATUI_R": "THIGH_R", "大腿.R": "THIGH_R", "XIAOTUI_R": "SHIN_R", "小腿.R": "SHIN_R",
    }
    _SM_ADJ = {
        frozenset(("TORSO", "HEAD")),
        frozenset(("UARM_L", "FARM_L")), frozenset(("UARM_R", "FARM_R")),
        frozenset(("TORSO", "THIGH_L")), frozenset(("TORSO", "THIGH_R")),
        frozenset(("THIGH_L", "SHIN_L")), frozenset(("THIGH_R", "SHIN_R")),
    }
    single_mesh_parts = {}
    for mo in mesh_objs:
        if mo.parent and mo.parent.type == "ARMATURE" and len(mo.vertex_groups) >= 5:
            vgn = {vg.index: vg.name for vg in mo.vertex_groups}
            vp = {}
            for v in mo.data.vertices:
                bg, bw = None, 0.0
                for g in v.groups:
                    if g.weight > bw:
                        bw, bg = g.weight, g.group
                vp[v.index] = _SM_PART_MAP.get(vgn.get(bg, ""), "OTHER")
            pm = defaultdict(list)
            for p in mo.data.polygons:
                cnt = defaultdict(int)
                for vi in p.vertices:
                    cnt[vp[vi]] += 1
                pm[max(cnt.items(), key=lambda kv: kv[1])[0]].append(tuple(p.vertices))
            if "TORSO" in pm and ("FARM_L" in pm or "FARM_R" in pm):
                single_mesh_parts[mo.name] = (mo, dict(pm))

    # Pre-split character objects by actor prefix & pre-compute static self-pair lists (75x fewer Python loop iters!)
    char_objs_by_actor = defaultdict(list)
    for co in char_objs:
        char_objs_by_actor[char_of(co.name)[0]].append(co)

    self_check_pairs = {}
    for apref, clist in char_objs_by_actor.items():
        tagged = [(o, char_of(o.name)[1]) for o in clist]
        pairs_a = []
        for ii in range(len(tagged)):
            o1, p1 = tagged[ii]
            for jj in range(ii + 1, len(tagged)):
                o2, p2 = tagged[jj]
                pr = frozenset({p1, p2})
                if pr in adj_pairs:
                    continue
                if pr in SHAFT_TRIM_PAIRS:
                    bname, tr = SHAFT_TRIM_PAIRS[pr]
                    limb_o = o1 if p1 == bname else o2
                    other_o = o2 if p1 == bname else o1
                    pairs_a.append((limb_o, other_o, bname, tr))
                else:
                    pairs_a.append((o1, o2, None, 0.0))
        self_check_pairs[apref] = pairs_a

    env_sight_objs = [eo for eo in env_objs if not eo.name.startswith("前景")]

    arm_list = list(char_map.items())
    for f in range(f_lo, f_hi + 1, max(1, int(step))):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        frame_seq.append(f)

        for eo in dyn_env_objs:
            if eo.hide_render:
                env_aabbs.pop(eo.name, None)
                env_bvhs.pop(eo.name, None)
                continue
            env_aabbs[eo.name] = get_aabb(eo)
            env_bvhs[eo.name] = build_bvh(eo)
            # Dynamic prop/vehicle floor penetration check (catches skates/wheels buried below ground!)
            if env_aabbs[eo.name][4] < -0.014:
                mw_e = eo.matrix_world
                min_ze = min((mw_e @ v).z for v in local_geo[eo.name][3])
                if min_ze < -0.015:
                    floor_pen[eo.name].append((f, round(min_ze, 4)))

        # Pairwise dynamic prop-vs-prop interpenetration (skips parts sharing a parent vehicle assembly!)
        vis_dyn = [eo for eo in dyn_env_objs if not eo.hide_render and eo.name in env_aabbs]
        for di in range(len(vis_dyn)):
            e1 = vis_dyn[di]
            ab_d1 = env_aabbs[e1.name]
            for dj in range(di + 1, len(vis_dyn)):
                e2 = vis_dyn[dj]
                if e1.parent is not None and e1.parent == e2.parent:
                    continue
                if aabb_hit(ab_d1, env_aabbs[e2.name]) and env_bvhs[e1.name].overlap(env_bvhs[e2.name]):
                    n1, n2 = (e1.name, e2.name) if e1.name <= e2.name else (e2.name, e1.name)
                    clip_hits[(n1, n2)].append(f)

        # Guard C (V2.6): Active Camera Inside Wall / Near-Lens Sightline Occlusion Check!
        # Catches adjacent-room extrusions accidentally slicing across a perpendicular corridor!
        ac = active_cam_for(f)
        if ac is not None:
            cam_org = ac.matrix_world.translation.copy()
            cam_locs_xy.append((cam_org.x, cam_org.y))
            cam_fwd = (ac.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            for eo in env_objs:
                if eo.hide_render or eo.name not in env_aabbs:
                    continue
                ab_e = env_aabbs[eo.name]
                if (
                    ab_e[0] - 0.25 <= cam_org.x <= ab_e[1] + 0.25
                    and ab_e[2] - 0.25 <= cam_org.y <= ab_e[3] + 0.25
                    and ab_e[4] - 0.25 <= cam_org.z <= ab_e[5] + 0.25
                ):
                    hit_loc, _, _, hit_dist = env_bvhs[eo.name].ray_cast(cam_org, cam_fwd, 0.14)
                    if hit_loc is not None:
                        cam_occlude[eo.name].append(f)

            # V2.8 Per-Shot Hero Visibility & Screen-Height Range Diagnostics
            cur_shot_start = max((c for c in cut_frames if c <= f), default=int(scene.frame_start))
            sd = shot_diag[cur_shot_start]
            sd["frames"] += 1
            best_hf = 0.0
            for _, a_chk in arm_list:
                pb_h = a_chk.pose.bones.get("头")
                pb_hip = a_chk.pose.bones.get("髋")
                if not (pb_h and pb_hip):
                    continue
                top_w = a_chk.matrix_world @ pb_h.tail
                bot_w = a_chk.matrix_world @ Vector((0.0, 0.0, 0.0))
                ndc_top = world_to_camera_view(scene, ac, top_w)
                ndc_bot = world_to_camera_view(scene, ac, bot_w)
                if 0.0 <= ndc_top.x <= 1.0 and 0.0 <= ndc_top.y <= 1.0 and ndc_top.z > 0.35:
                    hf = abs(float(ndc_top.y - ndc_bot.y))
                    if hf > best_hf:
                        best_hf = hf
            if best_hf > 0.02:
                sd["hero_vis_frames"] += 1
                sd["hfracs"].append(best_hf)

            # Guard D (V2.8): Prolonged Indoor Camera-to-Hero Full Sightline Occlusion Blocker (>=5 frames)!
            # Catches dark-scene depth-order inversions (e.g. putting a back-wall bookshelf IN FRONT OF the runner!).
            if (not is_outdoor_sky) and step == 1:
                if f in cut_frames:
                    cur_sight_consec = 0
                    cur_sight_blocker = ""
                in_frame_cnt = 0
                full_blk_cnt = 0
                blk_name = ""
                for _, a_chk in arm_list:
                    pb_t = a_chk.pose.bones.get("躯干")
                    pb_h = a_chk.pose.bones.get("头")
                    if not (pb_t and pb_h):
                        continue
                    chest_w = a_chk.matrix_world @ ((pb_t.head + pb_t.tail) * 0.5)
                    head_w = a_chk.matrix_world @ pb_h.head.lerp(pb_h.tail, 0.526)
                    ndc = world_to_camera_view(scene, ac, chest_w)
                    if 0.12 <= ndc.x <= 0.88 and 0.12 <= ndc.y <= 0.88 and 0.45 < ndc.z < 14.0:
                        in_frame_cnt += 1
                        hit_c, hit_h = None, None
                        for pt_w, is_h in ((chest_w, False), (head_w, True)):
                            dv = pt_w - cam_org
                            dist = dv.length
                            if dist <= 0.55:
                                continue
                            u_dir = dv / dist
                            ray_end = cam_org + u_dir * (dist - 0.32)
                            ray_ab = (
                                min(cam_org.x, ray_end.x), max(cam_org.x, ray_end.x),
                                min(cam_org.y, ray_end.y), max(cam_org.y, ray_end.y),
                                min(cam_org.z, ray_end.z), max(cam_org.z, ray_end.z),
                            )
                            for eo in env_sight_objs:
                                if eo.hide_render or eo.name not in env_aabbs:
                                    continue
                                if not aabb_hit(ray_ab, env_aabbs[eo.name]):
                                    continue
                                loc_r, _, _, d_r = env_bvhs[eo.name].ray_cast(cam_org, u_dir, dist - 0.32)
                                if loc_r is not None and d_r > 0.14:
                                    if is_h:
                                        hit_h = eo.name
                                    else:
                                        hit_c = eo.name
                                    break
                        if hit_c and hit_h:
                            full_blk_cnt += 1
                            blk_name = hit_c
                if in_frame_cnt > 0 and full_blk_cnt == in_frame_cnt:
                    cur_sight_consec += 1
                    cur_sight_blocker = blk_name
                    if cur_sight_consec >= 5:
                        hero_sight_runs[cur_sight_blocker].append(f)
                else:
                    cur_sight_consec = 0
                    cur_sight_blocker = ""

        for idx_a, (p1, a1) in enumerate(arm_list):
            mw1 = a1.matrix_world
            traj_vis[p1].append(not bool(a1.hide_render))
            traj_root[p1].append(mw1.translation.copy())
            cam_d1 = (mw1.translation - ac.matrix_world.translation).length if ac else 2.0
            traj_loc[p1].setdefault("cam_dist", []).append(cam_d1)
            pb_hd1 = a1.pose.bones.get("头")
            if pb_hd1:
                # Relative world head offset from root catches `if visible:` boundary head/spine snaps!
                traj_loc[p1].setdefault("head_rel", []).append((mw1 @ pb_hd1.tail) - mw1.translation)
                _hf = (mw1.to_3x3() @ pb_hd1.matrix.to_3x3() @ Vector((0.0, -1.0, 0.0)))
                traj_head_fwd[p1].append(_hf.normalized() if _hf.length > 1e-6 else None)
            else:
                traj_head_fwd[p1].append(None)
            for side in ("L", "R"):
                pb_u = a1.pose.bones.get(f"上臂.{side}")
                pb_f = a1.pose.bones.get(f"前臂.{side}")
                pb_h = a1.pose.bones.get(f"手掌.{side}")
                if pb_u and pb_f:
                    if ((mw1 @ pb_f.head) - (mw1 @ pb_u.tail)).length > 0.025:
                        detach_frames[f"{p1}_肘.{side}"].append(f)
                    # Measure limb smoothness in root-local space so dynamic smooth flight/acrobatics are NOT misflagged!
                    traj_loc[p1][f"e{side}"].append(pb_u.tail.copy())
                    traj_loc[p1][f"w{side}"].append(pb_f.tail.copy())
                    traj_rot[p1][f"u{side}"].append(pb_u.rotation_euler.copy())
                if pb_f and pb_h:
                    if ((mw1 @ pb_h.head) - (mw1 @ pb_f.tail)).length > 0.025:
                        detach_frames[f"{p1}_腕.{side}"].append(f)
                    traj_rot[p1][f"h{side}"].append(pb_h.rotation_euler.copy())
            for p2, a2 in arm_list[idx_a + 1 :]:
                d_xy = (Vector((a1.location.x, a1.location.y)) - Vector((a2.location.x, a2.location.y))).length
                if d_xy < 0.24:
                    xy_collapse[(p1, p2)].append(f)

        caabbs = {o.name: get_aabb(o) for o in char_objs if not o.hide_render}
        cbvhs = {}
        shaft_bvhs = {}

        # Per-actor union AABB broadphase + active env pre-filter (eliminates 85% of distant pairwise checks!)
        actor_union_ab = {}
        all_char_ab = None
        for apref, clist in char_objs_by_actor.items():
            abs_c = [caabbs[o.name] for o in clist if o.name in caabbs]
            if not abs_c:
                continue
            uab = (
                min(a[0] for a in abs_c), max(a[1] for a in abs_c),
                min(a[2] for a in abs_c), max(a[3] for a in abs_c),
                min(a[4] for a in abs_c), max(a[5] for a in abs_c),
            )
            actor_union_ab[apref] = uab
            if all_char_ab is None:
                all_char_ab = uab
            else:
                all_char_ab = (
                    min(all_char_ab[0], uab[0]), max(all_char_ab[1], uab[1]),
                    min(all_char_ab[2], uab[2]), max(all_char_ab[3], uab[3]),
                    min(all_char_ab[4], uab[4]), max(all_char_ab[5], uab[5]),
                )
        active_env_objs = [
            eo for eo in env_objs
            if (not eo.hide_render) and (eo.name in env_aabbs)
            and all_char_ab is not None and aabb_hit(all_char_ab, env_aabbs[eo.name])
        ]
        close_actor_pairs = set()
        actor_keys = list(actor_union_ab.keys())
        for ai in range(len(actor_keys)):
            for aj in range(ai + 1, len(actor_keys)):
                if aabb_hit(actor_union_ab[actor_keys[ai]], actor_union_ab[actor_keys[aj]]):
                    close_actor_pairs.add(frozenset({actor_keys[ai], actor_keys[aj]}))

        def cbvh(o):
            if o.name not in cbvhs:
                cbvhs[o.name] = build_bvh(o)
            return cbvhs[o.name]

        def sbvh(prefix_name, limb_o, bname, tr):
            key = (limb_o.name, tr)
            if key not in shaft_bvhs:
                shaft_bvhs[key] = build_shaft_bvh(char_map[prefix_name], limb_o, bname, tr * char_map[prefix_name].scale.x)
            return shaft_bvhs[key]

        for o in char_objs:
            if o.name not in caabbs:
                continue
            if caabbs[o.name][4] < -0.004:
                mw = o.matrix_world
                min_z = min((mw @ v).z for v in local_geo[o.name][3])
                if min_z < -0.005:
                    floor_pen[o.name].append((f, round(min_z, 4)))

        if active_env_objs:
            for apref, clist in char_objs_by_actor.items():
                uab = actor_union_ab.get(apref)
                if uab is None:
                    continue
                near_env = [eo for eo in active_env_objs if aabb_hit(uab, env_aabbs[eo.name])]
                if not near_env:
                    continue
                for co in clist:
                    if co.name not in caabbs:
                        continue
                    ab1 = caabbs[co.name]
                    for eo in near_env:
                        if aabb_hit(ab1, env_aabbs[eo.name]) and cbvh(co).overlap(env_bvhs[eo.name]):
                            clip_hits[(co.name, eo.name)].append(f)

        # 1. Pre-filtered intra-actor self-clip checks (exact bit-for-bit, 0 string splits / 0 frozensets!)
        for apref, pairs_a in self_check_pairs.items():
            for o1, o2, bname, tr in pairs_a:
                if o1.name not in caabbs or o2.name not in caabbs:
                    continue
                if not aabb_hit(caabbs[o1.name], caabbs[o2.name]):
                    continue
                if bname is not None:
                    tb = sbvh(apref, o1, bname, tr)
                    if tb and tb.overlap(cbvh(o2)):
                        clip_hits[(o1.name, o2.name)].append(f)
                else:
                    if cbvh(o1).overlap(cbvh(o2)):
                        clip_hits[(o1.name, o2.name)].append(f)

        # 2. Exact inter-actor checks ONLY for actor pairs whose union AABBs actually overlap!
        for ap_pair in close_actor_pairs:
            c1, c2 = tuple(ap_pair)
            clist1 = char_objs_by_actor[c1]
            clist2 = char_objs_by_actor[c2]
            for o1 in clist1:
                if o1.name not in caabbs:
                    continue
                ab1 = caabbs[o1.name]
                for o2 in clist2:
                    if o2.name not in caabbs:
                        continue
                    if aabb_hit(ab1, caabbs[o2.name]) and cbvh(o1).overlap(cbvh(o2)):
                        n1, n2 = (o1.name, o2.name) if o1.name <= o2.name else (o2.name, o1.name)
                        clip_hits[(n1, n2)].append(f)

        # V4.0 Guard E: In-Frame Frozen-Character Static-Span Detector (Eliminates lifeless frozen actors!)
        if step == 1 and ac is not None:
            for p_nm, a_obj in arm_list:
                if f in cut_frames:
                    frozen_consec[p_nm] = 0
                    prev_pose_sig.pop(p_nm, None)
                mw_a = a_obj.matrix_world
                pb_t = a_obj.pose.bones.get("躯干")
                pb_hd = a_obj.pose.bones.get("头")
                if not (pb_t and pb_hd):
                    continue
                head_w = mw_a @ pb_hd.head.lerp(pb_hd.tail, 0.5)
                chest_w = mw_a @ ((pb_t.head + pb_t.tail) * 0.5)
                ndc_h = world_to_camera_view(scene, ac, head_w)
                ndc_c = world_to_camera_view(scene, ac, chest_w)
                vis_in = (
                    (0.03 <= ndc_h.x <= 0.97 and 0.03 <= ndc_h.y <= 0.97 and 0.30 < ndc_h.z < 12.0)
                    or (0.03 <= ndc_c.x <= 0.97 and 0.03 <= ndc_c.y <= 0.97 and 0.30 < ndc_c.z < 12.0)
                )
                if not vis_in:
                    frozen_consec[p_nm] = 0
                    prev_pose_sig.pop(p_nm, None)
                    continue
                pts_sig = [mw_a.translation.copy(), head_w, chest_w]
                for bn in ("手掌.L", "手掌.R", "前臂.L", "前臂.R", "腰"):
                    pb_s = a_obj.pose.bones.get(bn)
                    if pb_s:
                        pts_sig.append(mw_a @ pb_s.tail)
                rots_sig = []
                for bn in ("头", "颈", "躯干", "腰", "手掌.L", "手掌.R"):
                    pb_s = a_obj.pose.bones.get(bn)
                    if pb_s:
                        rots_sig.append(pb_s.matrix.to_quaternion())
                cur_sig = (pts_sig, rots_sig)
                if p_nm in prev_pose_sig:
                    p_pts, p_rots = prev_pose_sig[p_nm]
                    max_dp = max((a - b).length for a, b in zip(pts_sig, p_pts))
                    max_dr = max(
                        2.0 * abs(min(1.0, abs(q1.dot(q2))) - 1.0) ** 0.5
                        for q1, q2 in zip(rots_sig, p_rots)
                    ) if rots_sig else 0.0
                    if max_dp < 0.0018 and max_dr < 0.008:
                        frozen_consec[p_nm] += 1
                        if frozen_consec[p_nm] >= eff_freeze_limit:
                            frozen_spans[p_nm].append(f)
                    else:
                        frozen_consec[p_nm] = 0
                prev_pose_sig[p_nm] = cur_sig

        # V4.0 Guard F: Exact 3D Physical Contact-Proximity Measurement (eliminates hovering air-gap hands!)
        if f in contacts_by_frame:
            for ci, cspec in contacts_by_frame[f]:
                a_pref = str(cspec.get("actor") or cspec.get("src_actor") or "")
                t_pref = str(cspec.get("target_actor") or cspec.get("dst_actor") or "")
                _a_parts = cspec.get("parts") or ([cspec["part"]] if cspec.get("part") else [])
                _t_parts = cspec.get("target_parts") or ([cspec["target_part"]] if cspec.get("target_part") else [])
                if not a_pref or not t_pref or not _a_parts or not _t_parts:
                    continue
                a_objs = [bpy.data.objects.get(f"{a_pref}_{pt}") for pt in _a_parts]
                t_objs = [bpy.data.objects.get(f"{t_pref}_{pt}") for pt in _t_parts]
                a_objs = [o for o in a_objs if o is not None and o.name in local_geo]
                t_objs = [o for o in t_objs if o is not None and o.name in local_geo]
                min_dist_m = 999.0
                for ao_m in a_objs:
                    mw_ao = ao_m.matrix_world
                    wverts = [mw_ao @ v for v in local_geo[ao_m.name][3]]
                    for to_m in t_objs:
                        tbvh = cbvh(to_m)
                        for wv in wverts:
                            _, _, _, dist = tbvh.find_nearest(wv)
                            if dist is not None and dist < min_dist_m:
                                min_dist_m = dist
                contact_gaps[ci].append((f, round(min_dist_m * 100.0, 2)))

        # V5.1 Guard G + V12.9 Guard L: Drinking-Cup Tilt Direction & Anatomical Mouth-Rim Height Audit!
        # Flags: (1) cup tilted AWAY from drinker's head; (2) cup tilted >=12° sipping TOO LOW (chest/belly!)
        # or TOO HIGH (jammed above eye bar blocking eyes!). Now covers tea bowls (茶碗/碗/bowl) too!
        cup_objs_frame = [
            o for o in mesh_objs
            if any(k in o.name.lower() for k in ("水杯", "茶杯", "酒杯", "咖啡杯", "品鉴杯", "茶碗", "cup", "mug", "bowl"))
            and not o.name.startswith("ENV_")
        ]
        for co in cup_objs_frame:
            if co.hide_render:
                continue
            c_pos = co.matrix_world.translation
            c_up = (co.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            # Guard G: Only check tilt direction when tilted noticeably (>8 deg from vertical) near head (<32cm)
            if c_up.z < 0.990:
                nearest_head = None
                nearest_d = 0.32
                for p_nm, a_obj in char_map.items():
                    pb_hd = a_obj.pose.bones.get("头") or a_obj.pose.bones.get("tou")
                    if pb_hd is None:
                        continue
                    hw = a_obj.matrix_world @ (0.5 * (pb_hd.head + pb_hd.tail))
                    dd = (hw - c_pos).length
                    if dd < nearest_d:
                        nearest_d = dd
                        nearest_head = hw
                if nearest_head is not None:
                    to_mouth = (nearest_head - c_pos).normalized()
                    if c_up.dot(to_mouth) < -0.05:
                        cup_tilt_errors[co.name].append(f)
            # V12.9 Guard L: Anatomical Drinking Rim-to-Mouth Height Band Check (tilt >= 12°, animated cup/bowl!)
            if step == 1 and c_up.z < 0.978 and (co.animation_data and co.animation_data.action) and co.data.vertices:
                best_pair = None
                best_xy = 0.36
                for p_nm, a_obj in char_map.items():
                    pb_hd = a_obj.pose.bones.get("头") or a_obj.pose.bones.get("tou")
                    if pb_hd is None:
                        continue
                    sc_a = max(0.2, float(a_obj.scale.x))
                    hw = a_obj.matrix_world @ (0.5 * (pb_hd.head + pb_hd.tail))
                    dxy = math.hypot(hw.x - c_pos.x, hw.y - c_pos.y)
                    if dxy <= best_xy * sc_a and abs(hw.z - c_pos.z) <= 0.48 * sc_a:
                        best_xy = dxy / sc_a
                        best_pair = (p_nm, a_obj, hw, sc_a)
                if best_pair is not None:
                    p_nm, a_obj, hw, sc_a = best_pair
                    eye_obj = bpy.data.objects.get(f"{p_nm}_眼睛面片")
                    if eye_obj is not None and eye_obj.type == "MESH" and not eye_obj.hide_render:
                        ebb = [eye_obj.matrix_world @ Vector(c) for c in eye_obj.bound_box]
                        eye_z = sum(v.z for v in ebb) / 8.0
                    else:
                        eye_z = float(hw.z) + 0.015 * sc_a
                    mouth_z = eye_z - 0.068 * sc_a
                    # Measure cup rim vertices (top 20% in cup local +Z) and pick the rim vertex closest to face `hw`
                    lzs = [v.co.z for v in co.data.vertices]
                    lz_max = max(lzs); lz_min = min(lzs)
                    rim_thr = lz_max - 0.12 * max(0.01, lz_max - lz_min)
                    mw_c = co.matrix_world
                    rim_pts = [mw_c @ v.co for v in co.data.vertices if v.co.z >= rim_thr]
                    if rim_pts:
                        rim_near = min(rim_pts, key=lambda pt: (pt - hw).length)
                        rim_z = float(rim_near.z)
                        rim_ctr_z = sum(float(pt.z) for pt in rim_pts) / len(rim_pts)
                        if rim_z < mouth_z - 0.075 * sc_a:
                            cup_height_low_errors[co.name].append((f, round((mouth_z - rim_z) * 100.0, 1)))
                        elif rim_ctr_z > eye_z + 0.008 * sc_a or rim_z > eye_z + 0.002 * sc_a:
                            cup_height_high_errors[co.name].append((f, round((max(rim_ctr_z, rim_z) - eye_z) * 100.0, 1)))

        # V5.1 Guard G2: Animated Prop Anti-Flicker Audit (catches ±180° Euler wraparound spins on non-cut frames!)
        for po in mesh_objs:
            if po.parent and po.parent.type == "ARMATURE":
                continue
            if not (po.animation_data and po.animation_data.action):
                continue
            if po.hide_render:
                prev_prop_axes.pop(po.name, None)
                continue
            m3_p = po.matrix_world.to_3x3()
            ax_p = (m3_p @ Vector((1.0, 0.0, 0.0))).normalized()
            az_p = (m3_p @ Vector((0.0, 0.0, 1.0))).normalized()
            if po.name in prev_prop_axes and f not in cut_frames and step == 1:
                px_p, pz_p = prev_prop_axes[po.name]
                da_p = max(
                    math.degrees(math.acos(max(-1.0, min(1.0, ax_p.dot(px_p))))),
                    math.degrees(math.acos(max(-1.0, min(1.0, az_p.dot(pz_p))))),
                )
                if da_p > 35.0:
                    prop_flip_errors[po.name].append(f)
            prev_prop_axes[po.name] = (ax_p, az_p)

        # V12.8 Guard K1+K2: Zero-Floating-Prop / Anti-Telekinesis + Static Mid-Air Support Audit!
        # K1: Moving handheld/yellow prop (>2mm/f) MUST touch nearest visible ball hand within <= 5.5 mm (0.0055 m)!
        # K2: Stationary/slow handheld/yellow prop (<=2mm/f) MUST be EITHER held (<= 5.5 mm from hand) OR physically
        #     supported from below (<= 2.5 cm above floor z=0 or any non-self static/dynamic env surface)!
        if step == 1 and prop_groups and hand_mesh_objs:
            _HAND_GAP_LIM = 0.0060  # 6.0 mm tight lock (down from 15 mm in V12.6!)
            _SUPP_GAP_LIM = 0.025   # 2.5 cm downward support tolerance
            vis_hands = [ho for ho in hand_mesh_objs if not ho.hide_render]
            hand_bvh_frame = {}
            for gname, plist in prop_groups.items():
                vis_parts = [po for po in plist if not po.hide_render]
                if not vis_parts:
                    prev_prop_center.pop(gname, None)
                    continue
                plist_names = {po.name for po in plist}
                # Use bbox center average across visible parts of the prop group
                gc = Vector((0.0, 0.0, 0.0))
                for po in vis_parts:
                    bb_w = [po.matrix_world @ Vector(c) for c in po.bound_box]
                    gc += sum(bb_w, Vector((0.0, 0.0, 0.0))) / 8.0
                gc /= float(len(vis_parts))
                prev_gc = prev_prop_center.get(gname)
                prev_prop_center[gname] = gc.copy()
                spd_m = 0.0
                if prev_gc is None or f in cut_frames:
                    is_moving = False
                else:
                    spd_m = (gc - prev_gc).length
                    is_moving = spd_m > 0.002

                # Measure exact min surface-to-surface gap across all parts in prop group vs visible hands
                min_gap_m = 999.0
                best_holder_name = None
                best_holder_ctr = None
                all_pvs = []
                p_x0 = p_y0 = p_z0 = 1e9
                p_x1 = p_y1 = p_z1 = -1e9
                for po in vis_parts:
                    mw_p = po.matrix_world
                    pvs = [mw_p @ v.co for v in po.data.vertices]
                    pps = [tuple(poly.vertices) for poly in po.data.polygons]
                    if not pvs or not pps:
                        continue
                    all_pvs.extend(pvs)
                    pbvh = BVHTree.FromPolygons(pvs, pps)
                    p_ab = get_aabb(po)
                    p_x0, p_x1 = min(p_x0, p_ab[0]), max(p_x1, p_ab[1])
                    p_y0, p_y1 = min(p_y0, p_ab[2]), max(p_y1, p_ab[3])
                    p_z0, p_z1 = min(p_z0, p_ab[4]), max(p_z1, p_ab[5])
                    p_step = 1 if len(pvs) <= 400 else max(1, len(pvs) // 400)
                    for ho in vis_hands:
                        h_ab = caabbs.get(ho.name) or get_aabb(ho)
                        dx = max(0.0, p_ab[0] - h_ab[1], h_ab[0] - p_ab[1])
                        dy = max(0.0, p_ab[2] - h_ab[3], h_ab[2] - p_ab[3])
                        dz = max(0.0, p_ab[4] - h_ab[5], h_ab[4] - p_ab[5])
                        if (dx * dx + dy * dy + dz * dz) ** 0.5 >= min_gap_m:
                            continue
                        hb_pair = hand_bvh_frame.get(ho.name)
                        if hb_pair is None:
                            mw_h = ho.matrix_world
                            hvs = [mw_h @ v.co for v in ho.data.vertices]
                            hps = [tuple(poly.vertices) for poly in ho.data.polygons]
                            hb_pair = (BVHTree.FromPolygons(hvs, hps) if hps else None, hvs)
                            hand_bvh_frame[ho.name] = hb_pair
                        hbvh, hvs = hb_pair
                        if hbvh is None:
                            continue
                        h_gap = min_gap_m
                        if pbvh.overlap(hbvh):
                            h_gap = 0.0
                        else:
                            for hv in hvs:
                                _, _, _, d = pbvh.find_nearest(hv)
                                if d is not None and d < h_gap:
                                    h_gap = d
                            if h_gap > _HAND_GAP_LIM:
                                for pv in pvs[::p_step]:
                                    _, _, _, d = hbvh.find_nearest(pv)
                                    if d is not None and d < h_gap:
                                        h_gap = d
                        if h_gap < min_gap_m:
                            min_gap_m = h_gap
                            best_holder_name = ho.name
                            best_holder_ctr = Vector((
                                0.5 * (h_ab[0] + h_ab[1]),
                                0.5 * (h_ab[2] + h_ab[3]),
                                0.5 * (h_ab[4] + h_ab[5]),
                            ))
                        if min_gap_m <= _HAND_GAP_LIM:
                            break
                    if min_gap_m <= _HAND_GAP_LIM:
                        break
                _held_now = bool(min_gap_m <= _HAND_GAP_LIM and best_holder_name is not None)
                _grip_r = float((gc - best_holder_ctr).length) if (_held_now and best_holder_ctr is not None) else None
                prop_track_hist[gname].append((f, (float(gc.x), float(gc.y), float(gc.z)), best_holder_name if _held_now else None, _grip_r, bool(f in cut_frames)))
                if _held_now or spd_m > 0.35:
                    continue
                if is_moving:
                    floating_prop_frames[gname].append((f, round(min_gap_m * 100.0, 2)))
                elif all_pvs and f not in cut_frames:
                    # K2: Stationary/slow prop NOT held in hand -> check solid gravity support directly below!
                    supported = (p_z0 <= _SUPP_GAP_LIM)
                    if not supported:
                        # Build candidate probe points across the prop's bottom footprint
                        cx_p = 0.5 * (p_x0 + p_x1)
                        cy_p = 0.5 * (p_y0 + p_y1)
                        low_vs = [v for v in all_pvs if v.z <= p_z0 + 0.015]
                        probes = [
                            Vector((cx_p, cy_p, p_z0 + 0.005)),
                            Vector((p_x0, p_y0, p_z0 + 0.005)),
                            Vector((p_x1, p_y0, p_z0 + 0.005)),
                            Vector((p_x0, p_y1, p_z0 + 0.005)),
                            Vector((p_x1, p_y1, p_z0 + 0.005)),
                        ]
                        lstep = max(1, len(low_vs) // 8)
                        for lv in low_vs[::lstep][:8]:
                            probes.append(Vector((lv.x, lv.y, lv.z + 0.005)))
                        down_v = Vector((0.0, 0.0, -1.0))
                        # Check static env surfaces overlapping XY & right beneath p_z0
                        for ename, eab in env_aabbs.items():
                            if ename in plist_names:
                                continue
                            if eab[1] < p_x0 - 0.02 or eab[0] > p_x1 + 0.02:
                                continue
                            if eab[3] < p_y0 - 0.02 or eab[2] > p_y1 + 0.02:
                                continue
                            if eab[5] < p_z0 - _SUPP_GAP_LIM - 0.01 or eab[4] > p_z1 + 0.01:
                                continue
                            ebvh = env_bvhs.get(ename)
                            if ebvh is None:
                                continue
                            for pt in probes:
                                hit, _, _, hd = ebvh.ray_cast(pt, down_v, _SUPP_GAP_LIM + 0.012)
                                if hit is not None:
                                    supported = True
                                    break
                            if supported:
                                break
                        # Fallback check against dynamic env surfaces (e.g. moving table/tray/vehicle)
                        if not supported and dyn_env_objs:
                            for do in dyn_env_objs:
                                if do.hide_render or do.name in plist_names:
                                    continue
                                dab = get_aabb(do)
                                if dab[1] < p_x0 - 0.02 or dab[0] > p_x1 + 0.02 or dab[3] < p_y0 - 0.02 or dab[2] > p_y1 + 0.02:
                                    continue
                                if dab[5] < p_z0 - _SUPP_GAP_LIM - 0.01 or dab[4] > p_z1 + 0.01:
                                    continue
                                dbvh = build_bvh(do)
                                if dbvh is None:
                                    continue
                                for pt in probes:
                                    hit, _, _, hd = dbvh.ray_cast(pt, down_v, _SUPP_GAP_LIM + 0.012)
                                    if hit is not None:
                                        supported = True
                                        break
                                if supported:
                                    break
                    if not supported:
                        static_floating_prop_frames[gname].append((f, round(min_gap_m * 100.0, 2)))

        # V5.3 Guard H: Single-Mesh Skinned-Rig Part-by-Part Self-Collision Check!
        if single_mesh_parts:
            deps_sm = bpy.context.evaluated_depsgraph_get()
            for sm_name, (sm_obj, pm_dict) in single_mesh_parts.items():
                arm_sm = sm_obj.parent
                ev_sm = sm_obj.evaluated_get(deps_sm)
                me_sm = ev_sm.to_mesh()
                me_sm.transform(sm_obj.matrix_world)
                sverts = [v.co.copy() for v in me_sm.vertices]
                ev_sm.to_mesh_clear()
                pbvhs = {}
                for pname, plist in pm_dict.items():
                    if not plist or pname == "OTHER":
                        continue
                    used = sorted(set(vi for poly in plist for vi in poly))
                    remap = {vi: idx_u for idx_u, vi in enumerate(used)}
                    lv = [sverts[vi].copy() for vi in used]
                    if pname in ("UARM_L", "UARM_R") and arm_sm is not None:
                        b_u = arm_sm.pose.bones.get("XIAOBI_L" if pname == "UARM_L" else "XIAOBI_R") or arm_sm.pose.bones.get("上臂.L" if pname == "UARM_L" else "上臂.R")
                        if b_u is not None:
                            ph, pt = arm_sm.matrix_world @ b_u.head, arm_sm.matrix_world @ b_u.tail
                            if (pt - ph).length > 1e-4:
                                u_dir = (pt - ph).normalized()
                                for iv, vv in enumerate(lv):
                                    tp_u = (vv - ph).dot(u_dir)
                                    if tp_u < 0.14:
                                        lv[iv] = vv + u_dir * (0.14 - tp_u)
                    c_lv = sum(lv, Vector()) / len(lv)
                    lv = [vv - (vv - c_lv).normalized() * 0.003 if (vv - c_lv).length > 0.01 else vv for vv in lv]
                    pbvhs[pname] = BVHTree.FromPolygons(lv, [tuple(remap[vi] for vi in poly) for poly in plist])
                pns = sorted(pbvhs.keys())
                for i_p in range(len(pns)):
                    for j_p in range(i_p + 1, len(pns)):
                        if frozenset((pns[i_p], pns[j_p])) in _SM_ADJ:
                            continue
                        if pbvhs[pns[i_p]].overlap(pbvhs[pns[j_p]]):
                            self_clip_hits[(sm_name, pns[i_p], pns[j_p])].append(f)

    # Physics-accurate Anti-Twitch check (non-cut interior frames when step==1):
    # Catches ALL real IK pops, pole flips, wrist snaps & jitter while allowing smooth high-speed martial-arts flight!
    twitch_frames = defaultdict(list)
    if step == 1 and len(frame_seq) >= 3:
        for p in char_map:
            # 1. Root-local limb snap or direction-reversal jitter
            for key, pts in traj_loc[p].items():
                if key in ("cam_dist", "head_rel") or len(pts) != len(frame_seq):
                    continue
                for idx in range(1, len(pts) - 1):
                    f = frame_seq[idx]
                    if f in cut_frames or frame_seq[idx - 1] in cut_frames or frame_seq[idx + 1] in cut_frames:
                        continue
                    v0 = pts[idx] - pts[idx - 1]
                    v1 = pts[idx + 1] - pts[idx]
                    acc = (v1 - v0).length
                    rev = v0.length > 0.008 and v1.length > 0.008 and v0.normalized().dot(v1.normalized()) < -0.25
                    if acc > 0.14 or (rev and acc > 0.055):
                        twitch_frames[f"{p}.{key}"].append(f)
            # 2. Whole-body root velocity-reversal jitter + V11.6 Guard I off-screen slingshot/teleport gate
            rpts = traj_root[p]
            cdists = traj_loc[p].get("cam_dist", [])
            if len(rpts) == len(frame_seq):
                for idx in range(1, len(rpts) - 1):
                    f = frame_seq[idx]
                    if f in cut_frames or frame_seq[idx - 1] in cut_frames or frame_seq[idx + 1] in cut_frames:
                        continue
                    v0 = rpts[idx] - rpts[idx - 1]
                    v1 = rpts[idx + 1] - rpts[idx]
                    acc = (v1 - v0).length
                    rev = v0.length > 0.015 and v1.length > 0.015 and v0.normalized().dot(v1.normalized()) < -0.40
                    if rev and acc > 0.09:
                        twitch_frames[f"{p}.root_jitter"].append(f)
                    elif acc > 0.16 and max(v0.length, v1.length) > 0.16 and (not cdists or cdists[idx] < 6.5):
                        # Catches abrupt single-frame root teleports on foreground/midground actors (0 false positives on distant vehicles!)
                        twitch_frames[f"{p}.root_teleport"].append(f)
                # Multi-frame abrupt launch check (e.g. off-screen corridor slingshot launching calmly standing actor from <0.045 to >0.120 m/f!)
                for idx in range(4, len(rpts) - 3):
                    f = frame_seq[idx]
                    if any(frame_seq[idx + d] in cut_frames for d in range(-4, 4)):
                        continue
                    if cdists and cdists[idx] >= 6.5:
                        continue
                    v_now = (rpts[idx] - rpts[idx - 1]).length
                    v_pre = (rpts[idx - 3] - rpts[idx - 4]).length
                    v_post = (rpts[idx + 3] - rpts[idx + 2]).length
                    # True slingshot pulse: peak v_now exceeds BOTH pre & post (exempts smooth monotonic skater braking!)
                    if v_now > 0.120 and max(v_pre, v_post) < v_now * 0.78 and min(v_pre, v_post) < 0.045 and (v_now - min(v_pre, v_post)) > 0.085:
                        twitch_frames[f"{p}.root_slingshot"].append(f)
            # 2b. V11.6 Guard I: single-frame relative head snap (catches `if visible:` mode-switch boundary pops!)
            hpts = traj_loc[p].get("head_rel", [])
            if len(hpts) == len(frame_seq):
                for idx in range(1, len(hpts)):
                    f = frame_seq[idx]
                    if f in cut_frames or frame_seq[idx - 1] in cut_frames:
                        continue
                    if (hpts[idx] - hpts[idx - 1]).length > 0.155:
                        twitch_frames[f"{p}.head_boundary_snap"].append(f)
            # 2c. V12.6 Guard J1: Cut-boundary first/last interior frame jerk check
            # (fixes blind spot where `f_cut -> f_cut+1` or `f_cut-2 -> f_cut-1` jerks escaped interior loop!)
            vis_seq = traj_vis.get(p, [])
            f_to_idx = {fv: ii for ii, fv in enumerate(frame_seq)}
            for fc in sorted(cut_frames):
                # First interior step right AFTER cut: fc -> fc+1 vs fc+1 -> fc+2
                ic = f_to_idx.get(fc)
                if ic is not None and ic + 2 < len(frame_seq) and (fc + 1) not in cut_frames and (fc + 2) not in cut_frames:
                    if not vis_seq or (vis_seq[ic] and vis_seq[ic + 1] and vis_seq[ic + 2]):
                        if len(rpts) == len(frame_seq):
                            d0 = (rpts[ic + 1] - rpts[ic]).length
                            d1 = (rpts[ic + 2] - rpts[ic + 1]).length
                            if d0 > 0.045 and d0 > 3.0 * max(d1, 0.004):
                                twitch_frames[f"{p}.cut_entry_root_jerk"].append(fc + 1)
                        for wk in ("wL", "wR"):
                            wpts = traj_loc[p].get(wk, [])
                            if len(wpts) == len(frame_seq):
                                d0 = (wpts[ic + 1] - wpts[ic]).length
                                d1 = (wpts[ic + 2] - wpts[ic + 1]).length
                                if d0 > 0.055 and d0 > 3.0 * max(d1, 0.005):
                                    twitch_frames[f"{p}.cut_entry_{wk}_jerk"].append(fc + 1)
                # Last interior step right BEFORE cut: fc-2 -> fc-1 vs fc-3 -> fc-2
                if ic is not None and ic >= 3 and (fc - 1) not in cut_frames and (fc - 2) not in cut_frames:
                    if not vis_seq or (vis_seq[ic - 3] and vis_seq[ic - 2] and vis_seq[ic - 1]):
                        if len(rpts) == len(frame_seq):
                            d0 = (rpts[ic - 1] - rpts[ic - 2]).length
                            dp = (rpts[ic - 2] - rpts[ic - 3]).length
                            if d0 > 0.045 and d0 > 3.0 * max(dp, 0.004):
                                twitch_frames[f"{p}.cut_exit_root_jerk"].append(fc - 1)
            # 2d. V12.6 Guard J2: Single-frame head world angular snap (>18 deg/f on non-cut frame!)
            hf_seq = traj_head_fwd.get(p, [])
            if len(hf_seq) == len(frame_seq):
                for idx in range(1, len(hf_seq)):
                    f = frame_seq[idx]
                    if f in cut_frames:
                        continue
                    if vis_seq and not (vis_seq[idx - 1] and vis_seq[idx]):
                        continue
                    v_prev, v_cur = hf_seq[idx - 1], hf_seq[idx]
                    if v_prev is not None and v_cur is not None:
                        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(v_prev.dot(v_cur))))))
                        if ang_deg > 18.0:
                            twitch_frames[f"{p}.head_rot_snap"].append(f)
            # 2e. V12.7 Guard J3: Low-frequency accordion / back-and-forth root depth wobble detector
            # Catches noisy 2D-scale depth pumping (e.g. old 2-2 S01: Y reversed +-0.19/-0.48/+0.12/-0.43m, 8.67cm/f)
            # that escaped single-frame spike checks (>16cm/f) because each reversal spanned 6-25 frames!
            if len(rpts) == len(frame_seq) and len(frame_seq) >= 40:
                _segs = []
                _cur = []
                for idx in range(len(frame_seq)):
                    f = frame_seq[idx]
                    is_vis = (not vis_seq) or bool(vis_seq[idx])
                    if f in cut_frames and _cur:
                        _segs.append(_cur)
                        _cur = []
                    if is_vis:
                        _cur.append(idx)
                    elif _cur:
                        _segs.append(_cur)
                        _cur = []
                if _cur:
                    _segs.append(_cur)
                for _seg in _segs:
                    if len(_seg) < 40:
                        continue
                    if cdists:
                        _sc = sorted(cdists[i] for i in _seg)
                        if _sc[len(_sc) // 2] >= 8.0:
                            continue
                    for _ax_nm, _ax_i in (("X", 0), ("Y", 1)):
                        _raw = [float(rpts[i][_ax_i]) for i in _seg]
                        # 5-frame moving average removes micro-jitter already handled by root_jitter
                        _sm = []
                        _n = len(_raw)
                        for k in range(_n):
                            a0, a1 = max(0, k - 2), min(_n, k + 3)
                            _sm.append(sum(_raw[a0:a1]) / (a1 - a0))
                        # Hysteresis peak/trough extractor (ignores tiny <8cm breathing/walk sway)
                        _MIN_SWING = 0.08
                        _dir = 0
                        _ext_v = _sm[0]
                        _ext_k = 0
                        _turns = [(0, _sm[0])]
                        for k in range(1, _n):
                            v = _sm[k]
                            if _dir == 0:
                                if v - _ext_v >= _MIN_SWING:
                                    _dir = 1
                                    _ext_v, _ext_k = v, k
                                elif _ext_v - v >= _MIN_SWING:
                                    _dir = -1
                                    _ext_v, _ext_k = v, k
                            elif _dir == 1:
                                if v > _ext_v:
                                    _ext_v, _ext_k = v, k
                                elif _ext_v - v >= _MIN_SWING:
                                    _turns.append((_ext_k, _ext_v))
                                    _dir = -1
                                    _ext_v, _ext_k = v, k
                            else:
                                if v < _ext_v:
                                    _ext_v, _ext_k = v, k
                                elif v - _ext_v >= _MIN_SWING:
                                    _turns.append((_ext_k, _ext_v))
                                    _dir = 1
                                    _ext_v, _ext_k = v, k
                        if _turns[-1][0] != _ext_k:
                            _turns.append((_ext_k, _ext_v))
                        # Slide over consecutive 4-point (3-reversal) zig-zags within <=220 frames:
                        # short accordion reversals (each leg 0.08..0.95m, rapid peak step >= 0.028 m/f)
                        # while exempting normal long pacing/room runs!
                        _revs = []
                        for ti in range(1, len(_turns) - 1):
                            k_prev, v_prev = _turns[ti - 1]
                            k_cur, v_cur = _turns[ti]
                            k_next, v_next = _turns[ti + 1]
                            leg1 = abs(v_cur - v_prev)
                            leg2 = abs(v_next - v_cur)
                            dt1 = max(1, k_cur - k_prev)
                            dt2 = max(1, k_next - k_cur)
                            if min(leg1, leg2) >= _MIN_SWING and max(leg1, leg2) <= 1.25 and min(dt1, dt2) <= 75:
                                _revs.append((k_cur, min(leg1, leg2)))
                        if len(_revs) >= 3:
                            for ri in range(len(_revs) - 2):
                                k0 = _revs[ri][0]
                                k2 = _revs[ri + 2][0]
                                if k2 - k0 <= 220:
                                    w_lo = max(1, k0 - 15)
                                    w_hi = min(_n - 1, k2 + 15)
                                    pk_step = max(abs(_raw[j] - _raw[j - 1]) for j in range(w_lo, w_hi + 1))
                                    if pk_step >= 0.028:
                                        wob_fs = [frame_seq[_seg[rk]] for rk, _ in _revs[ri:ri + 3]]
                                        for wf in wob_fs:
                                            if wf not in twitch_frames[f"{p}.root_depth_wobble_{_ax_nm}"]:
                                                twitch_frames[f"{p}.root_depth_wobble_{_ax_nm}"].append(wf)
            # 3. Single-frame wrist / upper-arm Euler flip (catches 180-deg gimbal & elbow-pole snaps!)
            for key, rots in traj_rot[p].items():
                if len(rots) != len(frame_seq):
                    continue
                lim = 0.48 if key.startswith("h") else 0.72
                for idx in range(1, len(rots)):
                    f = frame_seq[idx]
                    if f in cut_frames:
                        continue
                    dr = (Vector(rots[idx]) - Vector(rots[idx - 1])).length
                    if dr > lim:
                        twitch_frames[f"{p}.{key}_rot"].append(f)

    # Multi-Zone Indoor Traversal Density Check (catches sprawling corridor/bunker chases built as empty shells!)
    if (not is_outdoor_sky) and len(cam_locs_xy) >= 2:
        xs_c = [pt[0] for pt in cam_locs_xy]
        ys_c = [pt[1] for pt in cam_locs_xy]
        cam_span = ((max(xs_c) - min(xs_c)) ** 2 + (max(ys_c) - min(ys_c)) ** 2) ** 0.5
        if cam_span > 15.0 and non_ground_polys < 1200:
            errors.append(
                f"[场景完整度-多层布景不足] 跨区大尺度室内/走廊追逐场景（机位跨度 {cam_span:.1f}m）非地面环境仅 {non_ground_polys} 面（<1200）！"
                "请落实三层影视布景（岩壁/砖墙凹凸 + 管线线缆灯具 + 满载书架/沙袋/箱桶设备）！"
            )

    for k, flist in sorted(cam_occlude.items()):
        errors.append(
            f"[红线3-镜头穿墙遮挡] 摄像机镜头前 14cm 内被静态环境 '{k}' 直接贴脸堵死 ({len(flist)} 帧): {compress_ranges(flist)}"
        )
    for k, flist in sorted(hero_sight_runs.items()):
        errors.append(
            f"[红线3-静物完全遮挡主体] 画面内全部主角的胸与头连续 >=5 帧被静态环境 '{k}' 彻底挡死（疑似把后墙书架/家具误摆到了镜头与人物之间的前景！）: {compress_ranges(flist)}"
        )
    for k, v in sorted(floor_pen.items()):
        errors.append(f"[红线1-陷地穿模] '{k}' 陷入地面以下 ({len(v)} 帧, min_z={min(x[1] for x in v)}m)")
    for (a, b), flist in sorted(clip_hits.items(), key=lambda kv: -len(kv[1])):
        errors.append(f"[红线1-网格穿模] '{a}' <-> '{b}' ({len(flist)} 帧): {compress_ranges(flist)}")
    for k, flist in sorted(detach_frames.items()):
        errors.append(f"[红线2-关节分离] '{k}' 骨骼脱节 ({len(flist)} 帧): {compress_ranges(flist)}")
    for (p1, p2), flist in sorted(xy_collapse.items()):
        errors.append(f"[红线4-站位重叠] '{p1}' 与 '{p2}' 水平坐标重叠 <24cm ({len(flist)} 帧): {compress_ranges(flist)}")
    for k, flist in sorted(twitch_frames.items()):
        if ".root_depth_wobble_" in k:
            errors.append(
                f"[流畅度-前后深度来回晃动] '{k}' 同镜内根骨出现高频手风琴式往复折返 ({len(flist)} 拐点): {compress_ranges(flist)}！"
                "严禁把带噪 2D 框高直接映射为角色 Y 深度！请用平滑单调匀速轨迹/Savitzky-Golay 滤波替换！"
            )
        else:
            errors.append(f"[流畅度-防抽搐] '{k}' 帧间剧烈抽搐/翻转 ({len(flist)} 帧): {compress_ranges(flist)}")
    for k, flist in sorted(cup_tilt_errors.items()):
        errors.append(
            f"[道具朝向-杯口反向倾倒] '{k}' 靠近人物嘴部饮用时杯口(+Z)背离人物头部方向倾倒 ({len(flist)} 帧): {compress_ranges(flist)}！请改用 previs_props.orient_cup_for_drink()！"
        )
    for k, pairs in sorted(cup_height_low_errors.items()):
        if len(pairs) >= 4:
            flist = [fr for fr, _ in pairs]
            mx = max(d for _, d in pairs)
            errors.append(
                f"[道具位置-饮用杯口过低] '{k}' 倾倒饮用时贴脸侧杯沿低于嘴部 >7.5cm（停在胸口/肚子假喝！{len(flist)} 帧, max_low={mx:.1f}cm）: {compress_ranges(flist)}！"
                "请用 bk.get_head_landmarks_world(arm)['mouth_world'] 精确对齐嘴唇高度！"
            )
    for k, pairs in sorted(cup_height_high_errors.items()):
        if len(pairs) >= 4:
            flist = [fr for fr, _ in pairs]
            mx = max(d for _, d in pairs)
            errors.append(
                f"[道具位置-饮用杯口过高挡眼] '{k}' 倾倒饮用时杯口中心高于眼片 >0.8cm 或贴脸侧杯沿高于眼片 >0.2cm（戳到额头/挡住眼睛！{len(flist)} 帧, max_high={mx:.1f}cm）: {compress_ranges(flist)}！"
                "请用 bk.get_head_landmarks_world(arm)['mouth_world'] 精确落在眼片下方嘴唇位置！"
            )
    for k, flist in sorted(prop_flip_errors.items()):
        errors.append(
            f"[道具防闪跳-欧拉角翻转] '{k}' 非切镜帧出现 >35° 旋转闪跳 ({len(flist)} 帧): {compress_ranges(flist)}！请使用 to_euler('XYZ', prev_euler) / make_compatible() 消除 ±180° 欧拉角跳变！"
        )
    for k, pairs in sorted(floating_prop_frames.items()):
        gaps = [g for _, g in pairs]
        flist = [fr for fr, _ in pairs]
        if len(flist) >= 2 or (gaps and max(gaps) > 1.2):
            errors.append(
                f"[红线6-道具浮空/意念漂移] 手持道具 '{k}' 运动时与最近球手表面间距 >6.0mm ({len(flist)} 帧, min={min(gaps):.2f}cm, max={max(gaps):.2f}cm): {compress_ranges(flist)}！"
                "严禁独立关键帧或留 >6mm 空气缝！请改用 bk.bind_prop_to_ball_hand_curve(clearance_m=0.0008) 或 bk.attach_prop_to_hand_frames(clearance_m=0.0008) 锁定 ~0.8mm 紧贴（软体道具加 bk.carve_palm_cradle 掌窝承托）！"
            )
    for k, pairs in sorted(static_floating_prop_frames.items()):
        gaps = [g for _, g in pairs]
        flist = [fr for fr, _ in pairs]
        if len(flist) >= 3:
            errors.append(
                f"[红线6-道具静止悬空] 手持道具 '{k}' 静止/慢速悬浮在半空——既未贴合任何球手(<=6.0mm)也未放置在桌面/地面(<=2.5cm) ({len(flist)} 帧, min_hand_gap={min(gaps):.2f}cm, max={max(gaps):.2f}cm): {compress_ranges(flist)}！"
                "请用 bk.attach_prop_to_hand_frames() 刚性锁手或把底面贴实支撑桌面！"
            )
    for _gn, _ghist in sorted(prop_track_hist.items()):
        _tps, _arcs = classify_prop_fast_steps(_ghist)
        if _tps:
            prop_teleport_frames[_gn].extend(_tps)
        if _arcs:
            prop_fast_arc_swing_frames[_gn].extend(_arcs)
            print(
                f"[INFO] Prop '{_gn}' validated {len(_arcs)} fast continuous rigid same-hand arc-swing frame(s) "
                f"(3-frame curve smooth, max={max(d for _, d in _arcs):.1f}cm/f): {compress_ranges([fr for fr, _ in _arcs])}",
                flush=True,
            )
    for k, pairs in sorted(prop_teleport_frames.items()):
        flist = [fr for fr, _ in pairs]
        mx_cm = max(d for _, d in pairs)
        errors.append(
            f"[红线6-道具非切镜瞬移] 道具 '{k}' 在非切镜帧单帧瞬移 >35cm ({len(flist)} 帧, max={mx_cm:.1f}cm/f): {compress_ranges(flist)}！严禁 if/else 切换位置或非连续单帧跳变！"
        )
    for (sm_nm, p1, p2), flist in sorted(self_clip_hits.items(), key=lambda kv: -len(kv[1])):
        errors.append(
            f"[红线1-单网格肢体自穿] '{sm_nm}' 内部部件 {p1} <-> {p2} 自穿模 ({len(flist)} 帧): {compress_ranges(flist)}！请拉开抱胸/垂臂手腕距肩与双轴错层！"
        )
    for p_nm, flist in sorted(frozen_spans.items()):
        errors.append(
            f"[动作僵死-静帧超标] 入画角色 '{p_nm}' 连续 >={eff_freeze_limit} 帧完全静止不动 ({len(flist)} 帧超标): {compress_ranges(flist)}"
        )
    for ci, cspec in enumerate(contacts_spec or []):
        samples = contact_gaps.get(ci, [])
        if not samples:
            continue
        max_lim = float(cspec.get("max_gap_cm", 3.5))
        vals_sorted = sorted(x[1] for x in samples)
        mean_cm = round(sum(vals_sorted) / len(vals_sorted), 2)
        p95_idx = min(len(vals_sorted) - 1, int(round(0.95 * (len(vals_sorted) - 1))))
        p95_cm = round(vals_sorted[p95_idx], 2)
        worst_f, worst_cm = max(samples, key=lambda x: x[1])
        best_f, best_cm = min(samples, key=lambda x: x[1])
        mode = str(cspec.get("mode", "all_frames"))  # 'all_frames' (hold/grip) or 'peak_impact' (slap hit!)
        # For continuous holds ('all_frames'): require mean <= max_lim, 95th-percentile <= max_lim,
        # AND every single frame <= max_lim + 0.8cm (eliminates sub-4mm single-frame pinch deadlocks
        # while strictly blocking any floating 5-30cm air gaps!).
        if mode == "peak_impact":
            is_pass = bool(best_cm <= max_lim)
        else:
            is_pass = bool(mean_cm <= max_lim and p95_cm <= max_lim and worst_cm <= max_lim + 0.8)
        cname = str(
            cspec.get("name")
            or f"{cspec.get('actor', 'actor')}->{cspec.get('target_actor', 'target')}_{ci}"
        )
        cframes = cspec.get("frames") or [1, 1]
        rec = {
            "name": cname,
            "mode": mode,
            "frames": cframes,
            "max_gap_cm": max_lim,
            "best_cm": best_cm,
            "best_frame": best_f,
            "mean_cm": mean_cm,
            "p95_cm": p95_cm,
            "worst_cm": worst_cm,
            "worst_frame": worst_f,
            "pass": is_pass,
        }
        contact_results.append(rec)
        if not rec["pass"]:
            errors.append(
                f"[物理接触-悬空未贴合] '{cname}' F{cframes[0]}-F{cframes[1]} "
                f"实测间距 best={best_cm}cm(F{best_f}), mean={mean_cm}cm, p95={p95_cm}cm, worst={worst_cm}cm(F{worst_f}) > 阈值 {max_lim}cm！"
            )

    per_shot_summary = {}
    for c_start in sorted(shot_diag.keys()):
        sd = shot_diag[c_start]
        n_f = max(1, sd["frames"])
        hfs = sd["hfracs"]
        per_shot_summary[f"shot_F{c_start:03d}"] = {
            "frames": sd["frames"],
            "hero_vis_ratio": round(sd["hero_vis_frames"] / n_f, 2),
            "hero_hfrac_range": [round(min(hfs), 2), round(max(hfs), 2)] if hfs else [0.0, 0.0],
        }

    report = {
        "status": "PASS" if not errors else "FAIL",
        "tier": t_code,
        "step": int(step),
        "audited_range": [f_lo, f_hi],
        "frame_range": [scene.frame_start, scene.frame_end],
        "full_coverage": bool(f_lo <= scene.frame_start and f_hi >= scene.frame_end and int(step) == 1),
        "blend_sha256": _sha256_file(bpy.data.filepath),
        "elapsed_sec": round(time.time() - t_start, 2),
        "render_resolution": f"{scene.render.resolution_x}x{scene.render.resolution_y}",
        "empty_collections": empty_cols,
        "env_non_ground_polys": non_ground_polys,
        "env_distinct_colors": len(env_mat_colors),
        "per_shot_summary": per_shot_summary,
        "contact_proximity_audit": contact_results,
        "frozen_character_spans": {k: compress_ranges(v) for k, v in frozen_spans.items()},
        "clip_pair_count": len(clip_hits),
        "floor_pen_count": len(floor_pen),
        "detach_count": len(detach_frames),
        "twitch_count": sum(len(v) for v in twitch_frames.values()),
        "cup_tilt_error_count": sum(len(v) for v in cup_tilt_errors.values()),
        "cup_tilt_errors": {k: compress_ranges(v) for k, v in cup_tilt_errors.items()},
        "cup_height_error_count": (
            sum(len(v) for v in cup_height_low_errors.values() if len(v) >= 4)
            + sum(len(v) for v in cup_height_high_errors.values() if len(v) >= 4)
        ),
        "prop_flip_error_count": sum(len(v) for v in prop_flip_errors.values()),
        "prop_flip_errors": {k: compress_ranges(v) for k, v in prop_flip_errors.items()},
        "floating_prop_error_count": (
            sum(len(v) for v in floating_prop_frames.values() if len(v) >= 2 or max(g for _, g in v) > 1.2)
            + sum(len(v) for v in static_floating_prop_frames.values() if len(v) >= 3)
        ),
        "floating_prop_errors": {
            k: {"frames": compress_ranges([fr for fr, _ in v]), "max_gap_cm": max(g for _, g in v)}
            for k, v in floating_prop_frames.items() if len(v) >= 2 or max(g for _, g in v) > 1.2
        },
        "static_floating_prop_errors": {
            k: {"frames": compress_ranges([fr for fr, _ in v]), "max_gap_cm": max(g for _, g in v)}
            for k, v in static_floating_prop_frames.items() if len(v) >= 3
        },
        "prop_teleport_error_count": sum(len(v) for v in prop_teleport_frames.values()),
        "prop_teleport_errors": {k: compress_ranges([fr for fr, _ in v]) for k, v in prop_teleport_frames.items()},
        "prop_fast_arc_swing_info": {
            k: {"frames": compress_ranges([fr for fr, _ in v]), "max_cm_per_frame": max(d for _, d in v)}
            for k, v in prop_fast_arc_swing_frames.items()
        },
        "self_clip_pair_count": len(self_clip_hits),
        "self_clip_hits": {f"{a}:{p1}<->{p2}": compress_ranges(v) for (a, p1, p2), v in self_clip_hits.items()},
        "error_count": len(errors),
        "errors": errors[:50],
        "warnings": warnings,
    }
    return report


def main():
    args = parse_args()
    cspec = None
    if args.contacts_json:
        with open(args.contacts_json, "r", encoding="utf-8") as cf:
            cspec = json.load(cf)
    fr_tuple = None
    if args.frame_range.strip():
        parts = [int(x) for x in args.frame_range.split(":")]
        if len(parts) == 2:
            fr_tuple = (parts[0], parts[1])
    report = run_audit(
        step=args.step,
        contacts_spec=cspec,
        allow_legacy_rig=args.allow_legacy_rig,
        freeze_limit=args.freeze_limit,
        frame_range=fr_tuple,
        tier=args.tier,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] == "PASS":
        print("AUDIT_REDLINES_OK (0 clip, 0 floor_pen, 0 detach, 0 color_err)")
    else:
        print(f"AUDIT_REDLINES_FAILED ({report['error_count']} error(s))")
        if args.strict:
            sys.exit(1)


if __name__ == "__main__":
    main()
