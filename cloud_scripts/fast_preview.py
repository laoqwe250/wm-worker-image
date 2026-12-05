"""
fast_preview.py (V5.0 Ultra-Fast Single-Pass Preview & 3x Action Close-Up Generator)
Replaces ad-hoc temporary preview/stitch scripts AND eliminates wasting full 1080p renders
to discover framing, blocking, or hand-contact issues.

Key Speedups vs Legacy Workflow:
  - Renders ONLY representative keyframes in ONE `blender -b -y` invocation (0 restart overhead!)
    at 35% resolution (~672x378) with PNG compression=0 (~3-5 seconds for 32 frames!).
  - Reads the source video in ONE sequential OpenCV pass (<0.5s), auto-brightens dark footage
    with Gamma 0.36 + LAB-CLAHE, overlays (u,v) 25%/50%/75% grid lines & [CUT] labels, and outputs
    4x4 contact sheets (`preview_1.jpg`, `preview_2.jpg`, ...) + optional 3x hero close-ups!

Usage:
  python fast_preview.py --source <orig.mp4> --blend <model.blend> --out-dir <preview_dir> \
      --cuts "9,39,57,91,121,135,203,251,291,355,382" --per-shot 2 --scale 35 --closeups

  # Or inspect a single shot densely in 2 seconds:
  python fast_preview.py --source <orig.mp4> --blend <model.blend> --out-dir <preview_dir> \
      --frames "382,386,390,396,425,429,435,447,450,454,464" --scale 40 --closeups
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from compose_videos import acquire_gpu_slot, blender_headless_env, detect_letterbox_box, find_blender, find_ffmpeg, probe_video


def clahe_brighten_bgr(bgr, gamma: float = 0.36, clip_limit: float = 2.5):
    import cv2
    import numpy as np

    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    g = cv2.LUT(bgr, lut)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def detect_wm_hero_center(bgr):
    """Fast HSV center detection of saturated ROLE_RED/BLUE/GREEN mannequin pixels for 3x crops."""
    import cv2
    import numpy as np

    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m_red = cv2.bitwise_or(cv2.inRange(hsv, (0, 95, 55), (12, 255, 255)), cv2.inRange(hsv, (165, 95, 55), (179, 255, 255)))
    m_green = cv2.inRange(hsv, (42, 85, 50), (88, 255, 255))
    m_blue = cv2.inRange(hsv, (95, 90, 50), (140, 255, 255))
    mask = cv2.bitwise_or(m_red, cv2.bitwise_or(m_green, m_blue))
    ys, xs = np.nonzero(mask)
    if len(xs) < 25:
        return 0.5, 0.5
    return float(xs.mean()) / w, float(ys.mean()) / h


def choose_shot_frames(total_frames: int, cuts: list[int], per_shot: int = 2, max_frames: int = 32) -> list[int]:
    starts = sorted({1} | {int(c) for c in cuts if 1 <= int(c) <= total_frames})
    shots = [(s0, (starts[i + 1] - 1) if i + 1 < len(starts) else total_frames) for i, s0 in enumerate(starts)]
    chosen = set()
    k = max(1, int(per_shot))
    for s0, s1 in shots:
        span = s1 - s0 + 1
        if k == 1 or span <= 2:
            chosen.add((s0 + s1) // 2)
        elif k == 2:
            chosen.add(min(s1, s0 + min(2, span // 4)))
            chosen.add(max(s0, s1 - min(2, span // 4)))
        else:
            for idx in range(k):
                frac = idx / float(k - 1)
                f = int(round(s0 + frac * (s1 - s0)))
                chosen.add(max(s0, min(s1, f)))
    res = sorted(chosen)
    if len(res) > max_frames:
        import numpy as np
        idxs = np.linspace(0, len(res) - 1, max_frames)
        res = sorted({res[int(round(ix))] for ix in idxs})
    return res


def parse_frames_arg(frames_str: str, total_frames: int) -> list[int]:
    """Parse comma-separated frame numbers or start:end:step ranges, e.g. '1,10,382:465:6'."""
    out = set()
    for tok in frames_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            parts = [int(x) for x in tok.split(":")]
            if len(parts) == 2:
                s0, s1, st = parts[0], parts[1], 1
            elif len(parts) == 3:
                s0, s1, st = parts
            else:
                continue
            for f in range(max(1, s0), min(total_frames, s1) + 1, max(1, st)):
                out.add(f)
        elif tok.isdigit():
            f = int(tok)
            if 1 <= f <= total_frames:
                out.add(f)
    return sorted(out)


def render_preview_sheets(
    source_mp4: str,
    blend_path: str,
    out_dir: str,
    sample_frames: list[int],
    cuts: list[int] | None = None,
    scale_pct: int = 35,
    force_clahe: bool = False,
    emit_closeups: bool = False,
    draw_grid: bool = True,
    tile_w: int = 480,
    cols: int = 4,
    per_sheet: int = 16,
) -> dict:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    t0 = time.time()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    ff = find_ffmpeg()
    blender_exe = find_blender()
    src_info = probe_video(ff, source_mp4)
    n_total = src_info["frames"]

    sample_frames = sorted({max(1, min(n_total, int(f))) for f in sample_frames})
    if not sample_frames:
        raise RuntimeError("No valid sample frames to preview.")
    cut_set = set(int(c) for c in (cuts or []))

    # 1. Single-invocation Blender Workbench render at fast resolution with PNG compression=0
    with tempfile.TemporaryDirectory() as tmpd:
        wm_dir = Path(tmpd) / "wm"
        wm_dir.mkdir(parents=True, exist_ok=True)
        frames_literal = repr(sample_frames)
        wm_dir_posix = wm_dir.as_posix()
        inline_py = (
            "import bpy, os\n"
            "s = bpy.context.scene\n"
            f"s.render.resolution_percentage = {int(scale_pct)}\n"
            "s.render.image_settings.file_format = 'PNG'\n"
            "s.render.image_settings.color_mode = 'RGB'\n"
            "s.render.image_settings.compression = 0\n"
            "s.render.use_file_extension = True\n"
            f"for fn in {frames_literal}:\n"
            "    s.frame_set(fn)\n"
            f"    s.render.filepath = f'{wm_dir_posix}/wm_{{fn:04d}}.png'\n"
            "    bpy.ops.render.render(write_still=True)\n"
        )
        t_ren0 = time.time()
        with acquire_gpu_slot() as slot:
            print(f"[fast_preview] Rendering {len(sample_frames)} frames @ {scale_pct}% on GPU slot #{slot}...", flush=True)
            subprocess.run(
                [blender_exe, "-b", "-y", os.path.abspath(blend_path), "--python-expr", inline_py],
                check=True,
                capture_output=True,
                env=blender_headless_env(),
            )
        ren_sec = round(time.time() - t_ren0, 2)

        # 2. Single sequential OpenCV pass to grab exact original frames
        t_dec0 = time.time()
        cap = cv2.VideoCapture(source_mp4)
        want = set(sample_frames)
        max_f = max(sample_frames)
        orig_map = {}
        idx = 1
        while idx <= max_f:
            ok, fr = cap.read()
            if not ok:
                break
            if idx in want:
                orig_map[idx] = fr
            idx += 1
        cap.release()
        dec_sec = round(time.time() - t_dec0, 2)

        # Auto-detect letterbox so active-canvas renders (e.g. 1920x816) pad with exact matching black bars!
        lbox = detect_letterbox_box(ff, source_mp4, src_info["width"], src_info["height"])

        # Auto-detect dark footage (measure inside active box only so black bars don't skew luma!)
        lumas = []
        for f in sample_frames:
            if f in orig_map:
                roi = orig_map[f][lbox["y"]:lbox["y"] + lbox["h"], lbox["x"]:lbox["x"] + lbox["w"]]
                lumas.append(float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))))
        mean_luma = round(float(np.mean(lumas)), 1) if lumas else 100.0
        use_clahe = bool(force_clahe or mean_luma < 65.0)

        # Load paired frames (preserving exact letterbox alignment!)
        pairs = []
        for fn in sample_frames:
            wm_fp = wm_dir / f"wm_{fn:04d}.png"
            if fn not in orig_map or not wm_fp.is_file():
                continue
            orig_bgr = clahe_brighten_bgr(orig_map[fn]) if use_clahe else orig_map[fn]
            wm_bgr = cv2.imread(str(wm_fp))
            if wm_bgr is None:
                continue
            if lbox["has_letterbox"]:
                # If Blender rendered active cinema height (e.g. 816px vs 1080px), pad black bars to match original 1:1!
                oh_o, ow_o = orig_bgr.shape[:2]
                wh_w, ww_w = wm_bgr.shape[:2]
                if abs((ww_w / float(max(1, wh_w))) - (lbox["w"] / float(max(1, lbox["h"])))) < 0.08:
                    canvas = np.zeros((oh_o, ow_o, 3), dtype=np.uint8)
                    wm_res = cv2.resize(wm_bgr, (lbox["w"], lbox["h"]), interpolation=cv2.INTER_AREA)
                    canvas[lbox["y"]:lbox["y"] + lbox["h"], lbox["x"]:lbox["x"] + lbox["w"]] = wm_res
                    wm_bgr = canvas
                # Re-zero original letterbox bars after CLAHE so bars stay pure black
                orig_bgr = orig_bgr.copy()
                orig_bgr[:lbox["y"], :] = 0
                orig_bgr[lbox["y"] + lbox["h"]:, :] = 0
            pairs.append((fn, orig_bgr, wm_bgr))

    if not pairs:
        raise RuntimeError("fast_preview rendered 0 valid frame pairs.")

    # 3. Stitch top/bottom sheets
    oh, ow = pairs[0][1].shape[:2]
    tw = int(tile_w)
    th_half = max(140, int(round(tw * oh / float(max(1, ow)))))
    if th_half % 2 != 0:
        th_half += 1
    th_pair = th_half * 2

    sheet_paths = []
    for gi in range(0, len(pairs), max(1, int(per_sheet))):
        chunk = pairs[gi : gi + int(per_sheet)]
        c_use = min(int(cols), len(chunk))
        rows = (len(chunk) + c_use - 1) // c_use
        sheet = Image.new("RGB", (c_use * tw, rows * (th_pair + 20)), (15, 15, 15))
        draw = ImageDraw.Draw(sheet)
        for k, (fn, obgr, wbgr) in enumerate(chunk):
            ox, oy = (k % c_use) * tw, (k // c_use) * (th_pair + 20)
            tag = f"F{fn:03d}/{n_total}" + (" [CUT]" if fn in cut_set and fn > 1 else "") + (" [CLAHE]" if use_clahe else "")
            draw.text((ox + 6, oy + 3), tag, fill=(255, 225, 80) if (fn in cut_set and fn > 1) else (110, 255, 150))
            im_o = Image.fromarray(cv2.cvtColor(obgr, cv2.COLOR_BGR2RGB)).resize((tw, th_half), Image.Resampling.LANCZOS)
            im_w = Image.fromarray(cv2.cvtColor(wbgr, cv2.COLOR_BGR2RGB)).resize((tw, th_half), Image.Resampling.LANCZOS)
            if draw_grid:
                for im_p in (im_o, im_w):
                    idraw = ImageDraw.Draw(im_p)
                    for frac, col in ((0.25, (210, 210, 210)), (0.50, (70, 235, 255)), (0.75, (210, 210, 210))):
                        gx, gy = int(round(tw * frac)), int(round(th_half * frac))
                        idraw.line([(gx, 0), (gx, th_half)], fill=col, width=1)
                        idraw.line([(0, gy), (tw, gy)], fill=col, width=1)
            sheet.paste(im_o, (ox, oy + 20))
            sheet.paste(im_w, (ox, oy + 20 + th_half))
        sp = out_p / f"preview_{len(sheet_paths) + 1}.jpg"
        sheet.save(str(sp), quality=91)
        sheet_paths.append(str(sp))

    # 4. Optional 3x hero closeup crops (top to 8 spread frames)
    closeup_path = ""
    if emit_closeups:
        pick_n = min(8, len(pairs))
        idxs = np.linspace(0, len(pairs) - 1, pick_n)
        cu_items = [pairs[int(round(ix))] for ix in idxs]
        cw_out, ch_out = 400, 300
        c_cols = min(2, len(cu_items))
        c_rows = (len(cu_items) + c_cols - 1) // c_cols
        cu_sheet = Image.new("RGB", (c_cols * cw_out * 2, c_rows * (ch_out + 20)), (15, 15, 15))
        cdraw = ImageDraw.Draw(cu_sheet)

        def _zoom(bgr, cu, cv_v, frac=0.44):
            hh, ww = bgr.shape[:2]
            cw = max(96, int(round(ww * frac)))
            ch = min(hh, max(72, int(round(cw * ch_out / float(cw_out)))))
            cw = min(ww, cw)
            x1 = max(0, min(ww - cw, int(round(cu * ww)) - cw // 2))
            y1 = max(0, min(hh - ch, int(round(cv_v * hh)) - ch // 2))
            return Image.fromarray(cv2.cvtColor(bgr[y1 : y1 + ch, x1 : x1 + cw], cv2.COLOR_BGR2RGB)).resize((cw_out, ch_out), Image.Resampling.LANCZOS)

        for k, (fn, obgr, wbgr) in enumerate(cu_items):
            cu_u, cu_v = detect_wm_hero_center(wbgr)
            ox = (k % c_cols) * (cw_out * 2)
            oy = (k // c_cols) * (ch_out + 20)
            cdraw.text((ox + 6, oy + 3), f"3x ZOOM F{fn:03d}/{n_total} (ORIG | WM)", fill=(255, 225, 80))
            cu_sheet.paste(_zoom(obgr, cu_u, cu_v), (ox, oy + 20))
            cu_sheet.paste(_zoom(wbgr, cu_u, cu_v), (ox + cw_out, oy + 20))
        cp = out_p / "preview_closeups_3x.jpg"
        cu_sheet.save(str(cp), quality=92)
        closeup_path = str(cp)

    elapsed = round(time.time() - t0, 2)
    manifest = {
        "status": "OK",
        "source": os.path.abspath(source_mp4),
        "blend": os.path.abspath(blend_path),
        "frames_rendered": sample_frames,
        "frame_count": len(pairs),
        "scale_pct": int(scale_pct),
        "mean_luma": mean_luma,
        "clahe_applied": use_clahe,
        "render_sec": ren_sec,
        "decode_sec": dec_sec,
        "total_elapsed_sec": elapsed,
        "sheets": sheet_paths,
        "closeups_3x_sheet": closeup_path,
    }
    (out_p / "preview_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def render_3d_orbit_sheet(
    blend_path: str,
    out_jpg: str,
    frame: int = 1,
    hide_keywords: tuple[str, ...] = (
        "BAMBOO", "BLIND", "CURTAIN", "SCREEN", "WALL", "CEIL", "ROOF", "PILLAR", "COLUMN", "DOOR",
        "竹帘", "百叶", "窗帘", "纱帘", "屏风", "墙", "壁", "天花", "屋顶", "吊顶", "柱", "门框",
    ),
) -> str:
    """
    V5.1 Unobstructed 4-Angle 3D Full-Body Orbit Sheet (`front_wide`, `top_down`, `left_side`, `right_side`).
    Mandatory for all close-up, seated, or lying/reclining shots so off-camera twisted lower bodies,
    floating legs, or behind-furniture clipping can NEVER hide outside the tight camera crop!
    """
    import cv2
    import numpy as np

    out_p = Path(out_jpg).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    blender_exe = find_blender()
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_posix = Path(tmpd).as_posix()
        hk_lit = repr(list(hide_keywords))
        inline_py = (
            "import bpy, os\n"
            "from mathutils import Vector\n"
            "from bpy_extras.object_utils import world_to_camera_view\n"
            "sc = bpy.context.scene\n"
            f"sc.frame_set({int(frame)})\n"
            "deps = bpy.context.evaluated_depsgraph_get()\n"
            "deps.update()\n"
            "orig_cam = sc.camera\n"
            "for m in sorted(sc.timeline_markers, key=lambda x: x.frame):\n"
            f"    if m.frame <= {int(frame)} and m.camera is not None:\n"
            "        orig_cam = m.camera\n"
            "sc.timeline_markers.clear()\n"
            # Pick armatures visible in/near the active shot camera (avoids averaging in off-stage actors from other shots!)
            "active_arms = []\n"
            "all_arms = [o for o in bpy.data.objects if o.type == 'ARMATURE' and not o.hide_render]\n"
            "for o in all_arms:\n"
            "    if orig_cam is None:\n"
            "        active_arms.append(o)\n"
            "        continue\n"
            "    bpts = [o.matrix_world @ pb.head for pb in o.pose.bones]\n"
            "    if not bpts:\n"
            "        continue\n"
            "    c0 = sum(bpts, Vector()) / len(bpts)\n"
            "    ndc = world_to_camera_view(sc, orig_cam, c0)\n"
            "    if ndc.z > 0.1 and -0.45 <= ndc.x <= 1.45 and -0.45 <= ndc.y <= 1.45:\n"
            "        active_arms.append(o)\n"
            "if not active_arms and all_arms:\n"
            "    if orig_cam is not None:\n"
            "        all_arms.sort(key=lambda o: (o.matrix_world.translation - orig_cam.matrix_world.translation).length)\n"
            "        active_arms = [all_arms[0]]\n"
            "    else:\n"
            "        active_arms = all_arms\n"
            "pts = []\n"
            "for o in active_arms:\n"
            "    for pb in o.pose.bones:\n"
            "        pts.append(o.matrix_world @ pb.head)\n"
            "        pts.append(o.matrix_world @ pb.tail)\n"
            "if pts:\n"
            "    cx = 0.5 * (min(p.x for p in pts) + max(p.x for p in pts))\n"
            "    cy = 0.5 * (min(p.y for p in pts) + max(p.y for p in pts))\n"
            "    cz = 0.5 * (min(p.z for p in pts) + max(p.z for p in pts))\n"
            "    span = max(1.8, max(max(p.x for p in pts)-min(p.x for p in pts), max(p.y for p in pts)-min(p.y for p in pts), max(p.z for p in pts)-min(p.z for p in pts)))\n"
            "else:\n"
            "    cx, cy, cz, span = 0.0, 0.0, 0.9, 2.2\n"
            "c = Vector((cx, cy, cz))\n"
            "d = min(4.2, span * 1.48)\n"
            # Hide architectural shells (walls/ceilings/blinds/curtains) that would block orbit cameras
            f"hk = [k.lower() for k in {hk_lit}]\n"
            "for o in bpy.data.objects:\n"
            "    if o.type != 'MESH':\n"
            "        continue\n"
            "    nl = o.name.lower()\n"
            "    if any(k in nl for k in hk):\n"
            "        o.hide_render = True\n"
            "        continue\n"
            "    # Also hide giant enclosing room/ceiling/floor boxes sitting above hero head\n"
            "    wbb = [o.matrix_world @ Vector(co) for co in o.bound_box]\n"
            "    min_z = min(v.z for v in wbb)\n"
            "    max_z = max(v.z for v in wbb)\n"
            "    if min_z > cz + 0.85:\n"
            "        o.hide_render = True\n"
            # Switch to bright diagnostic Workbench shading so dark indoor EEVEE scenes render crystal clear!
            "sc.render.engine = 'BLENDER_WORKBENCH'\n"
            "sc.display.shading.light = 'STUDIO'\n"
            "sc.display.shading.color_type = 'MATERIAL'\n"
            "sc.display.shading.show_cavity = True\n"
            "sc.display.shading.show_object_outline = False\n"
            "if sc.world is None:\n"
            "    sc.world = bpy.data.worlds.new('ORBIT_QA_WORLD')\n"
            "sc.world.use_nodes = False\n"
            "sc.world.color = (0.18, 0.19, 0.21)\n"
            "sc.view_settings.view_transform = 'Standard'\n"
            "sc.view_settings.exposure = 0.0\n"
            "cam = bpy.data.objects.new('ORBIT_QA_CAM', bpy.data.cameras.new('ORBIT_QA_CAM'))\n"
            "cam.data.lens = 30.0\n"
            "cam.data.clip_start = 0.05\n"
            "cam.data.clip_end = 100.0\n"
            "sc.collection.objects.link(cam)\n"
            "sc.camera = cam\n"
            "sc.render.resolution_x = 640\n"
            "sc.render.resolution_y = 360\n"
            "sc.render.resolution_percentage = 100\n"
            "sc.render.image_settings.file_format = 'JPEG'\n"
            "views = [\n"
            "    ('front_wide', c + Vector((0.0, -d, d * 0.35))),\n"
            "    ('top_down',   c + Vector((0.0, -0.25, d * 1.15))),\n"
            "    ('left_side',  c + Vector((-d, -d * 0.35, d * 0.35))),\n"
            "    ('right_side', c + Vector((d, -d * 0.35, d * 0.35))),\n"
            "]\n"
            "for vn, loc in views:\n"
            "    cam.location = loc\n"
            "    cam.rotation_mode = 'QUATERNION'\n"
            "    cam.rotation_quaternion = (c - loc).normalized().to_track_quat('-Z', 'Y')\n"
            f"    sc.render.filepath = f'{tmp_posix}/{{vn}}.jpg'\n"
            "    bpy.ops.render.render(write_still=True)\n"
        )
        with acquire_gpu_slot():
            subprocess.run(
                [blender_exe, "-b", "-y", os.path.abspath(blend_path), "--python-expr", inline_py],
                check=True,
                capture_output=True,
                env=blender_headless_env(),
            )
        tiles = []
        for vn in ("front_wide", "top_down", "left_side", "right_side"):
            im = cv2.imread(str(Path(tmpd) / f"{vn}.jpg"))
            if im is None:
                im = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.rectangle(im, (2, 2), (210, 28), (0, 0, 0), -1)
            cv2.putText(im, f"3D {vn} F{frame}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            tiles.append(im)
        grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
        cv2.imwrite(str(out_p), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return str(out_p)


def main():
    ap = argparse.ArgumentParser(description="Ultra-fast single-pass Blender Workbench preview & comparison stitcher")
    ap.add_argument("--source", required=True, help="Original MP4 video path")
    ap.add_argument("--blend", required=True, help="Blender .blend file path")
    ap.add_argument("--out-dir", required=True, help="Output directory for preview_1..N.jpg")
    ap.add_argument("--cuts", default="", help="Comma-separated 1-based cut start frames")
    ap.add_argument("--frames", default="", help="Explicit frames or start:end:step ranges (overrides --per-shot)")
    ap.add_argument("--per-shot", type=int, default=2, help="Representative frames per shot when --frames is omitted (default 2)")
    ap.add_argument("--max-frames", type=int, default=32, help="Max total preview frames (default 32)")
    ap.add_argument("--scale", type=int, default=35, help="Render resolution percentage (default 35 -> ~672x378)")
    ap.add_argument("--clahe", action="store_true", help="Force Gamma+LAB-CLAHE brightening on original frames")
    ap.add_argument("--closeups", action="store_true", help="Also emit 3x hero close-up comparison sheet")
    ap.add_argument("--orbit-3d", action="store_true", help="Also emit unobstructed 4-angle 3D full-body orbit QA sheet")
    ap.add_argument("--orbit-frame", type=int, default=0, help="Frame for --orbit-3d (0 = midpoint frame)")
    ap.add_argument("--no-grid", action="store_true", help="Disable (u,v) coordinate grid overlay")
    args = ap.parse_args()

    ff = find_ffmpeg()
    info = probe_video(ff, args.source)
    cuts = [int(x) for x in args.cuts.split(",") if x.strip().isdigit()]
    if args.frames.strip():
        frames = parse_frames_arg(args.frames, info["frames"])
    else:
        frames = choose_shot_frames(info["frames"], cuts, per_shot=args.per_shot, max_frames=args.max_frames)

    res = render_preview_sheets(
        source_mp4=args.source,
        blend_path=args.blend,
        out_dir=args.out_dir,
        sample_frames=frames,
        cuts=cuts,
        scale_pct=args.scale,
        force_clahe=args.clahe,
        emit_closeups=args.closeups,
        draw_grid=not args.no_grid,
    )
    if args.orbit_3d:
        of = args.orbit_frame if args.orbit_frame > 0 else max(1, info["frames"] // 2)
        res["orbit_3d_sheet"] = render_3d_orbit_sheet(args.blend, str(Path(args.out_dir) / "orbit_3d_4views.jpg"), frame=of)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("FAST_PREVIEW_OK")


if __name__ == "__main__":
    main()
