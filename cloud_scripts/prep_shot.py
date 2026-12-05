"""
prep_shot.py (V2.7)
Zero-Token Pre-Agent Shot Initializer (Local + Cloud RTX 4090 Workers).

Runs automatically BEFORE waking up `agy-worker` on each shot so the LLM spends ZERO tokens
and ZERO turns on boilerplate probing, cut detection, dark-scene brightening, frame extraction, or .blend setup:
  1. Validates `{id}` against `^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$`.
  2. Probes exact `width`, `height`, `fps`, `fps_base`, `frames`, `duration`, and `audio` via `compose_videos.py`.
  3. Normalizes/copies `staging/target/original.mp4`.
  4. Runs FFmpeg `scdet` scene-cut detection across the entire clip and records 1-based cut frames.
  5. Detects outdoor vs indoor atmosphere AND median luminance (`mean_luma`).
  6. Extracts up to 12 keyframes with `(u, v)` normalized coordinate grid (0.25/0.50/0.75 crosshairs) + `Frame F/N`
     into `_scratch/ref_grid_12f.png`.
     - V2.7 DARK-SCENE AUTO-CLAHE GUARD: Whenever `mean_luma < 65` (dark horror/night/underground clips),
       AUTOMATICALLY generates `_scratch/ref_grid_12f_bright.png` enhanced with Gamma 0.36 + LAB-CLAHE (clipLimit=2.5)
       so agents NEVER misread foreground/background depth order (e.g. mistaking a back-wall bookshelf for a foreground wall)!
     - Optional `--dense-range "start:end:step"` generates a high-density CLAHE-brightened forensic contact sheet
       for fast action, close combat, or corner-turn beats in 1 command.
  7. Generates the initial `staging/model_3d/{id}.blend` via `blender_kit.setup_workbench_scene(...)`
     locked to exact `W x H`, `fps / fps_base`, `1..N`, and studio shading (`indoor_clean` vs `outdoor_clean`).
  8. Writes `_scratch/shot_context.json` summarizing everything for the agent prompt.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from compose_videos import blender_headless_env, find_blender, find_ffmpeg, probe_video

ID_REGEX = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")


def compute_render_resolution_1080p(w: int, h: int) -> tuple[int, int]:
    """Ensure white-model render resolution is >= 1080p while preserving exact source aspect ratio."""
    even_w = w if w % 2 == 0 else w + 1
    even_h = h if h % 2 == 0 else h + 1
    if max(even_w, even_h) >= 1920:
        return even_w, even_h
    if even_w >= even_h:
        rw = 1920
        rh = int(round(1920.0 * even_h / float(even_w)))
        if rh % 2 != 0:
            rh += 1
        return rw, rh
    rh = 1920
    rw = int(round(1920.0 * even_w / float(even_h)))
    if rw % 2 != 0:
        rw += 1
    return rw, rh


def detect_scene_cuts(ff: str, video_path: str, effective_fps: float, total_frames: int) -> list[int]:
    """
    V4.0 Multi-Signal Temporal-Persistence Shot Cut Detector:
    Combines 4x4 spatial HSV histogram L1 + grayscale MAD + temporal persistence ratio
    (`span_h / max(pre_h, post_h, 0.25) >= 1.55`) with FFmpeg `scdet`, catching subtle same-room
    angle cuts (e.g. Kingsman F121) while rejecting fast foreground hand wipes / whip pans!
    """
    cuts = {1}
    # Pass 1: OpenCV 4x4 spatial HSV + temporal persistence detector
    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        feats = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            small = cv2.resize(fr, (160, 90))
            g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            gh, gw = 90 // 4, 160 // 4
            hists = []
            for r in range(4):
                for c in range(4):
                    patch = hsv[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                    hi = cv2.calcHist([patch], [0, 1], None, [12, 6], [0, 180, 0, 256])
                    cv2.normalize(hi, hi, alpha=1.0, norm_type=cv2.NORM_L1)
                    hists.append(hi.flatten())
            feats.append((g, np.concatenate(hists)))
        cap.release()

        n = len(feats)

        def _pdiff(i, j):
            g1, h1 = feats[i]
            g2, h2 = feats[j]
            return float(np.mean(np.abs(g1 - g2))), float(np.mean(np.abs(h1 - h2))) * 100.0

        last_cut = 1
        for i in range(1, n):
            fn = i + 1
            mad1, hl1 = _pdiff(i - 1, i)
            if mad1 < 22.0 or hl1 < 0.78:
                continue
            pre_idx = max(0, i - 3)
            post_idx = min(n - 1, i + 3)
            mad_span, hl1_span = _pdiff(pre_idx, post_idx)
            _, pre_h = _pdiff(max(0, i - 4), i - 1)
            _, post_h = _pdiff(i, min(n - 1, i + 4))
            pers_ratio = hl1_span / max(pre_h, post_h, 0.25)
            if mad_span >= 24.0 and hl1_span >= 0.85 and pers_ratio >= 1.55 and (fn - last_cut) >= 6:
                cuts.add(fn)
                last_cut = fn
    except Exception:
        pass

    # Pass 2: High-confidence FFmpeg scdet union (only strong cuts >= 18 that aren't within 5f of existing)
    res = subprocess.run(
        [ff, "-hide_banner", "-i", video_path, "-vf", "scdet=threshold=18:sc_pass=1", "-an", "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    for m in re.finditer(r"lavfi\.scd\.time:\s*([0-9.]+)", res.stderr):
        sec = float(m.group(1))
        fno = max(1, min(total_frames, int(round(sec * effective_fps)) + 1))
        if fno > 3 and all(abs(fno - c) >= 6 for c in cuts):
            cuts.add(fno)
    return sorted(cuts)


def clahe_brighten_bgr(bgr, gamma: float = 0.36, clip_limit: float = 2.5):
    """Heavy shadow-lifting Gamma + LAB-CLAHE enhancer for dark horror/night/bunker clips."""
    import cv2
    import numpy as np

    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    g = cv2.LUT(bgr, lut)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def build_clahe_grid_cv(
    video_path: str,
    out_png: Path,
    sample_frames: list[int],
    total_frames: int,
    cuts: list[int],
    cols: int = 4,
    tile_w: int = 480,
    brighten: bool = True,
) -> bool:
    """Fast OpenCV+PIL grid builder with (u, v) 25%/50%/75% crosshairs and optional Gamma 0.36 + LAB-CLAHE."""
    try:
        import cv2
        from PIL import Image, ImageDraw
    except Exception:
        return False

    cap = cv2.VideoCapture(video_path)
    want = set(sample_frames)
    max_f = max(sample_frames) if sample_frames else 1
    grabbed = {}
    idx = 1
    while idx <= max_f:
        ok, fr = cap.read()
        if not ok:
            break
        if idx in want:
            grabbed[idx] = clahe_brighten_bgr(fr) if brighten else fr
        idx += 1
    cap.release()
    if not grabbed:
        return False

    first = next(iter(grabbed.values()))
    sh, sw = first.shape[:2]
    tw = int(tile_w)
    th = max(180, int(round(tw * sh / max(1, sw))))
    if th % 2 != 0:
        th += 1

    valid = [f for f in sample_frames if f in grabbed]
    c_use = min(cols, len(valid))
    rows = (len(valid) + c_use - 1) // c_use
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (c_use * tw, rows * (th + 22)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    cut_set = set(cuts)

    for k, fn in enumerate(valid):
        ox, oy = (k % c_use) * tw, (k // c_use) * (th + 22)
        tag = f"F{fn:03d}/{total_frames}" + (" [CUT]" if fn in cut_set and fn > 1 else "") + (" [CLAHE]" if brighten else "")
        draw.text((ox + 6, oy + 3), tag, fill=(255, 240, 90) if brighten else (110, 255, 150))
        im = Image.fromarray(cv2.cvtColor(grabbed[fn], cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
        idraw = ImageDraw.Draw(im)
        for frac, col in ((0.25, (220, 220, 220)), (0.50, (80, 240, 255)), (0.75, (220, 220, 220))):
            gx, gy = int(round(tw * frac)), int(round(th * frac))
            idraw.line([(gx, 0), (gx, th)], fill=col, width=1)
            idraw.line([(0, gy), (tw, gy)], fill=col, width=1)
        sheet.paste(im, (ox, oy + 22))
    sheet.save(str(out_png))
    return True


def build_reference_grid(ff: str, video_path: str, out_png: Path, src_info: dict, cuts: list[int]) -> list[int]:
    """Build a 4x3 (up to 12 frames) contact sheet with normalized (u,v) rule lines & Frame k/N labels (20x faster single-pass OpenCV!)."""
    n = src_info["frames"]
    uniform = [max(1, min(n, round(1 + i * (n - 1) / 11.0))) for i in range(12)]
    merged = sorted(set(cuts + uniform))
    if len(merged) > 12:
        keep = list(cuts[:6])
        for f in uniform:
            if len(keep) >= 12:
                break
            if f not in keep:
                keep.append(f)
        sample_frames = sorted(keep[:12])
    else:
        sample_frames = merged

    if build_clahe_grid_cv(video_path, out_png, sample_frames, n, cuts, cols=4, tile_w=480, brighten=False):
        return sample_frames

    tw = 480
    th = max(270, int(round(tw * src_info["height"] / max(1, src_info["width"]))))
    if th % 2 != 0:
        th += 1

    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpd:
        tiles = []
        for idx, fno in enumerate(sample_frames):
            tile_p = os.path.join(tmpd, f"tile_{idx:02d}.png")
            is_cut = " [CUT]" if (fno in cuts and fno > 1) else ""
            vf = (
                f"select='eq(n\\,{fno - 1})',scale={tw}:{th},"
                f"drawgrid=width={tw // 4}:height={th // 4}:thickness=1:color=white@0.28,"
                f"drawbox=x={tw // 2}:y=0:w=1:h={th}:color=cyan@0.55:t=fill,"
                f"drawbox=x=0:y={th // 2}:w={tw}:h=1:color=cyan@0.55:t=fill,"
                f"drawtext=text='F {fno}/{n}{is_cut}':x=8:y=8:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.7"
            )
            subprocess.run(
                [ff, "-y", "-i", video_path, "-vf", vf, "-frames:v", "1", tile_p],
                check=True,
                capture_output=True,
            )
            tiles.append(tile_p)

        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        while len(tiles) < cols * rows:
            tiles.append(tiles[-1])

        inputs = []
        for tp in tiles:
            inputs += ["-i", tp]
        in_tags = "".join(f"[{i}:v]" for i in range(len(tiles)))
        layout = "|".join(
            f"{'0' if c == 0 else '+'.join(['w0'] * c)}_{'0' if r == 0 else '+'.join(['h0'] * r)}"
            for r in range(rows) for c in range(cols)
        )
        subprocess.run(
            [ff, "-y"] + inputs + [
                "-filter_complex", f"{in_tags}xstack=inputs={len(tiles)}:layout={layout}[out]",
                "-map", "[out]", "-frames:v", "1", str(out_png),
            ],
            check=True,
            capture_output=True,
        )
    return sample_frames


def detect_scene_atmosphere(ff: str, video_path: str, total_frames: int) -> dict:
    """Auto-detect outdoor sky vs indoor studio, median luminance (`mean_luma`), and dark-scene flag."""
    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(video_path)
        samples = [max(0, min(total_frames - 1, int(round(i * (total_frames - 1) / 5.0)))) for i in range(6)]
        top_pixels = []
        full_lumas = []
        idx = 0
        sset = set(samples)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if idx in sset:
                h = fr.shape[0]
                top_pixels.append(fr[: max(1, h // 4), :, :])
                gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                full_lumas.append(float(np.mean(gray)))
            idx += 1
        cap.release()
        mean_luma = round(float(np.mean(full_lumas)), 1) if full_lumas else 100.0
        is_dark = mean_luma < 65.0
        if top_pixels:
            cat = np.concatenate([p.reshape(-1, 3) for p in top_pixels], axis=0)
            b, g, r = np.median(cat[:, 0]), np.median(cat[:, 1]), np.median(cat[:, 2])
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            is_outdoor = (lum > 105.0) or (b > r + 15.0 and lum > 80.0)
            if is_outdoor:
                sr, sg, sb = (0.35 * r + 0.65 * 161.0) / 255.0, (0.35 * g + 0.65 * 192.0) / 255.0, (0.35 * b + 0.65 * 211.0) / 255.0

                def s2l(c):
                    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

                return {
                    "recommended_style": "outdoor_clean",
                    "bg_rgb_linear": [round(s2l(sr), 4), round(s2l(sg), 4), round(s2l(sb), 4)],
                    "mean_luma": mean_luma,
                    "is_dark_scene": is_dark,
                }
            return {
                "recommended_style": "indoor_clean",
                "bg_rgb_linear": [0.20, 0.215, 0.235],
                "mean_luma": mean_luma,
                "is_dark_scene": is_dark,
            }
    except Exception:
        pass
    return {
        "recommended_style": "outdoor_clean",
        "bg_rgb_linear": [0.356, 0.527, 0.651],
        "mean_luma": 100.0,
        "is_dark_scene": False,
    }


def main():
    ap = argparse.ArgumentParser(description="Zero-token shot initializer before launching agent")
    ap.add_argument("--source", required=True, help="Raw input video clip")
    ap.add_argument("--staging", help="Staging root directory")
    ap.add_argument("--scratch", required=True, help="Scratch directory for reference grid & JSON")
    ap.add_argument("--id", help="Permanent base package ID")
    ap.add_argument(
        "--dense-range",
        default="",
        help="Optional 'start:end:step' (1-based) to ONLY extract a CLAHE-brightened forensic strip (e.g. '1:72:2')",
    )
    ap.add_argument("--tier", default="", help="Optional manual tier override: G1|G2|G3|G4")
    ap.add_argument("--classify-only", action="store_true", help="Only run cut detection + CV truth + 4-tier auto-classification without initializing Blender")
    args = ap.parse_args()

    ff = find_ffmpeg()
    scratch = Path(args.scratch).resolve()
    scratch.mkdir(parents=True, exist_ok=True)

    # Standalone fast forensic CLAHE strip mode (for checking dark corner turns / slaps / fast motion!)
    if args.dense_range:
        parts = [int(x) for x in args.dense_range.split(":")]
        if len(parts) != 3:
            raise SystemExit("--dense-range must be 'start:end:step', e.g. '1:72:2'")
        s0, s1, st = parts
        src_info = probe_video(ff, args.source)
        n = src_info["frames"]
        flist = [f for f in range(max(1, s0), min(n, s1) + 1, max(1, st))]
        out_p = scratch / f"dense_clahe_F{s0:03d}_F{s1:03d}_s{st}.jpg"
        ok = build_clahe_grid_cv(args.source, out_p, flist, n, [], cols=3, tile_w=560, brighten=True)
        if not ok:
            raise SystemExit("Failed to generate CLAHE grid (ensure cv2 & PIL are installed).")
        print(f"DENSE_CLAHE_OK: {out_p}")
        return

    if args.classify_only:
        src_info = probe_video(ff, args.source)
        cuts = detect_scene_cuts(ff, args.source, src_info["effective_fps"], src_info["frames"])
        import cv_extract_truth as cet
        cv_res = cet.extract_video_truth(args.source, scratch, cuts=cuts, pose_stride=3, emit_forensic_sheets=False, override_tier=args.tier)
        out_cls = {
            "source": str(Path(args.source).resolve()),
            "cuts": cuts,
            "tier_profile": cv_res.get("tier_profile", {}),
        }
        print(json.dumps(out_cls, ensure_ascii=False, indent=2))
        print("CLASSIFY_TIER_OK")
        return

    if not (args.staging and args.id):
        raise SystemExit("--staging and --id are required unless --dense-range is set.")

    shot_id = args.id.strip()
    if not ID_REGEX.match(shot_id):
        raise ValueError(f"Invalid shot_id '{shot_id}': must match ^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")

    staging = Path(args.staging).resolve()
    for d in ("comparison", "target", "white_model", "model_3d", "meta"):
        (staging / d).mkdir(parents=True, exist_ok=True)

    blender_exe = find_blender()
    src_info = probe_video(ff, args.source)

    w, h = src_info["width"], src_info["height"]
    even_w = w if w % 2 == 0 else w + 1
    even_h = h if h % 2 == 0 else h + 1
    orig_out = staging / "target" / "original.mp4"
    src_ext = Path(args.source).suffix.lower()
    audio_codec = (src_info["audio"]["codec"] or "").lower()

    if src_ext == ".mp4" and even_w == w and even_h == h and (not src_info["audio"]["has_audio"] or audio_codec == "aac"):
        if Path(args.source).resolve() != orig_out:
            if orig_out.exists():
                os.chmod(orig_out, 0o666)
            shutil.copy2(args.source, orig_out)
            os.chmod(orig_out, 0o666)
    else:
        cmd_norm = [
            ff, "-y", "-i", args.source,
            "-vf", f"scale={even_w}:{even_h}",
            "-c:v", "libx264", "-crf", "16", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ]
        if src_info["audio"]["has_audio"]:
            cmd_norm += ["-c:a", "aac", "-b:a", "256k", "-ar", "44100"]
        else:
            cmd_norm += ["-an"]
        cmd_norm += ["-movflags", "+faststart", str(orig_out)]
        subprocess.run(cmd_norm, check=True, capture_output=True)
        src_info = probe_video(ff, str(orig_out))
        even_w, even_h = src_info["width"], src_info["height"]

    cuts = detect_scene_cuts(ff, str(orig_out), src_info["effective_fps"], src_info["frames"])
    atmo = detect_scene_atmosphere(ff, str(orig_out), src_info["frames"])
    ref_grid = scratch / "ref_grid_12f.png"
    sampled_frames = build_reference_grid(ff, str(orig_out), ref_grid, src_info, cuts)

    # V2.7 Auto-CLAHE Brightened Reference Grid for Dark Scenes
    bright_grid_path = ""
    if atmo.get("is_dark_scene"):
        bg_out = scratch / "ref_grid_12f_bright.png"
        if build_clahe_grid_cv(str(orig_out), bg_out, sampled_frames, src_info["frames"], cuts, cols=4, tile_w=480, brighten=True):
            bright_grid_path = str(bg_out)

    # V5.0 Zero-Token CV Ground-Truth Extraction + Automatic 4-Tier Classification (G1/G2/G3/G4!)
    cv_summary = {}
    try:
        import cv_extract_truth as cet
        cv_res = cet.extract_video_truth(
            str(orig_out), scratch, cuts=cuts, pose_stride=3, emit_forensic_sheets=True, override_tier=args.tier
        )
        cv_summary = {
            "tier_profile": cv_res.get("tier_profile", {}),
            "cv_truth_json": str(scratch / "cv_truth.json"),
            "cv_pose_truth_jpg": cv_res.get("pose_overlay_jpg", ""),
            "forensic_auto_sheets": cv_res.get("forensic_auto_sheets", []),
            "cv_shots": cv_res.get("shots", []),
        }
    except Exception as exc:
        cv_summary = {"cv_truth_error": str(exc)}

    blend_out = staging / "model_3d" / f"{shot_id}.blend"
    scripts_dir = Path(__file__).resolve().parent.as_posix()
    bg_lit = tuple(atmo["bg_rgb_linear"])
    ren_w, ren_h = compute_render_resolution_1080p(even_w, even_h)
    ao_style = "outdoor_soft_ao" if str(atmo["recommended_style"]).startswith("outdoor") else "indoor_soft_ao"
    init_expr = (
        f"import sys, bpy; sys.path.insert(0, '{scripts_dir}'); import blender_kit as bk; "
        f"bk.setup_soft_ao_scene(width={ren_w}, height={ren_h}, fps={src_info['fps']}, "
        f"fps_base={src_info['fps_base']}, frame_start=1, frame_end={src_info['frames']}, "
        f"style={ao_style!r}, bg_color={bg_lit!r}, samples=8); "
        f"bpy.ops.wm.save_as_mainfile(filepath='{blend_out.as_posix()}')"
    )
    subprocess.run(
        [blender_exe, "-b", "-y", "--factory-startup", "--python-expr", init_expr],
        check=True,
        capture_output=True,
        env=blender_headless_env(),
    )

    ctx = {
        "shot_id": shot_id,
        "original_mp4": str(orig_out),
        "initial_blend": str(blend_out),
        "ref_grid_12f_png": str(ref_grid),
        "ref_grid_12f_bright_png": bright_grid_path,
        "is_dark_scene": bool(atmo.get("is_dark_scene", False)),
        "mean_luma": atmo.get("mean_luma", 100.0),
        "sampled_frames": sampled_frames,
        "detected_cut_start_frames": cuts,
        "recommended_style": atmo["recommended_style"],
        "bg_rgb_linear": atmo["bg_rgb_linear"],
        "video_spec": src_info,
        **cv_summary,
    }
    ctx_path = scratch / "shot_context.json"
    ctx_path.write_text(json.dumps(ctx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ctx, ensure_ascii=False, indent=2))
    print("PREP_SHOT_OK")


if __name__ == "__main__":
    main()
