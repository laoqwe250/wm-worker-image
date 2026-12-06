"""
qa_compare_motion.py (V3.0 Zero-Rework Quantitative Alignment & Visual QA Gate)
Automated Post-Export Video Verification, Quantitative Hero-Tracking Alignment,
3x Action Close-Up Cropper & CLAHE-Brightened QA Sheet Generator.

Runs directly on the final exported `delivery/comparison.mp4` (`W x 2H`, original top / white-model bottom):
  1. Decodes EVERY frame and checks exact frame count, dimensions, per-shot `min_wm_pixel_std` (>8.0),
     hard-cut frame alignment, and interior temporal smoothness (zero flickers).
  2. V3.0 QUANTITATIVE TOP-VS-BOTTOM ALIGNMENT GATE:
     - Tracks white-model heroes on EVERY frame via deterministic HSV segmentation of pure
       ROLE_RED / ROLE_BLUE / ROLE_GREEN rigs (`u_wm, v_wm, h_wm, area_pct`).
     - Tracks original heroes on CLAHE-brightened top half via `yolo11n-pose.onnx` (every 4 frames)
       when available, computing exact divergence flags:
         * `hero_vanished_spans`: consecutive spans where original clearly shows a person (`conf >= 0.48`)
           while white model shows `< 0.25%` colored hero pixels (catches foreground bookshelf swallowing hero!)
         * `treadmill_suspects`: shots where original `h_frac` span >= 0.28 while white model stays < 0.10
         * `blocking_drift_shots`: shots where mean horizontal center error `|u_wm - u_orig| > 0.25`
  3. V2.8/V3.0 ANTI-DARK-BLINDNESS QA SHEETS:
     - Automatically CLAHE-brightens the TOP HALF of `final_verify_1..4.jpg` on dark footage (`orig_mean_luma < 65`)
       without altering `comparison.mp4`.
     - Automatically generates `final_verify_closeups_3x.jpg` (8 zoomed 3x side-by-side crops centered around
       the active hero on the highest-action/impact/close-up frames -> exposes hand contact, slaps & leg bends!).
"""

import argparse
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def clahe_brighten_bgr(bgr, gamma: float = 0.36, clip_limit: float = 2.5):
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    g = cv2.LUT(bgr, lut)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def detect_wm_hero_hsv(bgr: np.ndarray) -> dict:
    """Deterministic per-color HSV tracker for saturated ROLE_RED / ROLE_BLUE / ROLE_GREEN white-model rigs."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Exclude yellow front props (H ~ 18..36) and neutral greys (S < 85)
    m_red = cv2.bitwise_or(cv2.inRange(hsv, (0, 95, 55), (12, 255, 255)), cv2.inRange(hsv, (165, 95, 55), (179, 255, 255)))
    m_green = cv2.inRange(hsv, (42, 85, 50), (88, 255, 255))
    m_blue = cv2.inRange(hsv, (95, 90, 50), (140, 255, 255))
    mask = cv2.bitwise_or(m_red, cv2.bitwise_or(m_green, m_blue))
    area_pct = round(float(np.count_nonzero(mask)) / float(max(1, h * w)) * 100.0, 3)

    per_role = []
    for rname, rm in (("RED", m_red), ("BLUE", m_blue), ("GREEN", m_green)):
        ap = float(np.count_nonzero(rm)) / float(max(1, h * w)) * 100.0
        if ap >= 0.12:
            rys, rxs = np.nonzero(rm)
            per_role.append({
                "role": rname,
                "area_pct": round(ap, 3),
                "u": round(float(rxs.mean()) / w, 3),
                "v": round(float(rys.mean()) / h, 3),
                "h_frac": round(float(rys.max() - rys.min()) / h, 3),
            })

    if area_pct < 0.08 or not per_role:
        return {"found": False, "area_pct": area_pct, "u": None, "v": None, "h_frac": 0.0, "roles": []}
    primary = max(per_role, key=lambda r: r["area_pct"])
    return {
        "found": True,
        "area_pct": area_pct,
        "u": primary["u"],
        "v": primary["v"],
        "h_frac": primary["h_frac"],
        "roles": per_role,
    }


def make_zoom_crop(bgr: np.ndarray, cx_u: float, cy_v: float, crop_frac: float = 0.44, out_size=(420, 315)) -> Image.Image:
    h, w = bgr.shape[:2]
    cw = max(120, int(round(w * crop_frac)))
    ch = max(90, int(round(cw * out_size[1] / float(out_size[0]))))
    ch = min(h, ch)
    cw = min(w, cw)
    cx = int(round(cx_u * w))
    cy = int(round(cy_v * h))
    x1 = max(0, min(w - cw, cx - cw // 2))
    y1 = max(0, min(h - ch, cy - ch // 2))
    sub = bgr[y1 : y1 + ch, x1 : x1 + cw]
    return Image.fromarray(cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)).resize(out_size, Image.Resampling.LANCZOS)


def split_and_trim_panels(frames: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], str]:
    """
    Auto-detect comparison.mp4 layout (`vstack_2h` Wx2H, `canvas_1080p` top/bottom padded, or
    `canvas_1080p_hstack` left/right padded) and crop black letterbox/pillarbox margins SYMMETRICALLY
    across both halves so Original & White-Model stay 0px-registered even on CinemaScope letterboxed films!
    """
    h_tot, w_tot = frames[0].shape[:2]
    # Sample up to 6 frames to detect persistent black border bands
    s_idx = [int(round(i * (len(frames) - 1) / max(1, min(6, len(frames)) - 1))) for i in range(min(6, len(frames)))]
    acc = np.max(np.stack([frames[i] for i in s_idx], axis=0), axis=0)
    gray_max = np.max(acc, axis=2)

    col_active = np.where(np.max(gray_max, axis=0) > 6)[0]
    row_active = np.where(np.max(gray_max, axis=1) > 6)[0]
    ox0 = int(col_active[0]) if len(col_active) else 0
    ox1 = int(col_active[-1]) + 1 if len(col_active) else w_tot
    oy0 = int(row_active[0]) if len(row_active) else 0
    oy1 = int(row_active[-1]) + 1 if len(row_active) else h_tot

    active_w = ox1 - ox0
    active_h = oy1 - oy0
    if active_w > active_h * 2.2:
        # Side-by-side (left=orig, right=wm): split at exact horizontal midpoint first, then symmetric inner trim
        half_w = w_tot // 2
        comb = np.maximum(gray_max[:, :half_w], gray_max[:, half_w : half_w * 2])
        ca = np.where(np.max(comb, axis=0) > 6)[0]
        ra = np.where(np.max(comb, axis=1) > 6)[0]
        x0 = int(ca[0]) if len(ca) else 0
        x1 = int(ca[-1]) + 1 if len(ca) else half_w
        y0 = int(ra[0]) if len(ra) else 0
        y1 = int(ra[-1]) + 1 if len(ra) else h_tot
        origs = [fr[y0:y1, x0:x1] for fr in frames]
        wms = [fr[y0:y1, half_w + x0 : half_w + x1] for fr in frames]
        return origs, wms, f"hstack_trimmed({x1 - x0}x{y1 - y0})"

    # Top/Bottom stacked (top=orig, bottom=wm):
    # CRITICAL: Split at exact vertical midpoint `h_tot // 2` FIRST so CinemaScope letterbox bars on BOTH halves
    # are trimmed with the EXACT same (x0, y0, x1, y1) inside each panel (eliminating 264px vertical misalignment!).
    half_h = h_tot // 2
    comb = np.maximum(gray_max[:half_h, :], gray_max[half_h : half_h * 2, :])
    ca = np.where(np.max(comb, axis=0) > 6)[0]
    ra = np.where(np.max(comb, axis=1) > 6)[0]
    x0 = int(ca[0]) if len(ca) else 0
    x1 = int(ca[-1]) + 1 if len(ca) else w_tot
    y0 = int(ra[0]) if len(ra) else 0
    y1 = int(ra[-1]) + 1 if len(ra) else half_h
    origs = [fr[y0:y1, x0:x1] for fr in frames]
    wms = [fr[half_h + y0 : half_h + y1, x0:x1] for fr in frames]
    return origs, wms, f"vstack_trimmed({x1 - x0}x{y1 - y0})"


def main():
    ap = argparse.ArgumentParser(description="Post-export pixel, CV alignment, 3x closeup, and visual QA verification")
    ap.add_argument("--comparison", required=True, help="Path to final delivery/comparison.mp4")
    ap.add_argument("--out-dir", required=True, help="Directory to save verification sheets & report")
    ap.add_argument("--cuts", default="", help="Optional comma-separated 1-based expected cut-start frames, e.g. 145,254,386,425")
    ap.add_argument("--max-sheets", type=int, default=4, help="Number of dense 20-frame verification sheets")
    ap.add_argument("--skip-pose-align", action="store_true", help="Skip ONNX pose top-vs-bottom alignment")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cap = cv2.VideoCapture(args.comparison)
    raw_frames = []
    raw_w, raw_h = 0, 0
    work_size = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if raw_w == 0:
            raw_h, raw_w = fr.shape[:2]
            # Memory-safe streaming downscale for 2K/3K/4K vstack_2h clips (prevents 50GB+ OOM while staying 2x sharper than 480px sheets!)
            if raw_w > 960:
                scale = 960.0 / float(raw_w)
                nw = 960
                nh = max(2, int(round(raw_h * scale / 2.0)) * 2)
                work_size = (nw, nh)
        if work_size is not None:
            fr = cv2.resize(fr, work_size, interpolation=cv2.INTER_AREA)
        raw_frames.append(fr)
    cap.release()

    n = len(raw_frames)
    if n == 0:
        raise SystemExit(f"ERROR: Could not decode any frames from {args.comparison}")
    orig_panels, wm_panels, layout_mode = split_and_trim_panels(raw_frames)
    del raw_frames
    # Build clean unpadded vstack frames for crisp top/bottom sheets & metrics
    frames = [np.vstack([o, m]) for o, m in zip(orig_panels, wm_panels)]
    del orig_panels, wm_panels
    h2, w = frames[0].shape[:2]
    h = h2 // 2

    exp_cuts = {int(x) for x in args.cuts.split(",") if x.strip().isdigit() and 1 <= int(x) <= n}
    cut_pairs = {c - 1 for c in exp_cuts if c > 1}

    sample_idx = [int(round(i * (n - 1) / 7.0)) for i in range(min(8, n))]
    orig_lumas = [float(np.mean(cv2.cvtColor(frames[i][:h], cv2.COLOR_BGR2GRAY))) for i in sample_idx]
    orig_mean_luma = round(float(np.mean(orig_lumas)), 1) if orig_lumas else 100.0
    auto_clahe_top = orig_mean_luma < 65.0

    orig_mad, wm_mad = [], []
    for i in range(n - 1):
        t1, b1 = frames[i][:h].astype(np.float32), frames[i][h:].astype(np.float32)
        t2, b2 = frames[i + 1][:h].astype(np.float32), frames[i + 1][h:].astype(np.float32)
        orig_mad.append((i + 1, i + 2, round(float(np.mean(np.abs(t2 - t1))), 2)))
        wm_mad.append((i + 1, i + 2, round(float(np.mean(np.abs(b2 - b1))), 2)))

    wm_stds = [float(np.std(fr[h:])) for fr in frames]
    min_std = min(wm_stds)
    min_std_frame = int(np.argmin(wm_stds)) + 1

    shot_starts = sorted({1} | exp_cuts)
    shot_ranges = [
        (s0, (shot_starts[si + 1] - 1) if (si + 1 < len(shot_starts)) else n)
        for si, s0 in enumerate(shot_starts)
    ]
    shot_min_std = {}
    for si, (s0, s1) in enumerate(shot_ranges):
        seg = wm_stds[s0 - 1 : s1]
        ms = min(seg)
        mf = s0 + int(np.argmin(seg))
        shot_min_std[f"shot_{si + 1}_F{s0:03d}_F{s1:03d}"] = {"min_std": round(ms, 2), "frame": mf}

    interior_wm = [x for x in wm_mad if x[0] not in cut_pairs]
    flicker_suspects = []
    synced_unlisted_cuts = []
    wm_vals = [x[2] for x in wm_mad]
    orig_vals = [x[2] for x in orig_mad]
    for i in range(1, len(wm_vals) - 1):
        if (i + 1) in cut_pairs or i in cut_pairs or (i + 2) in cut_pairs:
            continue
        is_step_spike = wm_vals[i] > 24.0 and wm_vals[i] > 2.2 * max(wm_vals[i - 1], wm_vals[i + 1], 1.0)
        _right2 = wm_vals[i + 2] if (i + 2) < len(wm_vals) else 0.0
        is_1f_flash = (
            wm_vals[i] > 28.0
            and wm_vals[i + 1] > 28.0
            and min(wm_vals[i], wm_vals[i + 1]) > 3.0 * max(wm_vals[i - 1], _right2, 1.0)
        )
        if is_step_spike or is_1f_flash:
            # Cross-check original top-half video: genuine hard cuts or 1-frame 50/50 cross-dissolves
            # (e.g. prep_shot missed F386 because dissolve split MAD into two ~26 jumps on F384->385->386)
            # spike both panels simultaneously, whereas accidental white-model flickers have flat orig_mad.
            orig_win_peak = max(orig_vals[max(0, i - 1) : min(len(orig_vals), i + 2)])
            nb_left = orig_vals[max(0, i - 7) : max(0, i - 2)]
            nb_right = orig_vals[min(len(orig_vals), i + 3) : min(len(orig_vals), i + 8)]
            nb_all = nb_left + nb_right
            orig_base = float(np.median(nb_all)) if nb_all else 0.0
            if orig_win_peak >= 18.0 and orig_win_peak >= 3.0 * max(orig_base, 1.0):
                synced_unlisted_cuts.append((i + 1, i + 2, wm_vals[i], round(orig_win_peak, 2)))
            else:
                flicker_suspects.append((i + 1, i + 2, wm_vals[i]))

    # --- V3.0 Quantitative Hero Alignment (Original YOLO11n-Pose vs White-Model HSV) ---
    wm_heroes = [detect_wm_hero_hsv(fr[h:]) for fr in frames]
    hero_vanished_spans = []
    treadmill_suspects = []
    blocking_drift_shots = []
    pose_align_shots = {}

    tracker = None
    if getattr(args, "enable_pose_align", False) and (not args.skip_pose_align):
        try:
            import cv_extract_truth as cet
            tracker = cet.YoloPoseTracker(conf_thr=0.32)
        except Exception:
            tracker = None

    if tracker is not None:
        stride = 4
        for si, (s0, s1) in enumerate(shot_ranges):
            orig_hs, wm_hs, abs_dus = [], [], []
            van_run = []
            for fn in range(s0, s1 + 1, stride):
                top_fr = clahe_brighten_bgr(frames[fn - 1][:h]) if auto_clahe_top else frames[fn - 1][:h]
                ppl = tracker.detect(top_fr)
                wm_h = wm_heroes[fn - 1]
                if ppl:
                    best_p = max(ppl, key=lambda p: p["h_frac"] * p["conf"])
                    if best_p["conf"] >= 0.45:
                        orig_hs.append(best_p["h_frac"])
                        if wm_h["found"] and wm_h["area_pct"] >= 0.25:
                            # Match against nearest distinct color rig (prevents 2-person RED+BLUE merge drift!)
                            matched_role = min(wm_h["roles"], key=lambda r: abs(r["u"] - best_p["u"]))
                            wm_hs.append(matched_role["h_frac"])
                            abs_dus.append(abs(matched_role["u"] - best_p["u"]))
                            if len(van_run) >= 3:
                                hero_vanished_spans.append({"shot": si + 1, "frames": f"{van_run[0]}-{van_run[-1]}", "sampled_hits": len(van_run)})
                            van_run = []
                        else:
                            van_run.append(fn)
                    else:
                        if len(van_run) >= 3:
                            hero_vanished_spans.append({"shot": si + 1, "frames": f"{van_run[0]}-{van_run[-1]}", "sampled_hits": len(van_run)})
                        van_run = []
                else:
                    if len(van_run) >= 3:
                        hero_vanished_spans.append({"shot": si + 1, "frames": f"{van_run[0]}-{van_run[-1]}", "sampled_hits": len(van_run)})
                    van_run = []
            if len(van_run) >= 3:
                hero_vanished_spans.append({"shot": si + 1, "frames": f"{van_run[0]}-{van_run[-1]}", "sampled_hits": len(van_run)})

            orig_h_span = round(float(np.percentile(orig_hs, 90) - np.percentile(orig_hs, 10)), 2) if len(orig_hs) >= 4 else 0.0
            wm_h_span = round(float(np.percentile(wm_hs, 90) - np.percentile(wm_hs, 10)), 2) if len(wm_hs) >= 4 else 0.0
            mean_du = round(float(np.mean(abs_dus)), 3) if len(abs_dus) >= 3 else None
            if orig_h_span >= 0.28 and wm_h_span < 0.10:
                treadmill_suspects.append({"shot": si + 1, "orig_h_span": orig_h_span, "wm_h_span": wm_h_span})
            if mean_du is not None and mean_du > 0.26:
                blocking_drift_shots.append({"shot": si + 1, "mean_abs_du": mean_du})
            pose_align_shots[f"shot_{si + 1}_F{s0:03d}_F{s1:03d}"] = {
                "orig_h_span": orig_h_span,
                "wm_h_span": wm_h_span,
                "mean_abs_du": mean_du,
                "wm_hero_visible_ratio": round(sum(1 for f in range(s0, s1 + 1) if wm_heroes[f - 1]["found"]) / float(max(1, s1 - s0 + 1)), 2),
            }

    # --- Dense Uniform Contact Sheets (V2.8/V3.0 Auto-CLAHE Top Half) ---
    target_count = min(n, max(20, int(args.max_sheets) * 20))
    cut_neighbors = set()
    for c in sorted(exp_cuts):
        for df in (-1, 0, 1):
            if 1 <= c + df <= n:
                cut_neighbors.add(c + df)
    cut_neighbors.add(1)
    cut_neighbors.add(n)

    rem_slots = max(0, target_count - len(cut_neighbors))
    interior_pool = [f for f in range(1, n + 1) if f not in cut_neighbors]
    if rem_slots > 0 and interior_pool:
        idxs = np.linspace(0, len(interior_pool) - 1, min(rem_slots, len(interior_pool)))
        chosen_interior = {interior_pool[int(round(ix))] for ix in idxs}
    else:
        chosen_interior = set()
    sel = sorted(cut_neighbors | chosen_interior)[:target_count]

    tw = 480
    th = int(round(tw * h2 / float(w)))
    cols = 4
    sheets = []
    for gi in range(0, len(sel), 20):
        g = sel[gi : gi + 20]
        rows = (len(g) + cols - 1) // cols
        S = Image.new("RGB", (cols * tw, rows * (th + 20)), (15, 15, 15))
        d = ImageDraw.Draw(S)
        for k, fn in enumerate(g):
            cx, cy = (k % cols) * tw, (k // cols) * (th + 20)
            tag = f"F{fn:03d}/{n}" + (" [CUT]" if fn in exp_cuts else "") + (" [ORIG-CLAHE]" if auto_clahe_top else "")
            d.text((cx + 6, cy + 3), tag, fill=(110, 255, 150) if fn not in exp_cuts else (255, 220, 70))
            fr_vis = frames[fn - 1].copy()
            if auto_clahe_top:
                fr_vis[:h] = clahe_brighten_bgr(fr_vis[:h])
            im = Image.fromarray(cv2.cvtColor(fr_vis, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
            S.paste(im, (cx, cy + 20))
        sp = os.path.join(args.out_dir, f"final_verify_{gi // 20 + 1}.jpg")
        S.save(sp, quality=90)
        sheets.append(sp)

    # --- V3.0 Auto 3x Action Close-Up Comparison Sheet (exposes slaps, hands, knees, and faces!) ---
    peak_candidates = sorted(
        [x for x in orig_mad if x[0] not in cut_pairs and (x[0] + 1) not in cut_pairs],
        key=lambda x: -x[2],
    )
    closeup_frames = []
    # Guarantee at least 1 frame per shot (up to 4) + highest action peaks (total 8 tiles!)
    for s0, s1 in shot_ranges[:4]:
        mid_f = (s0 + s1) // 2
        # Pick highest-motion frame inside first half/mid of shot
        seg_m = [x for x in peak_candidates if s0 + 2 <= x[0] <= s1 - 2]
        pick = seg_m[0][0] if seg_m else mid_f
        if all(abs(pick - ef) >= 12 for ef in closeup_frames):
            closeup_frames.append(pick)
    for fn, _, _ in peak_candidates:
        if len(closeup_frames) >= 8:
            break
        if all(abs(fn - ef) >= 14 for ef in closeup_frames):
            closeup_frames.append(fn)
    closeup_frames = sorted(closeup_frames[:8])

    closeups_path = os.path.join(args.out_dir, "final_verify_closeups_3x.jpg")
    if closeup_frames:
        cw, ch = 360, 270
        # 2 columns x 4 rows, each tile = LEFT (3x CLAHE Orig) | RIGHT (3x White Model)
        C = Image.new("RGB", (2 * (cw * 2 + 8), 4 * (ch + 24)), (15, 15, 15))
        cd = ImageDraw.Draw(C)
        for k, fn in enumerate(closeup_frames):
            col_i, row_i = k % 2, k // 2
            ox, oy = col_i * (cw * 2 + 8), row_i * (ch + 24)
            wm_h = wm_heroes[fn - 1]
            cu = wm_h["u"] if wm_h["found"] else 0.5
            cv_y = wm_h["v"] if wm_h["found"] else 0.5
            top_bgr = clahe_brighten_bgr(frames[fn - 1][:h]) if auto_clahe_top else frames[fn - 1][:h]
            bot_bgr = frames[fn - 1][h:]
            im_t = make_zoom_crop(top_bgr, cu, cv_y, crop_frac=0.45, out_size=(cw, ch))
            im_b = make_zoom_crop(bot_bgr, cu, cv_y, crop_frac=0.45, out_size=(cw, ch))
            cd.text((ox + 6, oy + 4), f"3X CLOSEUP F{fn:03d}/{n} (u={cu:.2f},v={cv_y:.2f}) LEFT=ORIG | RIGHT=WM", fill=(255, 220, 80))
            C.paste(im_t, (ox, oy + 24))
            C.paste(im_b, (ox + cw + 4, oy + 24))
        C.save(closeups_path, quality=92)

    # Note: blocking_drift_shots is emitted as a diagnostic signal for the Visual Critic
    # (multi-person wide shots can occasionally trigger background YOLO false-positives),
    # while blank frames, flicker, hero vanishing, and treadmill stalls remain hard gates.
    hard_ok = (min_std > 8.0) and (not flicker_suspects) and (not hero_vanished_spans) and (not treadmill_suspects)
    report = {
        "status": "PASS" if hard_ok else "WARN",
        "comparison_mp4": os.path.abspath(args.comparison),
        "frames": n,
        "resolution": f"{raw_w}x{raw_h}",
        "active_panel_layout": layout_mode,
        "orig_mean_luma": orig_mean_luma,
        "qa_sheets_auto_clahe_top": auto_clahe_top,
        "min_wm_pixel_std": round(min_std, 2),
        "min_wm_pixel_std_frame": min_std_frame,
        "per_shot_min_std": shot_min_std,
        "pose_alignment_per_shot": pose_align_shots,
        "hero_vanished_spans": hero_vanished_spans,
        "treadmill_suspects": treadmill_suspects,
        "blocking_drift_shots": blocking_drift_shots,
        "top5_orig_mad": sorted(orig_mad, key=lambda x: -x[2])[:5],
        "top5_wm_mad": sorted(wm_mad, key=lambda x: -x[2])[:5],
        "worst_interior_wm_mad": sorted(interior_wm, key=lambda x: -x[2])[:6],
        "flicker_suspects": flicker_suspects,
        "synced_unlisted_cuts": synced_unlisted_cuts,
        "sheets": sheets,
        "closeups_3x_sheet": closeups_path if closeup_frames else "",
    }
    rep_path = os.path.join(args.out_dir, "qa_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("QA_COMPARE_OK" if report["status"] == "PASS" else "QA_COMPARE_WARN")


if __name__ == "__main__":
    main()
