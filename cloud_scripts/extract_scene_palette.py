"""
extract_scene_palette.py — V12.5 Automatic Colored 3D Background: per-shot scene palette extractor (CPU only).

Masks out people (dilated person boxes), splits every keyframe into 5 semantic zones
(`sky`, `upper_wall`, `mid_wall`, `ground`, `vegetation`), runs CIE-LAB K-Means per zone and returns a
Blender-ready linear-RGB RGBA palette (dominant + accent per zone) that is ALWAYS color-card safe:
  * linear-RGB saturation (max-min)/max clamped to <= 0.55 (audit env limit is 0.72),
  * any color that the audit would classify as a vivid actor hue (red/blue/green/yellow/purple) is
    further muted to <= 0.40 saturation, and vegetation greens are capped at <= 0.40,
  * linear max-channel kept in [0.035, 0.86] (no pure black / blown white sets).

CLI:
  python extract_scene_palette.py --video in.mp4 [--person-boxes person_boxes.json]
         [--frames auto|f1,f2,...] [--cuts 1,120,240 | --cuts mocap_raw.json] --out scene_palette.json

Import:
  from extract_scene_palette import extract_palette_from_frame
  pal = extract_palette_from_frame(frame_bgr, person_boxes=[[x0,y0,x1,y1],...], sky_mask=None)

Output schema: `wm_scene_palette_v12` (see `build_palette_json`). Frames are 1-based like mocap_raw.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCHEMA = "wm_scene_palette_v12"
SAT_CAP = 0.55
ACTOR_COLLISION_SAT_CAP = 0.40
GREEN_SAT_CAP = 0.40
MIN_MAX_CHANNEL = 0.035
MAX_MAX_CHANNEL = 0.86
ZONES = ("sky", "upper_wall", "mid_wall", "ground", "vegetation")
FRONT_PROP_KEYWORDS = ("水杯", "茶杯", "咖啡杯", "品鉴杯", "酒杯", "饮料", "手机", "手持", "身前", "面包", "衣物", "柠檬", "prop_", "cup", "mug", "phone", "pretzel")


# ---------------------------------------------------------------------------
# Color helpers (all Blender `diffuse_color` values are LINEAR RGB)
# ---------------------------------------------------------------------------

def srgb_to_linear(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def rgb_saturation(rgb) -> float:
    mx, mn = float(max(rgb[:3])), float(min(rgb[:3]))
    return (mx - mn) / max(1e-5, mx)


def classify_char_color(r, g, b):
    """Exact replica of audit_blend_redlines._classify_char_color (vivid actor hues)."""
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(1e-5, mx)
    if sat < 0.32:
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


def classify_env_color(r, g, b):
    """Exact replica of audit_blend_redlines._classify_env_color."""
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(1e-5, mx)
    if sat <= 0.72 or mx <= 0.45:
        return "ENV_NATURAL"
    if r >= 0.45 and g >= 0.12:
        return "ENV_WARM"
    if b >= 0.25 and g >= 0.15:
        return "ENV_COOL"
    return None


def _desaturate_to(rgb, cap):
    r, g, b = (float(x) for x in rgb[:3])
    mx = max(r, g, b)
    sat = rgb_saturation((r, g, b))
    if sat <= cap or mx <= 1e-6:
        return (r, g, b)
    k = max(0.0, cap - 0.003) / sat  # 0.003 margin so 4-decimal rounding never exceeds the cap
    return tuple(mx - (mx - c) * k for c in (r, g, b))


def _is_greenish(rgb) -> bool:
    r, g, b = (float(x) for x in rgb[:3])
    return g >= max(r, b) and g > r * 1.08 and g > b * 1.04


def sanitize_env_rgb(rgb_lin, sat_cap: float = SAT_CAP, is_vegetation: bool = False):
    """Return `(rgba_tuple, info)` — a color-card-safe LINEAR RGBA for environment materials.

    Never silent: `info["changes"]` lists every adjustment applied.
    """
    rgb = [float(np.clip(x, 0.0, 1.0)) for x in list(rgb_lin)[:3]]
    changes = []
    mx = max(rgb)
    if mx < 1e-6:
        rgb = [MIN_MAX_CHANNEL] * 3
        changes.append("black->min_grey")
    elif mx < MIN_MAX_CHANNEL:
        rgb = [c * MIN_MAX_CHANNEL / mx for c in rgb]
        changes.append("lifted_dark")
    elif mx > MAX_MAX_CHANNEL:
        rgb = [c * MAX_MAX_CHANNEL / mx for c in rgb]
        changes.append("tamed_bright")
    cap = float(sat_cap)
    if is_vegetation or _is_greenish(rgb):
        cap = min(cap, GREEN_SAT_CAP)
    s0 = rgb_saturation(rgb)
    if s0 > cap:
        rgb = list(_desaturate_to(rgb, cap))
        changes.append(f"sat {s0:.2f}->{cap:.2f}")
    hit = classify_char_color(*rgb)
    if hit is not None and rgb_saturation(rgb) > ACTOR_COLLISION_SAT_CAP:
        s1 = rgb_saturation(rgb)
        rgb = list(_desaturate_to(rgb, ACTOR_COLLISION_SAT_CAP))
        changes.append(f"actor_hue_{hit} sat {s1:.2f}->{ACTOR_COLLISION_SAT_CAP:.2f}")
    if classify_env_color(*rgb) is None:
        raise ValueError(f"sanitize_env_rgb produced audit-illegal env color {rgb}")
    rgba = (round(rgb[0], 4), round(rgb[1], 4), round(rgb[2], 4), 1.0)
    return rgba, {"changes": changes, "saturation": round(rgb_saturation(rgba), 4)}


def lab_to_linear_rgb(lab3) -> tuple:
    px = np.array([[lab3]], dtype=np.float32)
    bgr = cv2.cvtColor(px, cv2.COLOR_Lab2BGR)[0, 0]
    srgb = np.clip(bgr[::-1].astype(np.float64), 0.0, 1.0)
    lin = srgb_to_linear(srgb)
    return tuple(float(x) for x in lin)


def linear_to_hex(rgb) -> str:
    s = linear_to_srgb(np.asarray(rgb[:3]))
    return "#" + "".join(f"{int(round(float(x) * 255)):02x}" for x in s)


def _shift_lab_lightness(lab3, dl):
    return (float(np.clip(lab3[0] + dl, 4.0, 96.0)), float(lab3[1]), float(lab3[2]))


# ---------------------------------------------------------------------------
# Zone masks
# ---------------------------------------------------------------------------

def person_mask_from_boxes(person_boxes, src_w, src_h, dst_w, dst_h, pad_x=0.10, pad_y=0.05):
    m = np.zeros((dst_h, dst_w), dtype=bool)
    sx, sy = dst_w / float(max(1, src_w)), dst_h / float(max(1, src_h))
    for b in person_boxes or []:
        x0, y0, x1, y1 = (float(v) for v in b[:4])
        bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
        x0 -= bw * pad_x
        x1 += bw * pad_x
        y0 -= bh * pad_y
        y1 += bh * pad_y * 0.5
        ix0, ix1 = max(0, int(math.floor(x0 * sx))), min(dst_w, int(math.ceil(x1 * sx)))
        iy0, iy1 = max(0, int(math.floor(y0 * sy))), min(dst_h, int(math.ceil(y1 * sy)))
        if ix1 > ix0 and iy1 > iy0:
            m[iy0:iy1, ix0:ix1] = True
    return m


def compute_zone_masks(img_bgr_small, pmask, sky_mask=None):
    """Return dict of boolean masks for the 5 zones + helper arrays (lab, texture)."""
    h, w = img_bgr_small.shape[:2]
    lab = cv2.cvtColor(img_bgr_small.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    hsv = cv2.cvtColor(img_bgr_small, cv2.COLOR_BGR2HSV)
    L = lab[..., 0]
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    tex = cv2.GaussianBlur(np.abs(gx) + np.abs(gy), (0, 0), 1.6)
    rows = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h
    rows = np.broadcast_to(rows, (h, w))

    sky_source = "none"
    if sky_mask is not None:
        sm = np.asarray(sky_mask)
        if sm.shape[:2] != (h, w):
            sm = cv2.resize(sm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        sky = sm.astype(bool) & ~pmask
        sky_source = "given_mask"
    else:
        tex_thr = float(min(14.0, max(5.0, np.percentile(tex, 45))))
        blueish = (lab[..., 2] < 4.0) | (hsv[..., 1] < 60)
        cand = (rows < 0.60) & (L > 50.0) & (tex < tex_thr) & blueish & ~pmask
        sky = np.zeros((h, w), dtype=bool)
        if cand.any():
            n_lab, lbl, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
            min_area = 0.004 * h * w
            for i in range(1, n_lab):
                x, y, ww, hh, area = stats[i]
                if y <= max(1, int(0.02 * h)) and area >= min_area:
                    sky |= (lbl == i)
        sky_source = "top_bright_low_texture"

    hue = hsv[..., 0].astype(np.int16)
    veg = (hue >= 28) & (hue <= 95) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 28) & (lab[..., 1] < -3.0) & ~sky & ~pmask
    rest = ~sky & ~veg & ~pmask
    masks = {
        "sky": sky,
        "upper_wall": rest & (rows < 0.36),
        "mid_wall": rest & (rows >= 0.36) & (rows < 0.66),
        "ground": rest & (rows >= 0.66),
        "vegetation": veg,
    }
    return masks, lab, tex, sky_source


# ---------------------------------------------------------------------------
# K-Means in CIE-LAB per zone
# ---------------------------------------------------------------------------

def _zone_kmeans(lab_px: np.ndarray, k: int, seed: int):
    n = int(lab_px.shape[0])
    if n < 30:
        return None
    if n > 2400:
        idx = np.linspace(0, n - 1, 2400).astype(np.int64)
        data = lab_px[idx]
    else:
        data = lab_px
    data = np.ascontiguousarray(data, dtype=np.float32)
    kk = int(max(1, min(k, data.shape[0] // 60)))
    cv2.setRNGSeed(int(seed))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 18, 0.4)
    compact, labels, centers = cv2.kmeans(data, kk, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=kk).astype(np.float64)
    order = np.argsort(-counts)
    shares = counts / max(1.0, counts.sum())
    dom_i = int(order[0])
    dom = centers[dom_i]
    acc_i = None
    best_de = -1.0
    for j in order[1:]:
        if shares[j] < 0.08:
            continue
        de = float(np.linalg.norm(centers[j] - dom))
        if de > best_de:
            best_de, acc_i = de, int(j)
    if acc_i is None and kk > 1:
        acc_i = int(order[1])
    spread = float(math.sqrt(max(0.0, compact) / max(1, data.shape[0])))
    return {
        "dominant_lab": tuple(float(x) for x in dom),
        "accent_lab": tuple(float(x) for x in centers[acc_i]) if acc_i is not None else None,
        "dominant_share": float(shares[dom_i]),
        "accent_share": float(shares[acc_i]) if acc_i is not None else 0.0,
        "k": kk,
        "spread_lab": spread,
    }


def _zone_entry(zone, km, area_frac, n_px, source="kmeans_lab"):
    dom_lab = km["dominant_lab"]
    acc_lab = km["accent_lab"]
    acc_src = "kmeans_lab"
    if acc_lab is None:
        acc_lab = _shift_lab_lightness(dom_lab, -14.0 if dom_lab[0] > 50 else 14.0)
        acc_src = "derived_lightness_shift"
    is_veg = (zone == "vegetation")
    dom, dinfo = sanitize_env_rgb(lab_to_linear_rgb(dom_lab), is_vegetation=is_veg)
    acc, ainfo = sanitize_env_rgb(lab_to_linear_rgb(acc_lab), is_vegetation=is_veg)
    conf = float(np.clip(area_frac / 0.08, 0.0, 1.0) * np.clip(1.0 - km["spread_lab"] / 40.0, 0.2, 1.0) * np.clip(n_px / 400.0, 0.0, 1.0))
    return {
        "dominant": list(dom),
        "accent": list(acc),
        "dominant_hex": linear_to_hex(dom),
        "accent_hex": linear_to_hex(acc),
        "dominant_lab": [round(x, 2) for x in dom_lab],
        "saturation": dinfo["saturation"],
        "accent_saturation": ainfo["saturation"],
        "area_frac": round(float(area_frac), 4),
        "n_pixels": int(n_px),
        "confidence": round(conf, 3),
        "source": source,
        "accent_source": acc_src,
        "sanitize": {"dominant": dinfo["changes"], "accent": ainfo["changes"]},
    }


def _derived_entry(base_entry, dl, source, sat_scale=1.0):
    lab = tuple(base_entry["dominant_lab"])
    lab2 = (float(np.clip(lab[0] + dl, 4.0, 96.0)), lab[1] * sat_scale, lab[2] * sat_scale)
    km = {"dominant_lab": lab2, "accent_lab": _shift_lab_lightness(lab2, -10.0), "spread_lab": 40.0}
    e = _zone_entry("derived", km, 0.0, 0, source=source)
    e["confidence"] = 0.0
    return e


DEFAULT_ZONE_LAB = {
    "sky": (78.0, -3.0, -14.0),
    "upper_wall": (66.0, 2.0, 8.0),
    "mid_wall": (58.0, 3.0, 10.0),
    "ground": (46.0, 1.0, 6.0),
    "vegetation": (42.0, -16.0, 14.0),
}


def extract_palette_from_frame(frame_bgr, person_boxes=None, sky_mask=None, k: int = 4, work_width: int = 320, seed: int = 7) -> dict:
    """Extract the 5-zone color-card-safe palette from one BGR frame.

    `person_boxes` are `[x0, y0, x1, y1]` in the frame's own pixel coordinates.
    `sky_mask` (optional, any resolution, truthy = sky) e.g. MoGe-2 invalid-depth mask.
    """
    t0 = time.perf_counter()
    if frame_bgr is None or frame_bgr.ndim != 3:
        raise ValueError("extract_palette_from_frame: frame_bgr must be an HxWx3 BGR image")
    H0, W0 = frame_bgr.shape[:2]
    if W0 > work_width:
        w = int(work_width)
        h = max(16, int(round(H0 * w / float(W0))))
        small = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
    else:
        small, w, h = frame_bgr, W0, H0
    pmask = person_mask_from_boxes(person_boxes, W0, H0, w, h)
    masks, lab, _tex, sky_src = compute_zone_masks(small, pmask, sky_mask=sky_mask)
    total = float(h * w)
    zones = {}
    for zi, zone in enumerate(ZONES):
        m = masks[zone]
        n_px = int(m.sum())
        km = _zone_kmeans(lab[m].reshape(-1, 3), k, seed + zi) if n_px >= 30 else None
        if km is not None:
            zones[zone] = _zone_entry(zone, km, n_px / total, n_px)
    # Explicit, labelled derivations for missing zones (never silent)
    if "ground" not in zones:
        base = zones.get("mid_wall") or zones.get("upper_wall")
        zones["ground"] = _derived_entry(base, -12.0, "derived:mid_wall_darker") if base else None
    if "mid_wall" not in zones:
        base = zones.get("upper_wall") or zones.get("ground")
        zones["mid_wall"] = _derived_entry(base, 4.0, "derived:neighbour_wall") if base else None
    if "upper_wall" not in zones:
        base = zones.get("mid_wall") or zones.get("ground")
        zones["upper_wall"] = _derived_entry(base, 8.0, "derived:mid_wall_lighter") if base else None
    if "sky" not in zones:
        base = zones.get("upper_wall")
        zones["sky"] = _derived_entry(base, 14.0, "derived:upper_wall_lighter(no_visible_sky)", sat_scale=0.6) if base else None
    for zone in ZONES:
        if zones.get(zone) is None:
            km = {"dominant_lab": DEFAULT_ZONE_LAB[zone], "accent_lab": None, "spread_lab": 40.0}
            e = _zone_entry(zone, km, 0.0, 0, source="default_muted(no_pixels)")
            e["confidence"] = 0.0
            zones[zone] = e
    dt = time.perf_counter() - t0
    return {
        "zones": zones,
        "meta": {
            "frame_size": [int(W0), int(H0)],
            "work_size": [int(w), int(h)],
            "person_frac": round(float(pmask.mean()), 4),
            "sky_frac": round(float(masks["sky"].mean()), 4),
            "sky_source": sky_src,
            "elapsed_ms": round(dt * 1000.0, 1),
        },
    }


def merge_palettes(palettes: list[dict]) -> dict:
    """Pick, per zone, the highest-confidence entry across keyframes/shots."""
    out = {}
    for zone in ZONES:
        cands = [p["zones"][zone] for p in palettes if p and zone in p.get("zones", {})]
        if cands:
            out[zone] = max(cands, key=lambda e: (e.get("confidence", 0.0), e.get("area_frac", 0.0)))
    return {"zones": out}


# ---------------------------------------------------------------------------
# Video / JSON helpers shared with scene_extract_v12.py
# ---------------------------------------------------------------------------

def read_frame(cap, f1: int):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(f1) - 1))
    ok, fr = cap.read()
    if not ok or fr is None:
        raise RuntimeError(f"Failed to read frame {f1} from video")
    return fr


def load_person_boxes(path: str | None) -> tuple[dict, dict]:
    if not path:
        return {}, {}
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d.get("boxes", {}), d.get("meta", {})


def scale_boxes(boxes, sx, sy):
    return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]


def parse_cuts(cuts_arg: str, n_frames: int) -> list[int]:
    cuts: list[int] = []
    if cuts_arg:
        p = Path(cuts_arg)
        if p.suffix.lower() == ".json" and p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            cuts = [int(c) for c in (d.get("cuts", []) if isinstance(d, dict) else d)]
        else:
            cuts = [int(t) for t in cuts_arg.replace(";", ",").split(",") if t.strip()]
    cuts = sorted({c for c in cuts if 1 <= c <= max(1, n_frames)} | {1})
    return cuts


def shot_ranges(cuts: list[int], n_frames: int) -> list[tuple[str, int, int]]:
    out = []
    for i, c in enumerate(cuts):
        end = (cuts[i + 1] - 1) if i + 1 < len(cuts) else n_frames
        out.append((f"S{i + 1:02d}", int(c), int(max(c, end))))
    return out


def person_coverage(boxes, w, h) -> float:
    if not boxes:
        return 0.0
    m = person_mask_from_boxes(boxes, w, h, 160, max(16, int(160 * h / max(1, w))), pad_x=0.0, pad_y=0.0)
    return float(m.mean())


def pick_keyframes(f0: int, f1: int, boxes_by_frame: dict, w: int, h: int, n: int = 1, box_scale=(1.0, 1.0)) -> list[int]:
    """Least-person-coverage frames inside the shot (avoid +/-2 frame boundaries), ties -> closest to middle."""
    lo, hi = (f0 + 2, f1 - 2) if f1 - f0 > 8 else (f0, f1)
    cands = sorted({int(round(lo + (hi - lo) * t)) for t in np.linspace(0.12, 0.88, 9)})
    mid = 0.5 * (f0 + f1)
    scored = []
    for f in cands:
        bx = scale_boxes(boxes_by_frame.get(str(f), []), *box_scale)
        scored.append((round(person_coverage(bx, w, h), 3), abs(f - mid), f))
    scored.sort()
    picked = []
    min_gap = max(1, (f1 - f0) // (2 * max(1, n)))
    for _, _, f in scored:
        if all(abs(f - p) >= min_gap for p in picked):
            picked.append(f)
        if len(picked) >= n:
            break
    return sorted(picked)


def build_palette_json(video, width, height, fps, n_frames, shots_out, global_zones) -> dict:
    return {
        "schema": SCHEMA,
        "video": str(video),
        "width": int(width), "height": int(height), "fps": float(fps), "frames": int(n_frames),
        "sat_cap": SAT_CAP,
        "actor_collision_sat_cap": ACTOR_COLLISION_SAT_CAP,
        "color_space": "linear_rgb (Blender diffuse_color)",
        "zones_order": list(ZONES),
        "shots": shots_out,
        "global": global_zones,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="V12.5 per-shot scene palette extractor (CPU)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--person-boxes", default="", help="person_boxes.json from mocap_extract.py")
    ap.add_argument("--frames", default="auto", help="'auto' (per-shot least-person keyframe) or comma list of 1-based frames")
    ap.add_argument("--cuts", default="", help="comma list of 1-based shot starts OR a JSON file with 'cuts' (mocap_raw.json)")
    ap.add_argument("--keyframes-per-shot", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    boxes, bmeta = load_person_boxes(args.person_boxes)
    bsx = W / float(bmeta.get("width", W) or W)
    bsy = H / float(bmeta.get("height", H) or H)
    cuts = parse_cuts(args.cuts, N)
    shots = shot_ranges(cuts, N)
    explicit = [int(t) for t in args.frames.split(",") if t.strip().isdigit()] if args.frames != "auto" else []

    shots_out = []
    all_pals = []
    for key, f0, f1 in shots:
        if explicit:
            kfs = [f for f in explicit if f0 <= f <= f1]
            if not kfs:
                continue
        else:
            kfs = pick_keyframes(f0, f1, boxes, W, H, n=max(1, args.keyframes_per_shot), box_scale=(bsx, bsy))
        pals = []
        for f in kfs:
            fr = read_frame(cap, f)
            pb = scale_boxes(boxes.get(str(f), []), bsx, bsy)
            pal = extract_palette_from_frame(fr, pb)
            pal["frame"] = f
            pals.append(pal)
            print(f"[palette] {key} frame {f}: {pal['meta']['elapsed_ms']:.1f} ms | sky_frac={pal['meta']['sky_frac']:.3f} person_frac={pal['meta']['person_frac']:.3f}", flush=True)
            for z in ZONES:
                e = pal["zones"][z]
                print(f"    {z:<11} dom={e['dominant_hex']} acc={e['accent_hex']} sat={e['saturation']:.2f} area={e['area_frac']:.3f} conf={e['confidence']:.2f} [{e['source']}]", flush=True)
        merged = merge_palettes(pals)
        all_pals.append(merged)
        shots_out.append({
            "shot_key": key, "frame_range": [f0, f1], "keyframes": kfs,
            "zones": merged["zones"],
            "keyframe_meta": [p["meta"] | {"frame": p["frame"]} for p in pals],
        })
    cap.release()
    if not shots_out:
        raise RuntimeError("No palette extracted (no frames selected inside any shot)")
    out = build_palette_json(args.video, W, H, fps, N, shots_out, merge_palettes(all_pals)["zones"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[palette] wrote {args.out} ({len(shots_out)} shot(s))", flush=True)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
