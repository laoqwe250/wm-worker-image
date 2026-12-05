"""
body_mapping_v12.py — V12.5 automatic body / height / clothing / hairstyle mapping for `create_blockman`.

Pure Python + numpy (no bpy): importable both on the 4090 worker and inside Blender.
Inputs come from `mocap_raw.json` (schema `wm_mocap_v12.0`):
  - track-level: `gvhmr_betas` (SMPL-X neutral betas[0:10], median), `gvhmr_height_m` (stature from world joints),
    `appearance` {head_torso_sim, torso_lower_sim, median_bbox_aspect} (96-D multi-part Re-ID zones)
  - per-frame: `bbox`, `body_2d` (COCO-17 + 6 feet, px), `body_conf`, `depth_m`
  - doc-level: `meta` {width, height}, `scene_geometry.estimated_lens_mm_36`

Outputs kwargs for `blender_kit.create_blockman(...)`:
  scale, proportion ("standard" | "agile"), sleeve_scale, garment ("none"|"suit"|"coat"|"skirt"|"dress"|"cloak"),
  hair_style ("none"|"short"|"bob"|"ponytail"|"bun"|"hat"|"helmet"), hair_scale, plus `evidence` and `confidence`.

These are evidence-based DEFAULTS. The builder agent must still eyeball the reference frame and may override any key.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RIG_STATURE_M = 1.71  # create_blockman(scale=1.0) height
IDX_NOSE, IDX_LSH, IDX_RSH, IDX_LHIP, IDX_RHIP, IDX_LANK, IDX_RANK = 0, 5, 6, 11, 12, 15, 16


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _stature_from_2d(track_doc: dict, img_w: int, lens_mm: float) -> tuple[float | None, int]:
    """Pinhole stature estimate from fully visible standing frames: h_px * depth / f_px (+ head-top margin)."""
    f_px = (float(lens_mm) / 36.0) * float(img_w)
    samples = []
    for fd in track_doc.get("frames", {}).values():
        sc = fd.get("body_conf") or []
        b2 = fd.get("body_2d") or []
        d = float(fd.get("depth_m") or 0.0)
        if len(sc) < 17 or d <= 0.3:
            continue
        if min(sc[IDX_NOSE], sc[IDX_LANK], sc[IDX_RANK], sc[IDX_LHIP], sc[IDX_RHIP]) < 0.45:
            continue
        ank_v = 0.5 * (b2[IDX_LANK][1] + b2[IDX_RANK][1])
        nose_v = b2[IDX_NOSE][1]
        hip_v = 0.5 * (b2[IDX_LHIP][1] + b2[IDX_RHIP][1])
        # Upright check: hips between nose and ankles with a healthy ratio
        span = ank_v - nose_v
        if span < 40 or not (0.35 < (hip_v - nose_v) / span < 0.65):
            continue
        # nose->ankle is ~0.84 of stature (head top above nose ~0.11, ankle above floor ~0.05)
        samples.append((span / 0.84) * d / f_px)
    if len(samples) < 3:
        return None, len(samples)
    return float(np.percentile(samples, 80)), len(samples)


def _shoulder_hip_stats(track_doc: dict) -> tuple[float | None, float | None, int]:
    """Frontal-view shoulder/hip width ratio and shoulder-width / torso-length girth ratio."""
    ratios, girths = [], []
    for fd in track_doc.get("frames", {}).values():
        sc = fd.get("body_conf") or []
        b2 = fd.get("body_2d") or []
        if len(sc) < 13 or min(sc[IDX_LSH], sc[IDX_RSH], sc[IDX_LHIP], sc[IDX_RHIP]) < 0.5:
            continue
        sh_w = abs(b2[IDX_LSH][0] - b2[IDX_RSH][0])
        hp_w = abs(b2[IDX_LHIP][0] - b2[IDX_RHIP][0])
        sh_mid_v = 0.5 * (b2[IDX_LSH][1] + b2[IDX_RSH][1])
        hp_mid_v = 0.5 * (b2[IDX_LHIP][1] + b2[IDX_RHIP][1])
        torso = abs(hp_mid_v - sh_mid_v)
        # Only near-frontal frames: shoulders wide relative to torso length
        if torso < 30 or sh_w < 0.55 * torso or hp_w < 8:
            continue
        ratios.append(sh_w / hp_w)
        girths.append(sh_w / torso)
    if len(ratios) < 3:
        return None, None, len(ratios)
    return float(np.median(ratios)), float(np.median(girths)), len(ratios)


def infer_blockman_params(
    track_doc: dict,
    mocap_doc: dict | None = None,
    context: str = "",
    default_lens_mm: float = 35.0,
) -> dict:
    """
    Infer `create_blockman` kwargs for one tracked actor.
    `context`: optional scene hint, e.g. "motorcycle" (-> helmet), "formal", "beach", "winter".
    """
    meta = (mocap_doc or {}).get("meta", {}) or {}
    img_w = int(meta.get("width") or 1920)
    sg = (mocap_doc or {}).get("scene_geometry", {}) or {}
    lens_mm = float(sg.get("estimated_lens_mm_36") or default_lens_mm)
    evidence: dict = {}
    conf_terms = []

    # 1) Stature -> rig scale (GVHMR world joints preferred, else pinhole 2D)
    stature = track_doc.get("gvhmr_height_m")
    if stature:
        evidence["stature_source"] = "gvhmr_world_joints"
        conf_terms.append(0.9)
    else:
        stature, n_st = _stature_from_2d(track_doc, img_w, lens_mm)
        evidence["stature_source"] = f"pinhole_2d(n={n_st})" if stature else "default"
        conf_terms.append(0.6 if stature else 0.2)
    if not stature:
        stature = RIG_STATURE_M
    stature = _clamp(stature, 0.95, 2.05)
    is_child = stature < 1.38
    scale = _clamp(stature / RIG_STATURE_M, 0.58, 1.18)
    evidence["stature_m"] = round(stature, 3)

    # 2) Proportion & girth (2D frontal shoulder/hip ratio + optional SMPL betas)
    ratio, girth, n_r = _shoulder_hip_stats(track_doc)
    betas = track_doc.get("gvhmr_betas") or []
    evidence.update({"shoulder_hip_ratio": ratio and round(ratio, 3), "girth_ratio": girth and round(girth, 3), "frontal_frames": n_r})
    if ratio is not None:
        proportion = "agile" if (ratio < 1.30 or is_child) else "standard"
        conf_terms.append(0.7 if n_r >= 10 else 0.5)
    else:
        proportion = "agile" if is_child else "standard"
        conf_terms.append(0.3)
    girth_v = girth if girth is not None else 0.62
    sleeve = 1.0 + (girth_v - 0.62) * 0.9
    if len(betas) >= 2:
        # SMPL(-X) neutral PC2 mostly encodes weight/girth; small, clamped contribution.
        sleeve += 0.035 * _clamp(betas[1], -3.0, 3.0)
        evidence["betas_used"] = [round(float(b), 3) for b in betas[:3]]
    sleeve_scale = round(_clamp(sleeve, 0.88, 1.32), 3)

    # 3) Garment from Re-ID zone similarity (one-piece colour from shoulders to knees => coat / dress)
    app = track_doc.get("appearance") or {}
    tl = app.get("torso_lower_sim")
    aspect = app.get("median_bbox_aspect")
    garment = "none"
    if tl is not None and not is_child:
        if tl >= 0.93:
            garment = "dress" if proportion == "agile" else "coat"
        elif tl >= 0.88 and proportion == "agile" and (aspect or 0.0) >= 0.42:
            garment = "skirt"
    if context in ("formal", "banquet", "office") and garment == "none" and proportion == "standard":
        garment = "suit"
    if context in ("winter", "cold") and garment == "none":
        garment = "coat"
    evidence["torso_lower_sim"] = tl

    # 4) Hairstyle / headwear (heuristic defaults; ALWAYS verify against the reference frame!)
    if context in ("motorcycle", "moto", "bike", "scooter", "riding"):
        hair_style = "helmet"
    elif context in ("sun", "beach", "farm", "cowboy"):
        hair_style = "hat"
    elif is_child:
        hair_style = "short"
    else:
        hair_style = "bob" if proportion == "agile" else "short"
    hair_scale = (1.06, 1.10, 1.14) if hair_style in ("bob", "ponytail", "bun") else None

    confidence = round(float(np.mean(conf_terms)) if conf_terms else 0.3, 3)
    return {
        "scale": round(scale, 4),
        "proportion": proportion,
        "sleeve_scale": sleeve_scale,
        "garment": garment,
        "hair_style": hair_style,
        "hair_scale": hair_scale,
        "is_child": bool(is_child),
        "confidence": confidence,
        "evidence": evidence,
        "note": "evidence-based defaults; verify hairstyle/garment against the reference frame before final render",
    }


def infer_all_tracks(mocap_path: str | Path, top_k: int = 8, context: str = "") -> list[dict]:
    doc = json.loads(Path(mocap_path).read_text(encoding="utf-8"))
    out = []
    for tr in doc.get("tracks", [])[:top_k]:
        p = infer_blockman_params(tr, doc, context=context)
        p["track_id"] = tr.get("track_id")
        out.append(p)
    return out


def blockman_kwargs(params: dict) -> dict:
    """Filter inferred params to exact `create_blockman` keyword arguments."""
    keys = ("scale", "proportion", "sleeve_scale", "garment", "hair_style", "hair_scale")
    return {k: params[k] for k in keys if k in params and params[k] is not None}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Infer create_blockman body/garment/hair params from mocap_raw.json")
    ap.add_argument("--mocap", required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--context", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = infer_all_tracks(a.mocap, a.top_k, a.context)
    txt = json.dumps(res, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)
    print(f"BODY_MAPPING_OK | tracks={len(res)}")
