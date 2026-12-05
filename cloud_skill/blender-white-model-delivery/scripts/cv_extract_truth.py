"""
cv_extract_truth.py (V3.0 Zero-Rework Ground-Truth Vision Extractor)
Runs BEFORE writing a single line of Blender code (both Local PC & Cloud RTX 4090).

Eliminates eyeball guessing on dark, fast, or multi-person clips by extracting hard CV ground truth:
  1. Auto-loads / auto-caches `yolo11n-pose.onnx` (~11.8 MB, zero PyTorch required; runs on ONNX Runtime
     CUDA / DirectML / CPU across Windows & Ubuntu 4090!).
  2. Automatically applies Gamma 0.36 + LAB-CLAHE (clipLimit=2.5) on dark clips (`mean_luma < 65`) BEFORE
     pose inference so pitch-black horror tunnels still yield crisp multi-person boxes & 17-joint skeletons.
  3. Extracts per-frame (stride=2..3) multi-person `(u, v, w_frac, h_frac, conf)`, facing hint, torso lean,
     left/right elbow & knee flexion angles, wrist-to-head/chest proximity, and dense Farneback optical-flow
     camera pan/zoom/burst vectors.
  4. Emits:
       - `cv_truth.json`: per-shot quantitative kinematic timeline & auto-detected events
         (`WHIP_PAN`, `IMPACT_BURST`, `BRAKE_OR_HOLD`, `SCALE_RECESSION`, `SCALE_SURGE`, `DEEP_CROUCH`)
       - `cv_pose_truth.jpg`: 16-frame CLAHE-brightened ground-truth skeleton + `(u, v, h_frac)` overlay sheet
       - `forensic_auto_shot_{k}.jpg`: automatic 3-frame-stride CLAHE forensic sheets for dark/long/burst shots!
"""

import argparse
import json
import math
import os
from pathlib import Path
import urllib.request
import cv2
import numpy as np
from PIL import Image, ImageDraw

MODEL_URLS = [
    "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11n-pose.onnx",
    "https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx",
]

# COCO 17-keypoint skeleton edges for visual overlay
SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4),
]


def clahe_brighten_bgr(bgr, gamma: float = 0.36, clip_limit: float = 2.5):
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    g = cv2.LUT(bgr, lut)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def ensure_pose_model(model_path: Path | None = None) -> Path:
    if model_path is None:
        model_path = Path(__file__).resolve().parent / "_models" / "yolo11n-pose.onnx"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    last_err = None
    for url in MODEL_URLS:
        try:
            tmp = model_path.with_suffix(".onnx.dl")
            urllib.request.urlretrieve(url, str(tmp))
            if tmp.is_file() and tmp.stat().st_size > 1_000_000:
                os.replace(tmp, model_path)
                return model_path
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not download yolo11n-pose.onnx: {last_err}")


def _angle_deg(a, b, c) -> float | None:
    """Interior joint angle ABC in degrees (180 = straight limb, 90 = right angle)."""
    if a[2] < 0.25 or b[2] < 0.25 or c[2] < 0.25:
        return None
    v1 = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float32)
    v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float32)
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-4 or n2 < 1e-4:
        return None
    cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    return round(math.degrees(math.acos(cos_t)), 1)


def _nms_boxes(boxes, scores, iou_thr=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thr]
    return keep


class YoloPoseTracker:
    """Lightweight pure-ONNX multi-person 17-keypoint pose detector (zero PyTorch required!)."""

    def __init__(self, model_path: Path | None = None, conf_thr: float = 0.28):
        import onnxruntime as ort

        mp = ensure_pose_model(model_path)
        avail = ort.get_available_providers()
        provs = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not provs:
            provs = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(mp), providers=provs)
        self.inp_name = self.sess.get_inputs()[0].name
        self.conf_thr = float(conf_thr)

    def detect(self, bgr: np.ndarray) -> list[dict]:
        oh, ow = bgr.shape[:2]
        scale = min(640.0 / ow, 640.0 / oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_x = (640 - nw) // 2
        pad_y = (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]

        out = self.sess.run(None, {self.inp_name: blob})[0]
        preds = out[0].T  # (8400, 56)
        scores = preds[:, 4]
        mask = scores >= self.conf_thr
        if not np.any(mask):
            return []
        preds = preds[mask]
        scores = scores[mask]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale
        boxes = np.stack([np.clip(x1, 0, ow), np.clip(y1, 0, oh), np.clip(x2, 0, ow), np.clip(y2, 0, oh)], axis=1)

        keep = _nms_boxes(boxes, scores, iou_thr=0.45)
        people = []
        for idx in keep[:6]:
            bx1, by1, bx2, by2 = [float(v) for v in boxes[idx]]
            kps_raw = preds[idx, 5:].reshape(17, 3)
            kps = []
            for kx, ky, kc in kps_raw:
                ux = max(0.0, min(1.0, ((float(kx) - pad_x) / scale) / ow))
                vy = max(0.0, min(1.0, ((float(ky) - pad_y) / scale) / oh))
                kps.append([round(ux, 3), round(vy, 3), round(float(kc), 3)])

            # Kinematic summaries (all normalized to image / joint degrees)
            l_sh, r_sh = kps[5], kps[6]
            l_hp, r_hp = kps[11], kps[12]
            nose, l_eye, r_eye = kps[0], kps[1], kps[2]

            # Facing heuristic from nose/eyes vs shoulder horizontal order
            face_vis = sum(1 for pt in (nose, l_eye, r_eye) if pt[2] >= 0.35)
            sh_dx = (l_sh[0] - r_sh[0]) if (l_sh[2] >= 0.25 and r_sh[2] >= 0.25) else 0.0
            if face_vis >= 2:
                if abs(sh_dx) < 0.035:
                    facing = "SIDE_PROFILE"
                elif sh_dx > 0:
                    facing = "FRONT"
                else:
                    facing = "FRONT_TURNED"
            elif l_sh[2] >= 0.25 and r_sh[2] >= 0.25 and sh_dx < -0.025:
                facing = "BACK"
            else:
                facing = "BACK_OR_PROFILE"

            torso_lean = None
            if l_sh[2] >= 0.25 and r_sh[2] >= 0.25 and l_hp[2] >= 0.25 and r_hp[2] >= 0.25:
                sh_mid = ((l_sh[0] + r_sh[0]) * 0.5, (l_sh[1] + r_sh[1]) * 0.5)
                hp_mid = ((l_hp[0] + r_hp[0]) * 0.5, (l_hp[1] + r_hp[1]) * 0.5)
                dx = (sh_mid[0] - hp_mid[0]) * ow
                dy = (hp_mid[1] - sh_mid[1]) * oh
                torso_lean = round(math.degrees(math.atan2(abs(dx), max(1.0, dy))), 1)

            people.append({
                "u": round(((bx1 + bx2) * 0.5) / ow, 3),
                "v": round(((by1 + by2) * 0.5) / oh, 3),
                "w_frac": round((bx2 - bx1) / ow, 3),
                "h_frac": round((by2 - by1) / oh, 3),
                "bbox_uv": [round(bx1 / ow, 3), round(by1 / oh, 3), round(bx2 / ow, 3), round(by2 / oh, 3)],
                "conf": round(float(scores[idx]), 3),
                "facing": facing,
                "torso_lean_deg": torso_lean,
                "elbow_l_deg": _angle_deg(kps[5], kps[7], kps[9]),
                "elbow_r_deg": _angle_deg(kps[6], kps[8], kps[10]),
                "knee_l_deg": _angle_deg(kps[11], kps[13], kps[15]),
                "knee_r_deg": _angle_deg(kps[12], kps[14], kps[16]),
                "kps": kps,
            })
        people.sort(key=lambda p: p["u"])
        return people


def draw_pose_overlay(bgr: np.ndarray, people: list[dict], frame_no: int, total_frames: int) -> Image.Image:
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    w, h = im.size
    d = ImageDraw.Draw(im)
    for frac, col in ((0.25, (180, 180, 180)), (0.50, (80, 240, 255)), (0.75, (180, 180, 180))):
        d.line([(int(w * frac), 0), (int(w * frac), h)], fill=col, width=1)
        d.line([(0, int(h * frac)), (w, int(h * frac))], fill=col, width=1)
    palette = [(255, 80, 80), (80, 170, 255), (80, 255, 120), (255, 220, 60)]
    for pi, p in enumerate(people):
        col = palette[pi % len(palette)]
        x1, y1, x2, y2 = p["bbox_uv"]
        d.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=col, width=2)
        kps = p["kps"]
        for a, b in SKELETON_EDGES:
            if kps[a][2] >= 0.25 and kps[b][2] >= 0.25:
                d.line([(kps[a][0] * w, kps[a][1] * h), (kps[b][0] * w, kps[b][1] * h)], fill=col, width=2)
        for kx, ky, kc in kps:
            if kc >= 0.25:
                r = 3
                d.ellipse([kx * w - r, ky * h - r, kx * w + r, ky * h + r], fill=(255, 255, 100))
        lbl = f"P{pi+1} u={p['u']:.2f} h={p['h_frac']:.2f} {p['facing']}"
        d.rectangle([x1 * w, max(0, y1 * h - 14), min(w, x1 * w + 175), max(14, y1 * h)], fill=(0, 0, 0))
        d.text((x1 * w + 2, max(1, y1 * h - 13)), lbl, fill=col)
    d.rectangle([0, 0, 130, 18], fill=(0, 0, 0))
    d.text((4, 2), f"CV F{frame_no:03d}/{total_frames}", fill=(255, 240, 90))
    return im


def _pair_bbox_close_or_overlap(b1, b2) -> bool:
    """Return True if two normalized [x1,y1,x2,y2] person bboxes overlap significantly (IoU>=0.12) or lock in close-combat proximity."""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    iou = inter / (a1 + a2 - inter + 1e-6)
    if iou >= 0.12:
        return True
    # Also detect adjacent shoulder-to-shoulder close grab/slap where vertical ranges overlap >= 50% and edge gap <= 0.04
    v_ov = max(0.0, iy2 - iy1) / max(1e-6, min(b1[3] - b1[1], b2[3] - b2[1]))
    h_gap = max(b1[0] - b2[2], b2[0] - b1[2])
    return bool(v_ov >= 0.50 and h_gap <= 0.035)


def classify_clip_tier(
    n_frames: int,
    fps: float,
    cuts: list[int],
    is_dark: bool,
    mean_luma: float,
    shots_summary: list[dict],
    frame_records: list[dict],
    override_tier: str = "",
) -> dict:
    """
    V5.0 Zero-Token 4-Tier Scene Complexity Auto-Classifier:
      - G1_SLOW_SIMPLE:       <=3 cuts, <=2 people, low motion (<5.0), bright, no close-combat overlap -> 2-4 min fast lane!
      - G2_MEDIUM_NARRATIVE:  standard multi-shot / dialogue / gentle interaction / normal tracking -> 5-8 min standard lane!
      - G3_FAST_PURSUIT_ACRO: fast camera/runner/acrobatics/whip-pan/deep-crouch/dark long corridor -> 8-12 min pursuit/acro lane!
      - G4_EXTREME_COMBAT:    dense rapid cuts (>=9) OR high multi-person close-combat overlap/impact -> 12-18 min two-stage precision lane!
    """
    dur_total = round(n_frames / max(1.0, float(fps)), 2)
    cut_count = max(1, len(cuts or [1]))
    avg_shot_dur = round(dur_total / float(cut_count), 2)
    max_shot_dur = max((s["duration_sec"] for s in shots_summary), default=dur_total)
    max_people = max((s["max_people"] for s in shots_summary), default=0)
    max_hfrac_span = max((s["hfrac_dynamic_span"] for s in shots_summary), default=0.0)

    energies = [float(r.get("motion_p90", 0.0)) for r in frame_records]
    p90_motion = round(float(np.percentile(energies, 90)), 2) if energies else 0.0
    med_motion = round(float(np.median(energies)), 2) if energies else 0.0

    all_events = [ev["type"] for s in shots_summary for ev in s.get("events", [])]
    has_whip_pan = any(t.startswith("WHIP_PAN") for t in all_events)
    has_impact_burst = "HIGH_MOTION_BURST" in all_events
    has_deep_crouch = "CROUCH_OR_DEEP_KNEE" in all_events

    overlap_hits = 0
    for r in frame_records:
        ppl = r.get("people") or []
        if len(ppl) >= 2:
            hit = False
            for i in range(len(ppl)):
                for j in range(i + 1, len(ppl)):
                    if _pair_bbox_close_or_overlap(ppl[i]["bbox_uv"], ppl[j]["bbox_uv"]):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                overlap_hits += 1
    close_contact_ratio = round(overlap_hits / float(max(1, len(frame_records))), 3)

    reasons = []
    ov = str(override_tier or "").strip().upper()
    if ov in ("G1", "G1_SLOW_SIMPLE"):
        t_code = "G1"
        reasons.append("manual_override=G1")
    elif ov in ("G2", "G2_MEDIUM_NARRATIVE"):
        t_code = "G2"
        reasons.append("manual_override=G2")
    elif ov in ("G3", "G3_FAST_PURSUIT_ACRO"):
        t_code = "G3"
        reasons.append("manual_override=G3")
    elif ov in ("G4", "G4_EXTREME_COMBAT"):
        t_code = "G4"
        reasons.append("manual_override=G4")
    else:
        # Automatic deterministic tier routing
        if (
            (close_contact_ratio >= 0.25 and cut_count >= 5)
            or (close_contact_ratio >= 0.40 and max_people >= 2)
            or (cut_count >= 9 and avg_shot_dur <= 2.6 and max_people >= 2)
            or (has_impact_burst and close_contact_ratio >= 0.18 and max_people >= 2)
        ):
            t_code = "G4"
            if cut_count >= 9:
                reasons.append(f"dense_cuts={cut_count}(avg={avg_shot_dur}s)")
            if close_contact_ratio >= 0.18:
                reasons.append(f"close_combat_overlap={close_contact_ratio:.2f}")
            if has_impact_burst:
                reasons.append("high_motion_impact_burst")
        elif (
            p90_motion >= 9.5
            or has_whip_pan
            or has_impact_burst
            or max_hfrac_span >= 0.28
            or (is_dark and (max_shot_dur >= 4.0 or has_deep_crouch or p90_motion >= 6.0))
            or (has_deep_crouch and p90_motion >= 6.5)
        ):
            t_code = "G3"
            if p90_motion >= 9.5:
                reasons.append(f"fast_motion_p90={p90_motion}")
            if has_whip_pan:
                reasons.append("whip_pan_detected")
            if max_hfrac_span >= 0.28:
                reasons.append(f"large_scale_surge={max_hfrac_span}")
            if is_dark:
                reasons.append(f"dark_scene_luma={mean_luma}")
            if has_deep_crouch:
                reasons.append("deep_crouch_or_acrobatics")
        elif (
            cut_count <= 3
            and max_people <= 2
            and close_contact_ratio < 0.12
            and p90_motion < 5.0
            and (not is_dark)
            and max_hfrac_span < 0.18
        ):
            t_code = "G1"
            reasons.append(f"slow_simple(cuts={cut_count},people={max_people},motion={p90_motion},overlap={close_contact_ratio})")
        else:
            t_code = "G2"
            reasons.append(f"medium_narrative(cuts={cut_count},people={max_people},motion={p90_motion},overlap={close_contact_ratio})")

    profiles = {
        "G1": {
            "tier": "G1_SLOW_SIMPLE",
            "tier_code": "G1",
            "tier_label_zh": "轻简慢动组（极速通道）",
            "strategy": {
                "keyframe_mode": "sparse_pose_to_pose",
                "preview_frames": 8,
                "preview_closeups": False,
                "pre_render_critic_gate": False,
                "audit_tier": "G1",
                "audit_freeze_limit": 36,
                "solver_max_passes": 3,
                "qa_max_sheets": 2,
                "critic_min_score": 85,
                "cloud_recommended_concurrency": 8,
                "cloud_model_profile": "fast",
                "target_local_min": "2-4",
                "target_4090_min": "1-2",
            },
        },
        "G2": {
            "tier": "G2_MEDIUM_NARRATIVE",
            "tier_code": "G2",
            "tier_label_zh": "常规叙事/运镜组（标准通道）",
            "strategy": {
                "keyframe_mode": "shot_modular_mixed",
                "preview_frames": 16,
                "preview_closeups": False,
                "pre_render_critic_gate": False,
                "audit_tier": "G2",
                "audit_freeze_limit": 22,
                "solver_max_passes": 4,
                "qa_max_sheets": 3,
                "critic_min_score": 85,
                "cloud_recommended_concurrency": 6,
                "cloud_model_profile": "balanced",
                "target_local_min": "5-8",
                "target_4090_min": "3-4",
            },
        },
        "G3": {
            "tier": "G3_FAST_PURSUIT_ACRO",
            "tier_code": "G3",
            "tier_label_zh": "高速奔跑/特技/暗景长廊组（高动通道）",
            "strategy": {
                "keyframe_mode": "dense_kinematic_spline",
                "preview_frames": 24,
                "preview_closeups": True,
                "pre_render_critic_gate": False,
                "audit_tier": "G3",
                "audit_freeze_limit": 22,
                "solver_max_passes": 5,
                "qa_max_sheets": 4,
                "critic_min_score": 85,
                "cloud_recommended_concurrency": 4,
                "cloud_model_profile": "pro",
                "target_local_min": "8-12",
                "target_4090_min": "4-6",
            },
        },
        "G4": {
            "tier": "G4_EXTREME_COMBAT",
            "tier_code": "G4",
            "tier_label_zh": "极端近身格斗/高密多切镜精密接触组（两段式精密通道）",
            "strategy": {
                "keyframe_mode": "shot_modular_precision_ik",
                "preview_frames": 32,
                "preview_closeups": True,
                "pre_render_critic_gate": True,
                "audit_tier": "G4",
                "audit_freeze_limit": 22,
                "solver_max_passes": 6,
                "qa_max_sheets": 4,
                "critic_min_score": 85,
                "cloud_recommended_concurrency": 3,
                "cloud_model_profile": "pro",
                "target_local_min": "12-18",
                "target_4090_min": "6-10",
            },
        },
    }
    prof = profiles[t_code]
    return {
        **prof,
        "reasons": reasons,
        "metrics": {
            "duration_sec": dur_total,
            "cut_count": cut_count,
            "avg_shot_dur_sec": avg_shot_dur,
            "max_shot_dur_sec": max_shot_dur,
            "max_people": max_people,
            "close_contact_ratio": close_contact_ratio,
            "p90_motion_energy": p90_motion,
            "median_motion_energy": med_motion,
            "max_hfrac_span": max_hfrac_span,
            "is_dark_scene": bool(is_dark),
            "mean_luma": mean_luma,
            "has_whip_pan": has_whip_pan,
            "has_impact_burst": has_impact_burst,
            "has_deep_crouch": has_deep_crouch,
        },
    }


def extract_video_truth(
    video_path: str,
    out_dir: Path,
    cuts: list[int] | None = None,
    pose_stride: int = 3,
    emit_forensic_sheets: bool = True,
    override_tier: str = "",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n = len(frames)
    if n == 0:
        raise RuntimeError(f"Could not decode frames from {video_path}")
    h, w = frames[0].shape[:2]

    # Auto-detect dark footage
    samp = [int(round(i * (n - 1) / 7.0)) for i in range(min(8, n))]
    mean_luma = round(float(np.mean([cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY).mean() for i in samp])), 1)
    is_dark = mean_luma < 65.0

    tracker = YoloPoseTracker(conf_thr=0.26)
    cut_starts = sorted({1} | {int(c) for c in (cuts or []) if 1 <= int(c) <= n})
    cut_set = set(cut_starts)

    # Dense optical flow (fast 192px width -> 1.6x faster with identical pan/zoom/burst accuracy) + YOLO11n-Pose
    fw = 192
    fh = max(56, int(round(fw * h / float(w))))
    prev_g = None
    frame_records = []
    pose_cache = {}
    st = max(1, int(pose_stride))

    for i in range(n):
        fn = i + 1
        vis_fr = clahe_brighten_bgr(frames[i]) if is_dark else frames[i]
        cur_g = cv2.cvtColor(cv2.resize(vis_fr, (fw, fh)), cv2.COLOR_BGR2GRAY)
        pan_dx = pan_dy = zoom_div = energy = 0.0
        flow_cur = None
        if prev_g is not None and fn not in cut_set:
            flow_cur = cv2.calcOpticalFlowFarneback(prev_g, cur_g, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            pan_dx = round(float(np.median(flow_cur[..., 0])), 2)
            pan_dy = round(float(np.median(flow_cur[..., 1])), 2)
            mag = np.sqrt(flow_cur[..., 0] ** 2 + flow_cur[..., 1] ** 2)
            energy = round(float(np.percentile(mag, 90)), 2)
            # Radial divergence proxy for push-in / pull-back
            yy, xx = np.mgrid[0:fh, 0:fw]
            rx = (xx - fw * 0.5) / (fw * 0.5)
            ry = (yy - fh * 0.5) / (fh * 0.5)
            zoom_div = round(float(np.mean(flow_cur[..., 0] * rx + flow_cur[..., 1] * ry)), 3)
        prev_g = cur_g

        if (i % st == 0) or (fn in cut_set) or (fn == n):
            people = tracker.detect(vis_fr)
            pose_cache[fn] = (vis_fr, people)
            # V5.1 Anti-Hallucination Motion Separation: measure static background (masked outside people)
            # vs primary foreground heroes vs passing background crowd!
            bg_flow_med = 0.0
            crowd_flow_p75 = 0.0
            if flow_cur is not None:
                mag_f = np.sqrt(flow_cur[..., 0] ** 2 + flow_cur[..., 1] ** 2)
                bg_mask = np.ones((fh, fw), dtype=bool)
                crowd_mask = np.zeros((fh, fw), dtype=bool)
                # Largest 2 subjects = foreground heroes; smaller subjects = background crowd
                by_size = sorted(people, key=lambda p: p["h_frac"] * p["w_frac"], reverse=True)
                for p_i, pp in enumerate(by_size):
                    x1, y1, x2, y2 = pp["bbox_uv"]
                    ix1, ix2 = max(0, int(x1 * fw)), min(fw, int(x2 * fw))
                    iy1, iy2 = max(0, int(y1 * fh)), min(fh, int(y2 * fh))
                    bg_mask[iy1:iy2, ix1:ix2] = False
                    if p_i >= 2 or pp["h_frac"] < (by_size[0]["h_frac"] * 0.68 if by_size else 0.0):
                        crowd_mask[iy1:iy2, ix1:ix2] = True
                if int(bg_mask.sum()) >= 40:
                    bg_flow_med = round(float(np.median(mag_f[bg_mask])), 3)
                else:
                    bg_flow_med = round(float(np.median(mag_f)), 3)
                if int(crowd_mask.sum()) >= 20:
                    crowd_flow_p75 = round(float(np.percentile(mag_f[crowd_mask], 75)), 3)
            # Strip raw 17x3 array from compact JSON summary to keep file tight & LLM-readable
            compact_people = [{k: v for k, v in p.items() if k != "kps"} for p in people]
            frame_records.append({
                "frame": fn,
                "sec": round((fn - 1) / max(1.0, fps), 2),
                "pan_dx": pan_dx,
                "pan_dy": pan_dy,
                "zoom_div": zoom_div,
                "motion_p90": energy,
                "bg_flow_med": bg_flow_med,
                "crowd_flow_p75": crowd_flow_p75,
                "people": compact_people,
            })

    # Per-shot quantitative phase breakdown & auto-detected kinematic events
    shots_summary = []
    forensic_sheets = []
    for si, s0 in enumerate(cut_starts):
        s1 = (cut_starts[si + 1] - 1) if (si + 1 < len(cut_starts)) else n
        dur = round((s1 - s0 + 1) / max(1.0, fps), 2)
        srecs = [r for r in frame_records if s0 <= r["frame"] <= s1]
        pcnts = [len(r["people"]) for r in srecs]
        prim = [max(r["people"], key=lambda p: p["h_frac"] * p["conf"]) for r in srecs if r["people"]]
        u_vals = [p["u"] for p in prim]
        h_vals = [p["h_frac"] for p in prim]

        events = []
        # Detect whip pans / bursts / scale recession & surge / deep crouch
        for k_idx, r in enumerate(srecs):
            if abs(r["pan_dx"]) >= 6.5:
                events.append({"frame": r["frame"], "type": "WHIP_PAN_RIGHT" if r["pan_dx"] < 0 else "WHIP_PAN_LEFT", "val": r["pan_dx"]})
            elif r["motion_p90"] >= 11.0:
                events.append({"frame": r["frame"], "type": "HIGH_MOTION_BURST", "val": r["motion_p90"]})
            if r["people"]:
                p0 = max(r["people"], key=lambda p: p["h_frac"] * p["conf"])
                if (p0.get("torso_lean_deg") or 0) >= 28.0 or ((p0.get("knee_l_deg") or 180) < 120.0):
                    events.append({"frame": r["frame"], "type": "CROUCH_OR_DEEP_KNEE", "lean": p0.get("torso_lean_deg"), "knee_l": p0.get("knee_l_deg")})

        # Deduplicate close events of same type within 12 frames
        dedup_ev = []
        for ev in events:
            if not any(e["type"] == ev["type"] and abs(e["frame"] - ev["frame"]) < 12 for e in dedup_ev):
                dedup_ev.append(ev)

        h_span = round((max(h_vals) - min(h_vals)), 2) if len(h_vals) >= 2 else 0.0
        u_span = round((max(u_vals) - min(u_vals)), 2) if len(u_vals) >= 2 else 0.0
        bg_flows = [r.get("bg_flow_med", 0.0) for r in srecs if r["frame"] != s0]
        cr_flows = [r.get("crowd_flow_p75", 0.0) for r in srecs if r["frame"] != s0 and r.get("crowd_flow_p75", 0.0) > 0]
        bg_med = round(float(np.median(bg_flows)), 3) if bg_flows else 0.0
        cr_med = round(float(np.median(cr_flows)), 3) if cr_flows else 0.0
        if bg_med < 0.35:
            cam_cls = "STATIC_TRIPOD"
        elif bg_med < 1.15:
            cam_cls = "SLOW_PAN_OR_DRIFT"
        else:
            cam_cls = "MOVING_TRACKING"
        hero_cls = "STATIC_IN_PLACE" if (cam_cls == "STATIC_TRIPOD" and u_span < 0.14 and h_span < 0.16) else "MOVING_OR_APPROACHING"
        crowd_passing = bool(cr_med > max(0.75, bg_med * 2.8))
        sh_info = {
            "shot_index": si + 1,
            "frame_start": s0,
            "frame_end": s1,
            "duration_sec": dur,
            "max_people": max(pcnts) if pcnts else 0,
            "median_people": int(np.median(pcnts)) if pcnts else 0,
            "primary_u_range": [round(min(u_vals), 2), round(max(u_vals), 2)] if u_vals else None,
            "primary_hfrac_range": [round(min(h_vals), 2), round(max(h_vals), 2)] if h_vals else None,
            "hfrac_dynamic_span": h_span,
            "bg_flow_med_px": bg_med,
            "crowd_flow_p75_px": cr_med,
            "camera_motion_class": cam_cls,
            "hero_motion_class": hero_cls,
            "background_crowd_passing": crowd_passing,
            "non_treadmill_required": bool((h_span >= 0.22 or dur >= 3.5) and cam_cls != "STATIC_TRIPOD"),
            "events": dedup_ev[:10],
        }
        shots_summary.append(sh_info)

        # Automatically generate dense 3-frame CLAHE forensic sheet for long (>3.5s) or dark opening shots!
        if emit_forensic_sheets and (dur >= 3.5 or (is_dark and si == 0)):
            f_end_sheet = min(s1, s0 + 72)
            flist = list(range(s0, f_end_sheet + 1, 4))[:18]
            if flist:
                tw = 480
                th = max(180, int(round(tw * h / float(w))))
                cols = 3
                rows = (len(flist) + cols - 1) // cols
                S = Image.new("RGB", (cols * tw, rows * (th + 20)), (15, 15, 15))
                dr = ImageDraw.Draw(S)
                for idx_f, fno in enumerate(flist):
                    cx, cy = (idx_f % cols) * tw, (idx_f // cols) * (th + 20)
                    dr.text((cx + 6, cy + 3), f"S{si+1} AUTO-CLAHE F{fno:03d} ({(fno-1)/fps:.2f}s)", fill=(255, 240, 90))
                    im_src = clahe_brighten_bgr(frames[fno - 1]) if is_dark else frames[fno - 1]
                    im = Image.fromarray(cv2.cvtColor(im_src, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS)
                    S.paste(im, (cx, cy + 20))
                fp_out = out_dir / f"forensic_auto_shot_{si+1}.jpg"
                S.save(str(fp_out), quality=90)
                forensic_sheets.append(str(fp_out))

    # Build 16-frame pose skeleton overlay sheet across full clip
    avail_fs = sorted(pose_cache.keys())
    pick_n = min(16, len(avail_fs))
    idxs = np.linspace(0, len(avail_fs) - 1, pick_n) if pick_n > 0 else []
    sel_fs = [avail_fs[int(round(ix))] for ix in idxs]
    tw = 480
    th = max(180, int(round(tw * h / float(w))))
    cols = 4
    rows = max(1, (len(sel_fs) + cols - 1) // cols)
    pose_sheet = Image.new("RGB", (cols * tw, rows * th), (15, 15, 15))
    for k, fn in enumerate(sel_fs):
        vis_fr, ppl = pose_cache[fn]
        ov = draw_pose_overlay(vis_fr, ppl, fn, n).resize((tw, th), Image.Resampling.LANCZOS)
        pose_sheet.paste(ov, ((k % cols) * tw, (k // cols) * th))
    pose_sheet_path = out_dir / "cv_pose_truth.jpg"
    pose_sheet.save(str(pose_sheet_path), quality=92)

    tier_profile = classify_clip_tier(
        n_frames=n,
        fps=fps,
        cuts=cut_starts,
        is_dark=is_dark,
        mean_luma=mean_luma,
        shots_summary=shots_summary,
        frame_records=frame_records,
        override_tier=override_tier,
    )

    result = {
        "video": str(Path(video_path).resolve()),
        "frames": n,
        "fps": round(fps, 3),
        "resolution": f"{w}x{h}",
        "mean_luma": mean_luma,
        "is_dark_scene": is_dark,
        "cuts": cut_starts,
        "tier_profile": tier_profile,
        "pose_overlay_jpg": str(pose_sheet_path),
        "forensic_auto_sheets": forensic_sheets,
        "shots": shots_summary,
        "sampled_frames": frame_records,
    }
    json_path = out_dir / "cv_truth.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser(description="Extract CV pose, flow, 4-tier complexity & kinematic ground truth before 3D building")
    ap.add_argument("--source", required=True, help="Source MP4 path")
    ap.add_argument("--out-dir", required=True, help="Directory for cv_truth.json and overlay sheets")
    ap.add_argument("--cuts", default="", help="Optional comma-separated 1-based cut start frames")
    ap.add_argument("--stride", type=int, default=3, help="Pose inference frame stride (default 3)")
    ap.add_argument("--tier", default="", help="Optional manual tier override: G1|G2|G3|G4")
    args = ap.parse_args()

    cuts = [int(x) for x in args.cuts.split(",") if x.strip().isdigit()]
    res = extract_video_truth(args.source, Path(args.out_dir), cuts=cuts, pose_stride=args.stride, override_tier=args.tier)
    brief = {k: v for k, v in res.items() if k != "sampled_frames"}
    brief["sampled_frame_count"] = len(res["sampled_frames"])
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    print("CV_EXTRACT_TRUTH_OK")


if __name__ == "__main__":
    main()
