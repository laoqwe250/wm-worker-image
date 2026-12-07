#!/usr/bin/env python3
"""
build_qa_dashboard.py (V12.16 Industrial Offline HTML QA Review Dashboard for 3,000-5,000+ Clips)

Generates a zero-dependency, single-file offline `qa_dashboard.html` supporting:
  - Smooth pagination (24 / 48 / 96 cards/page, native lazy images) for 5,000+ clips (50,000s+ video).
  - Auto-discovery from `batch_queue.db` (SQLite), `manifest_v1.csv`, `qa_meta/{id}/`,
    `quarantine/{id}/`, `data/{id}/v1/`, AND flat `{id}/comparison.mp4` delivery folders.
  - Optional parallel `ffmpeg` `--extract-thumbs` generating crisp 2x2 4-frame comparison filmstrips
    (`~80KB` JPG) whenever `comparison.mp4` exists without pre-exported QA sheets.
  - Default sort: lowest visual critic score & quarantined/failed clips FIRST.
  - One-click score-band filters + deterministic **5% random audit sampler** for 90+ high-score clips.
  - Fullscreen lightbox with sheet/3x-closeup/video player toggle + critic JSON + timings breakdown.
  - Lightning keyboard review hotkeys:
      A = Approve & Next | R = Reject & Next | S = Skip | Left/Right = Prev/Next | V = Video/Image | Esc = Close
  - Persistent localStorage decisions + 1-click export:
      * `requeue_rejected.json` -> pass directly to `queue_dispatcher.py --requeue-file requeue_rejected.json`!
      * `qa_review_report.csv`  -> full review audit sheet for client delivery.

Usage:
  python build_qa_dashboard.py --root D:\\out_50k [--extract-thumbs] [--open]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import glob
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import webbrowser

_CACHED_FFMPEG: str | None = None


def _find_ffmpeg() -> str:
    global _CACHED_FFMPEG
    if _CACHED_FFMPEG is not None:
        return _CACHED_FFMPEG
    exe = shutil.which("ffmpeg")
    if exe:
        _CACHED_FFMPEG = exe
        return exe
    for cand in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.isfile(cand):
            _CACHED_FFMPEG = cand
            return cand
    try:
        import imageio_ffmpeg  # type: ignore
        p = imageio_ffmpeg.get_ffmpeg_exe()
        if p and os.path.isfile(p):
            _CACHED_FFMPEG = p
            return p
    except Exception:
        pass
    for pat in (
        str(Path.home() / ".gemini" / "antigravity" / "scratch" / "*" / ".venv" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*.exe"),
        str(Path(__file__).resolve().parent.parent / "tools" / "**" / "ffmpeg*.exe"),
    ):
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            _CACHED_FFMPEG = hits[0]
            return hits[0]
    _CACHED_FFMPEG = ""
    return ""


def _rel_url(base_dir: Path, target: Path) -> str:
    try:
        rel = target.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        rel = os.path.relpath(str(target.resolve()), str(base_dir.resolve())).replace("\\", "/")
    return "/".join(urllib.parse.quote(seg, safe=":@!$&'()*+,;=-._~") for seg in rel.split("/"))


def _extract_critic_score(verdict: dict | None) -> float | None:
    if not isinstance(verdict, dict):
        return None
    for k in ("overall_score", "score", "total_score", "final_score"):
        v = verdict.get(k)
        if isinstance(v, (int, float)):
            return round(float(v), 2)
    return None


def _probe_mp4_duration(mp4: Path) -> float:
    if not mp4.is_file():
        return 0.0
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            pr = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp4)],
                capture_output=True, text=True, timeout=6,
            )
            if pr.returncode == 0 and pr.stdout.strip():
                return round(float(pr.stdout.strip()), 2)
        except Exception:
            pass
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        try:
            pr = subprocess.run(
                [ffmpeg, "-nostdin", "-hide_banner", "-i", str(mp4)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
            )
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", pr.stderr or "")
            if m:
                return round(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)), 2)
        except Exception:
            pass
    return 0.0


def _make_strip_thumb(args_tuple: tuple[Path, Path]) -> tuple[str, bool, float]:
    mp4, out_jpg = args_tuple
    dur = _probe_mp4_duration(mp4)
    if out_jpg.is_file() and out_jpg.stat().st_size > 4000:
        return (str(out_jpg), True, dur)
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not mp4.is_file():
        return (str(out_jpg), False, dur)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    # Extract 4 evenly spaced comparison frames (12%, 37%, 63%, 88%) into a crisp 2x2 grid (~1280px wide)
    d = dur if dur > 0.4 else 4.0
    stamps = [max(0.05, d * p) for p in (0.12, 0.37, 0.63, 0.88)]
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for ts in stamps:
        cmd += ["-ss", f"{ts:.3f}", "-i", str(mp4)]
    cmd += [
        "-filter_complex",
        "[0:v]scale=640:-2[v0];[1:v]scale=640:-2[v1];[2:v]scale=640:-2[v2];[3:v]scale=640:-2[v3];"
        "[v0][v1]hstack=inputs=2[top];[v2][v3]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[out]",
        "-map", "[out]", "-frames:v", "1", "-q:v", "4", str(out_jpg),
    ]
    try:
        pr = subprocess.run(cmd, capture_output=True, timeout=30)
        ok = pr.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 2000
        return (str(out_jpg), ok, dur)
    except Exception:
        return (str(out_jpg), False, dur)


def _read_json_safe(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _verify_sha_quick(sha_path: Path, zip_path: Path) -> bool | None:
    if not sha_path.is_file() or not zip_path.is_file():
        return None
    try:
        raw = sha_path.read_text(encoding="utf-8").strip()
        return "  " in raw and len(raw.split("  ")[0]) == 64 and zip_path.stat().st_size > 1000
    except Exception:
        return False


def collect_records(
    root: Path,
    out_html_dir: Path,
    extract_thumbs: bool = False,
    workers: int = 8,
    thumb_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    records: dict[str, dict] = {}
    machines_meta: list[dict] = []
    rotations_meta: list[dict] = []
    batch_stats: dict = {}

    def _ensure(sid: str) -> dict:
        rec = records.get(sid)
        if rec is None:
            rec = {
                "shot_id": sid,
                "movie_title": sid.rsplit("-", 1)[0] if "-" in sid else sid,
                "status": "UNKNOWN",
                "pass_tier": "standard",
                "tier": "",
                "machine": "",
                "model": "",
                "critic_score": None,
                "critic_summary": "",
                "critic_issues": [],
                "video_duration_sec": 0.0,
                "elapsed_sec": 0.0,
                "rework_rounds": 0,
                "zip_bytes": 0,
                "zip_sha256": "",
                "sha_ok": None,
                "error_count": None,
                "error": "",
                "timings": {},
                "images": [],
                "video_url": "",
                "zip_url": "",
                "sha256_url": "",
                "baidu_url": "",
                "baidu_pwd": "",
                "_local_comp": None,
                "_qa_dir": None,
            }
            records[sid] = rec
        return rec

    # 1. SQLite batch_queue.db (primary authoritative source for dynamic queue batches)
    db_path = root / "batch_queue.db"
    if db_path.is_file():
        conn = sqlite3.connect(str(db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            for r in conn.execute("SELECT * FROM jobs ORDER BY shot_id ASC"):
                rec = _ensure(str(r["shot_id"]))
                rec["movie_title"] = str(r["movie_title"] or rec["movie_title"])
                rec["status"] = str(r["status"] or "PENDING")
                rec["pass_tier"] = str(r["pass_tier"] or "standard")
                rec["tier"] = str(r["tier"] or "")
                rec["machine"] = str(r["assigned_machine"] or "")
                rec["model"] = str(r["model_used"] or "")
                rec["critic_score"] = r["critic_score"]
                rec["video_duration_sec"] = round(float(r["video_duration_sec"] or 0.0), 2)
                rec["elapsed_sec"] = round(float(r["elapsed_sec"] or 0.0), 1)
                rec["rework_rounds"] = int(r["rework_rounds_used"] or 0)
                rec["zip_bytes"] = int(r["zip_bytes"] or 0)
                rec["zip_sha256"] = str(r["zip_sha256"] or "")
                rec["error"] = str(r["error"] or "")
                if r["timings_json"]:
                    try:
                        rec["timings"] = json.loads(r["timings_json"])
                    except Exception:
                        pass
                if r["critic_verdict_json"]:
                    try:
                        vd = json.loads(r["critic_verdict_json"])
                        if isinstance(vd, dict):
                            rec["critic_summary"] = str(vd.get("summary") or vd.get("reason") or vd.get("verdict") or "")[:300]
                            iss = vd.get("issues") or vd.get("defects") or vd.get("critical_issues") or []
                            if isinstance(iss, list):
                                rec["critic_issues"] = [str(x)[:200] for x in iss[:8]]
                    except Exception:
                        pass
                if r["qa_meta_dir"] and Path(r["qa_meta_dir"]).is_dir():
                    rec["_qa_dir"] = Path(r["qa_meta_dir"])
            for mr in conn.execute("SELECT * FROM machines ORDER BY name ASC"):
                machines_meta.append(dict(mr))
            has_rot = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rotation_events'"
            ).fetchone()
            if has_rot:
                for rr in conn.execute(
                    "SELECT id, ts, old_machine, old_slot, new_machine, new_slot, reason, success, detail "
                    "FROM rotation_events ORDER BY id DESC LIMIT 100"
                ):
                    rd = dict(rr)
                    rd["success"] = bool(rd["success"])
                    rotations_meta.append(rd)
            sr = conn.execute("SELECT value FROM batch_meta WHERE key='started_at'").fetchone()
            if sr:
                batch_stats["started_at"] = float(sr["value"])
        finally:
            conn.close()

    # 2. manifest_v1.csv (static dispatch / R2 exports)
    m_csv = root / "manifest_v1.csv"
    if m_csv.is_file():
        with m_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = (row.get("package_id") or "").strip()
                if not sid:
                    continue
                rec = _ensure(sid)
                st = (row.get("status") or "").strip()
                if rec["status"] == "UNKNOWN" and st:
                    rec["status"] = "PASS" if st == "SUCCESS" else st
                if not rec["zip_bytes"] and (row.get("zip_bytes") or "").isdigit():
                    rec["zip_bytes"] = int(row["zip_bytes"])
                if not rec["zip_sha256"] and row.get("zip_sha256"):
                    rec["zip_sha256"] = row["zip_sha256"].strip()
                if rec["critic_score"] is None and (row.get("critic_score") or "").strip():
                    try:
                        rec["critic_score"] = round(float(row["critic_score"]), 2)
                    except ValueError:
                        pass
                if not rec["machine"] and row.get("machine"):
                    rec["machine"] = row["machine"].strip()
                if row.get("pass_tier"):
                    rec["pass_tier"] = row["pass_tier"].strip()

    # 3. movie_titles_v1.csv
    t_csv = root / "movie_titles_v1.csv"
    if t_csv.is_file():
        with t_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                sid = (row.get("package_id") or "").strip()
                if sid in records and row.get("movie_title"):
                    records[sid]["movie_title"] = row["movie_title"].strip()

    # 4. Scan worker_report.json / worker_progress.jsonl
    wr_p = root / "worker_report.json"
    if wr_p.is_file():
        wd = _read_json_safe(wr_p)
        for item in (wd or {}).get("results") or []:
            sid = str(item.get("shot_id") or "").strip()
            if not sid:
                continue
            rec = _ensure(sid)
            st = str(item.get("status") or "")
            if rec["status"] == "UNKNOWN" and st:
                rec["status"] = "PASS" if st == "SUCCESS" else ("QUARANTINED" if st == "QUARANTINED_NEEDS_HUMAN" else st)
            if rec["critic_score"] is None:
                rec["critic_score"] = item.get("critic_score") or _extract_critic_score(item.get("critic_verdict"))
            if not rec["tier"] and item.get("tier"):
                rec["tier"] = str(item["tier"])
            if not rec["elapsed_sec"] and item.get("elapsed_sec"):
                rec["elapsed_sec"] = round(float(item["elapsed_sec"]), 1)
            if not rec["timings"] and isinstance(item.get("timings_sec"), dict):
                rec["timings"] = item["timings_sec"]
            if not rec["error"] and item.get("error"):
                rec["error"] = str(item["error"])[:800]

    # 5. Scan data/{shot_id}/v1/ AND flat {shot_id}/ delivery folders
    data_dir = root / "data"
    if data_dir.is_dir():
        for sd in sorted(data_dir.iterdir()):
            v1 = sd / "v1"
            if not (sd.is_dir() and v1.is_dir()):
                continue
            sid = sd.name
            rec = _ensure(sid)
            comp = v1 / "comparison.mp4"
            zp = v1 / f"{sid}.zip"
            sp = v1 / f"{sid}.zip.sha256"
            if comp.is_file():
                rec["_local_comp"] = comp
                rec["video_url"] = _rel_url(out_html_dir, comp)
            if zp.is_file():
                rec["zip_bytes"] = rec["zip_bytes"] or zp.stat().st_size
                if not rec["zip_url"]:
                    rec["zip_url"] = _rel_url(out_html_dir, zp)
                if rec["status"] == "UNKNOWN":
                    rec["status"] = "PASS"
            if sp.is_file():
                rec["sha_ok"] = _verify_sha_quick(sp, zp)
                if not rec["sha256_url"]:
                    rec["sha256_url"] = _rel_url(out_html_dir, sp)
                if not rec["zip_sha256"]:
                    rec["zip_sha256"] = sp.read_text(encoding="utf-8", errors="ignore").strip().split()[0]

    # Flat delivery dirs: e.g. 交付成果_新建文件夹6_V1210_4090/{shot_id}/comparison.mp4
    skip_dirs = {"data", "repair", "quarantine", "qa_meta", "__pycache__"}
    for sd in sorted(root.iterdir()):
        if not sd.is_dir() or sd.name in skip_dirs or sd.name.startswith("."):
            continue
        comp = sd / "comparison.mp4"
        zp = sd / f"{sd.name}.zip"
        sp = sd / f"{sd.name}.zip.sha256"
        if not (comp.is_file() or zp.is_file()):
            continue
        rec = _ensure(sd.name)
        if comp.is_file() and rec["_local_comp"] is None:
            rec["_local_comp"] = comp
            rec["video_url"] = _rel_url(out_html_dir, comp)
        if zp.is_file():
            rec["zip_bytes"] = rec["zip_bytes"] or zp.stat().st_size
            if rec["status"] == "UNKNOWN":
                rec["status"] = "PASS"
        if sp.is_file():
            rec["sha_ok"] = _verify_sha_quick(sp, zp)
            if not rec["zip_sha256"]:
                rec["zip_sha256"] = sp.read_text(encoding="utf-8", errors="ignore").strip().split()[0]

    # 6. Scan qa_meta/{shot_id}/ & quarantine/{shot_id}/ for lightweight JPG sheets + critic/audit JSONs
    for sub, is_q in (("qa_meta", False), ("quarantine", True)):
        sdir = root / sub
        if not sdir.is_dir():
            continue
        for sd in sorted(sdir.iterdir()):
            if not sd.is_dir():
                continue
            sid = sd.name
            rec = _ensure(sid)
            if is_q and rec["status"] == "UNKNOWN":
                rec["status"] = "QUARANTINED"
            ms = _read_json_safe(sd / "meta_summary.json")
            if ms:
                if rec["critic_score"] is None and ms.get("critic_score") is not None:
                    rec["critic_score"] = ms["critic_score"]
                if not rec["tier"] and ms.get("tier"):
                    rec["tier"] = str(ms["tier"])
                if not rec["video_duration_sec"] and ms.get("video_duration_sec"):
                    rec["video_duration_sec"] = round(float(ms["video_duration_sec"]), 2)
                if not rec["model"] and ms.get("model"):
                    rec["model"] = str(ms["model"])
                if not rec["timings"] and isinstance(ms.get("timings_sec"), dict):
                    rec["timings"] = ms["timings_sec"]
                if not rec["elapsed_sec"] and isinstance(ms.get("timings_sec"), dict):
                    rec["elapsed_sec"] = round(float(ms["timings_sec"].get("total_s") or 0.0), 1)
                if not rec["zip_bytes"] and ms.get("zip_bytes"):
                    rec["zip_bytes"] = int(ms["zip_bytes"])
                if not rec["zip_sha256"] and ms.get("zip_sha256"):
                    rec["zip_sha256"] = str(ms["zip_sha256"])
            vfiles = sorted(sd.glob("critic_verdict_r*.json"))
            if vfiles:
                vd = _read_json_safe(vfiles[-1])
                if vd:
                    if rec["critic_score"] is None:
                        rec["critic_score"] = _extract_critic_score(vd)
                    if not rec["critic_summary"]:
                        rec["critic_summary"] = str(vd.get("summary") or vd.get("reason") or vd.get("verdict") or "")[:300]
                    if not rec["critic_issues"]:
                        iss = vd.get("issues") or vd.get("defects") or vd.get("critical_issues") or []
                        if isinstance(iss, list):
                            rec["critic_issues"] = [str(x)[:200] for x in iss[:8]]
            aud = _read_json_safe(sd / "audit_report.json")
            if aud and rec["error_count"] is None and "error_count" in aud:
                rec["error_count"] = int(aud["error_count"])
                if not rec["error"] and aud.get("errors"):
                    rec["error"] = " | ".join(str(x) for x in aud["errors"][:4])[:800]
            comp_q = sd / "comparison.mp4"
            if comp_q.is_file() and rec["_local_comp"] is None:
                rec["_local_comp"] = comp_q
                rec["video_url"] = _rel_url(out_html_dir, comp_q)
            seen_u = {im["url"] for im in rec["images"]}
            for jp in sorted(list(sd.glob("*.jpg")) + list(sd.glob("*.jpeg")) + list(sd.glob("*.png"))):
                u = _rel_url(out_html_dir, jp)
                if u not in seen_u:
                    lbl = "3×特写" if "closeup" in jp.name.lower() else jp.stem
                    rec["images"].append({"name": jp.name, "label": lbl, "url": u})
                    seen_u.add(u)

    # 6b. Merge direct R2 HTTPS download links (`download_links.json`) if present
    dl_doc = _read_json_safe(root / "download_links.json")
    for dl_it in (dl_doc or {}).get("items") or []:
        sid = str(dl_it.get("shot_id") or "").strip()
        if not sid:
            continue
        rec = _ensure(sid)
        if dl_it.get("zip_url"):
            rec["zip_url"] = str(dl_it["zip_url"])
        if dl_it.get("sha256_url"):
            rec["sha256_url"] = str(dl_it["sha256_url"])
        if dl_it.get("comparison_url") and not rec["video_url"]:
            rec["video_url"] = str(dl_it["comparison_url"])

    # 6c. Merge Baidu Netdisk share links (`baidu_links.json`) if present
    bd_doc = _read_json_safe(root / "baidu_links.json")
    for bd_it in (bd_doc or {}).get("items") or []:
        sid = str(bd_it.get("shot_id") or "").strip()
        if not sid:
            continue
        rec = _ensure(sid)
        if bd_it.get("share_url"):
            rec["baidu_url"] = str(bd_it["share_url"])
            rec["baidu_pwd"] = str(bd_it.get("share_pwd") or "")

    # 7. Optional parallel ffmpeg 4-frame comparison filmstrip extraction for clips with local mp4 & no JPG sheets
    if extract_thumbs:
        t_root = Path(thumb_dir).resolve() if thumb_dir is not None else (root / "qa_meta")
        jobs_ff = []
        sid_for_idx = []
        for sid, rec in sorted(records.items()):
            if rec["_local_comp"] is not None and not rec["images"]:
                out_jpg = t_root / sid / "auto_strip_4f.jpg"
                jobs_ff.append((rec["_local_comp"], out_jpg))
                sid_for_idx.append(sid)
        if jobs_ff:
            with ThreadPoolExecutor(max_workers=max(1, min(16, int(workers)))) as pool:
                outs = list(pool.map(_make_strip_thumb, jobs_ff))
            for sid, (jpg_s, ok, dur) in zip(sid_for_idx, outs):
                rec = records[sid]
                if dur > 0 and rec["video_duration_sec"] <= 0:
                    rec["video_duration_sec"] = dur
                if ok:
                    rec["images"].append({
                        "name": "auto_strip_4f.jpg",
                        "label": "4帧对比条带",
                        "url": _rel_url(out_html_dir, Path(jpg_s)),
                    })

    # Clean private keys & assign deterministic hash bucket for reproducible 5% random sampling of 90+ clips
    items = []
    for sid, rec in sorted(records.items()):
        rec.pop("_local_comp", None)
        rec.pop("_qa_dir", None)
        h_num = int(hashlib.md5(sid.encode("utf-8")).hexdigest()[:8], 16) % 100
        rec["sample_bucket"] = h_num  # 0..99 (< 5 => 5% random audit sample)
        items.append(rec)

    # Default sort: QUARANTINED / FAILED / NEEDS_REVIEW first, then lowest critic_score first!
    st_prio = {"FAILED": 0, "QUARANTINED": 1, "NEEDS_REVIEW": 2, "RESCUE_PENDING": 3, "RUNNING": 4, "PENDING": 5, "PASS": 6, "UNKNOWN": 7}
    items.sort(key=lambda r: (
        st_prio.get(r["status"], 9),
        r["critic_score"] if r["critic_score"] is not None else 999.0,
        r["shot_id"],
    ))

    meta = {
        "root_name": root.name,
        "root_key": hashlib.md5(str(root.resolve()).encode("utf-8")).hexdigest()[:12],
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_clips": len(items),
        "total_video_sec": round(sum(float(x["video_duration_sec"] or 0.0) for x in items), 1),
        "machines": machines_meta,
        "rotations": rotations_meta,
        "started_at": batch_stats.get("started_at"),
    }
    return items, meta


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>白模批量 QA 质检看板 — __TITLE__</title>
<style>
  :root {
    --bg: #0d1016; --panel: #151a23; --panel2: #1c2230; --border: #2a3244;
    --text: #e6ebf5; --muted: #8b95ab; --accent: #5b9dff;
    --green: #22c55e; --yellow: #f59e0b; --red: #ef4444; --purple: #a78bfa; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }
  header { position: sticky; top: 0; z-index: 20; background: rgba(13,16,22,.94); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); padding: 12px 20px; }
  .top-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: .2px; display: flex; align-items: center; gap: 8px; }
  .badge-ver { font-size: 11px; background: #1e2a45; color: var(--accent); padding: 2px 7px; border-radius: 99px; border: 1px solid #304570; }
  .meta-sub { font-size: 12px; color: var(--muted); }
  .actions { display: flex; flex-wrap: wrap; gap: 8px; }
  button, select, input[type="text"] {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 11px; font-size: 12.5px; cursor: pointer; transition: .15s;
  }
  button:hover { border-color: var(--accent); background: #222a3a; }
  button.primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }
  button.primary:hover { background: #1d4ed8; }
  button.danger { background: #7f1d1d; border-color: #ef4444; color: #fecaca; font-weight: 600; }
  button.danger:hover { background: #991b1b; }
  button.ok { background: #14532d; border-color: #22c55e; color: #bbf7d0; font-weight: 600; }
  button.ok:hover { background: #166534; }
  input[type="text"] { cursor: text; min-width: 210px; }

  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 8px; padding: 12px 20px 4px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .kpi.g .val { color: var(--green); } .kpi.r .val { color: var(--red); } .kpi.y .val { color: var(--yellow); }
  .kpi.p .val { color: var(--purple); } .kpi.c .val { color: var(--cyan); }

  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 20px; border-bottom: 1px solid var(--border); background: #11151d; }
  .pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill { font-size: 12px; padding: 5px 10px; border-radius: 99px; background: var(--panel); border: 1px solid var(--border); color: var(--muted); cursor: pointer; }
  .pill.active { background: #1d3563; border-color: var(--accent); color: #fff; font-weight: 600; }
  .spacer { flex: 1; }

  .machines-bar { display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 20px 0; font-size: 11.5px; }
  .mchip { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; color: var(--muted); }
  .mchip b { color: var(--text); }
  .mchip.ONLINE { border-color: #1e4d34; } .mchip.COOLDOWN { border-color: #78350f; color: #fcd34d; } .mchip.OFFLINE { border-color: #7f1d1d; color: #fca5a5; }
  .rotations-bar { padding: 6px 20px 0; font-size: 11.5px; }
  .rot-details { background: var(--panel); border: 1px solid #2b3a55; border-radius: 7px; padding: 5px 10px; color: var(--muted); }
  .rot-details summary { cursor: pointer; color: #cbd5e1; user-select: none; }
  .rot-list { margin-top: 6px; display: flex; flex-direction: column; gap: 3px; max-height: 150px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11px; }
  .rot-ok { color: #86efac; } .rot-fail { color: #fca5a5; }

  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 14px; padding: 16px 20px; }
  .card { background: var(--panel); border: 1.5px solid var(--border); border-radius: 11px; overflow: hidden; display: flex; flex-direction: column; transition: border-color .15s, transform .12s; }
  .card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .card.dec-approved { border-color: var(--green); box-shadow: 0 0 0 1px rgba(34,197,94,.25); }
  .card.dec-rejected { border-color: var(--red); box-shadow: 0 0 0 1px rgba(239,68,68,.3); }
  .thumb-wrap { position: relative; background: #07090d; min-height: 185px; max-height: 280px; overflow: hidden; cursor: pointer; display: flex; align-items: center; justify-content: center; }
  .thumb-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .thumb-empty { color: var(--muted); font-size: 12px; padding: 28px 14px; text-align: center; }
  .tag-tl { position: absolute; top: 8px; left: 8px; display: flex; gap: 5px; flex-wrap: wrap; }
  .tag-tr { position: absolute; top: 8px; right: 8px; }
  .tag { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px; backdrop-filter: blur(6px); }
  .st-PASS { background: rgba(20,83,45,.88); color: #86efac; border: 1px solid #22c55e; }
  .st-QUARANTINED, .st-FAILED { background: rgba(127,29,29,.9); color: #fecaca; border: 1px solid #ef4444; }
  .st-NEEDS_REVIEW, .st-RESCUE_PENDING { background: rgba(120,53,15,.9); color: #fde68a; border: 1px solid #f59e0b; }
  .st-RUNNING { background: rgba(30,58,138,.9); color: #bfdbfe; border: 1px solid #60a5fa; }
  .st-PENDING, .st-UNKNOWN { background: rgba(30,41,59,.88); color: #cbd5e1; border: 1px solid #475569; }
  .sc-hi { background: rgba(20,83,45,.9); color: #86efac; } .sc-mid { background: rgba(120,53,15,.9); color: #fde68a; } .sc-lo { background: rgba(127,29,29,.92); color: #fecaca; }
  .tag-tier { background: rgba(15,23,42,.82); color: var(--cyan); border: 1px solid #164e63; }
  .tag-rescue { background: rgba(88,28,135,.88); color: #e9d5ff; border: 1px solid #a855f7; }

  .card-body { padding: 10px 12px; display: flex; flex-direction: column; gap: 6px; flex: 1; }
  .sid { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 13px; font-weight: 700; word-break: break-all; cursor: pointer; }
  .sid:hover { color: var(--accent); }
  .sub { font-size: 11.5px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 8px; }
  .err-snippet { font-size: 11px; color: #fca5a5; background: #261316; border: 1px solid #5c2026; border-radius: 5px; padding: 4px 7px; max-height: 44px; overflow: hidden; text-overflow: ellipsis; }
  .card-foot { display: flex; gap: 6px; padding: 8px 12px 10px; border-top: 1px solid #1f2634; }
  .card-foot button { flex: 1; padding: 5px 6px; font-size: 12px; }

  .pager { display: flex; align-items: center; justify-content: center; gap: 10px; padding: 14px 20px 34px; }
  .empty-state { text-align: center; color: var(--muted); padding: 60px 20px; font-size: 14px; }

  /* Fullscreen Lightbox Modal */
  .modal-bg { position: fixed; inset: 0; z-index: 100; background: rgba(5,7,11,.92); display: none; flex-direction: column; }
  .modal-bg.open { display: flex; }
  .modal-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 18px; border-bottom: 1px solid var(--border); background: #0f131b; }
  .modal-main { flex: 1; display: grid; grid-template-columns: 1fr 330px; min-height: 0; }
  @media (max-width: 980px) { .modal-main { grid-template-columns: 1fr; } }
  .viewer { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 12px; overflow: auto; background: #06080c; }
  .viewer img, .viewer video { max-width: 100%; max-height: calc(100vh - 150px); border-radius: 6px; border: 1px solid var(--border); }
  .tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .side { border-left: 1px solid var(--border); background: var(--panel); padding: 14px; overflow-y: auto; font-size: 12.5px; display: flex; flex-direction: column; gap: 10px; }
  .side h3 { margin: 0 0 4px; font-size: 13px; color: var(--accent); }
  .kv { display: grid; grid-template-columns: 95px 1fr; gap: 4px 8px; font-size: 12px; }
  .kv span:nth-child(odd) { color: var(--muted); }
  pre.box { margin: 0; white-space: pre-wrap; word-break: break-word; background: #0c1017; border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 11px; color: #cbd5e1; max-height: 200px; overflow: auto; }
  .kbd { display: inline-block; padding: 1px 5px; font-size: 11px; border: 1px solid #475569; border-radius: 4px; background: #1e293b; color: #e2e8f0; font-family: monospace; }
  .modal-foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 18px; border-top: 1px solid var(--border); background: #0f131b; }
  textarea.note { width: 100%; min-height: 56px; background: #0c1017; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <div>
      <h1>白模批量 QA 质检看板 <span class="badge-ver">V12.18 Live+Offline</span></h1>
      <div class="meta-sub" id="metaSub"></div>
    </div>
    <div class="actions">
      <button class="primary" onclick="openModalAt(0)" title="从当前筛选第 1 条开始快捷键速审">开始快捷键速审</button>
      <button class="danger" onclick="exportRequeueJson()">导出回炉清单 (.json)</button>
      <button onclick="exportReportCsv()">导出审核单 (.csv)</button>
      <button onclick="clearDecisions()" title="清空本机浏览器中保存的通过/打回标记">重置标记</button>
    </div>
  </div>
</header>

<section class="kpis" id="kpis"></section>
<section class="machines-bar" id="machinesBar"></section>
<section class="rotations-bar" id="rotationsBar" style="display:none"></section>

<section class="toolbar">
  <div class="pills" id="filterPills"></div>
  <div class="spacer"></div>
  <input type="text" id="searchBox" placeholder="搜索 shot_id / 片名 / 机器 / 报错..." oninput="onFilterChange()" />
  <select id="tierFilter" onchange="onFilterChange()">
    <option value="">全部难度</option>
    <option value="G1">G1</option><option value="G2">G2</option><option value="G3">G3</option><option value="G4">G4</option>
  </select>
  <select id="sortBy" onchange="onFilterChange()">
    <option value="risk">默认：问题/低分优先</option>
    <option value="score_asc">裁判分：低 → 高</option>
    <option value="score_desc">裁判分：高 → 低</option>
    <option value="dur_desc">时长：长 → 短</option>
    <option value="elapsed_desc">耗时：慢 → 快</option>
    <option value="id_asc">ID：A → Z</option>
  </select>
  <select id="pageSize" onchange="onFilterChange()">
    <option value="24" selected>24 / 页</option>
    <option value="48">48 / 页</option>
    <option value="96">96 / 页</option>
  </select>
</section>

<main class="grid" id="grid"></main>
<div class="pager" id="pager"></div>

<div class="modal-bg" id="modal">
  <div class="modal-top">
    <div><b id="mTitle" style="font-family:monospace;font-size:15px"></b> <span id="mBadges"></span></div>
    <div style="display:flex;gap:8px;align-items:center">
      <span id="mIdx" style="font-size:12px;color:var(--muted)"></span>
      <button onclick="closeModal()">关闭 (<span class="kbd">Esc</span>)</button>
    </div>
  </div>
  <div class="modal-main">
    <div class="viewer">
      <div class="tabs" id="mTabs"></div>
      <div id="mMedia" style="width:100%;display:flex;justify-content:center"></div>
    </div>
    <aside class="side" id="mSide"></aside>
  </div>
  <div class="modal-foot">
    <div style="font-size:12px;color:var(--muted)">
      快捷键：<span class="kbd">A</span> 通过并下一条 · <span class="kbd">R</span> 打回回炉并下一条 · <span class="kbd">S</span> 清除标记 · <span class="kbd">←</span>/<span class="kbd">→</span> 上/下一条 · <span class="kbd">V</span> 切视频
    </div>
    <div style="display:flex;gap:8px">
      <button onclick="stepModal(-1)">← 上一条</button>
      <button onclick="setDecisionCurrent('')">清除 (<span class="kbd">S</span>)</button>
      <button class="danger" onclick="setDecisionCurrent('rejected', true)">打回回炉 (<span class="kbd">R</span>)</button>
      <button class="ok" onclick="setDecisionCurrent('approved', true)">通过 (<span class="kbd">A</span>)</button>
      <button onclick="stepModal(1)">下一条 →</button>
    </div>
  </div>
</div>

<script id="qa-data" type="application/json">__DATA_JSON__</script>
<script>
const PAYLOAD = JSON.parse(document.getElementById('qa-data').textContent);
const ITEMS = PAYLOAD.items || [];
const META = PAYLOAD.meta || {};
const STORE_KEY = 'wm_qa_decisions_v1_' + (META.root_key || 'default');
const NOTE_KEY = 'wm_qa_notes_v1_' + (META.root_key || 'default');

let decisions = {};
let notes = {};
try { decisions = JSON.parse(localStorage.getItem(STORE_KEY) || '{}'); } catch {}
try { notes = JSON.parse(localStorage.getItem(NOTE_KEY) || '{}'); } catch {}

let activeFilter = 'all';
let page = 1;
let filtered = [];
let modalPos = -1;
let modalTab = 0;

function saveStore() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(decisions)); localStorage.setItem(NOTE_KEY, JSON.stringify(notes)); } catch {}
}

function fmtBytes(b) {
  if (!b) return '-';
  if (b >= 1e9) return (b/1e9).toFixed(2) + ' GB';
  if (b >= 1e6) return (b/1e6).toFixed(1) + ' MB';
  return Math.round(b/1e3) + ' KB';
}

function fmtSec(s) {
  if (!s) return '-';
  if (s >= 3600) return (s/3600).toFixed(2) + ' h';
  if (s >= 60) return (s/60).toFixed(1) + ' m';
  return Number(s).toFixed(1) + ' s';
}

function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function scoreClass(sc) {
  if (sc == null) return '';
  return sc >= 90 ? 'sc-hi' : (sc >= 80 ? 'sc-mid' : 'sc-lo');
}

function countBy() {
  let pass=0, quar=0, fail=0, need=0, pend=0, resc=0, appr=0, rej=0, sumSc=0, nSc=0, passSec=0, lo=0, mid=0, hi=0, hi5=0;
  for (const it of ITEMS) {
    if (it.status==='PASS') { pass++; passSec += (it.video_duration_sec||0); }
    else if (it.status==='QUARANTINED') quar++;
    else if (it.status==='FAILED') fail++;
    else if (it.status==='NEEDS_REVIEW') need++;
    else if (it.status==='RESCUE_PENDING') resc++;
    else if (it.status==='PENDING' || it.status==='RUNNING') pend++;
    const d = decisions[it.shot_id];
    if (d==='approved') appr++;
    else if (d==='rejected') rej++;
    if (it.critic_score != null) {
      sumSc += it.critic_score; nSc++;
      if (it.critic_score < 80) lo++;
      else if (it.critic_score < 90) mid++;
      else { hi++; if ((it.sample_bucket ?? 99) < 5) hi5++; }
    }
  }
  return { pass, quar, fail, need, pend, resc, appr, rej, avgSc: nSc ? (sumSc/nSc).toFixed(1) : '-', passSec, lo, mid, hi, hi5 };
}

function renderHeader() {
  const c = countBy();
  const totMin = ((META.total_video_sec||0)/60).toFixed(1);
  document.getElementById('metaSub').textContent =
    `目录: ${META.root_name || '-'} · 总视频: ${META.total_video_sec || 0} 秒 (${totMin} 分钟) · 生成于 ${META.generated_at || '-'}`;
  const done = c.pass + c.quar + c.fail + c.need;
  const pr = done ? ((c.pass/done)*100).toFixed(1)+'%' : '-';
  document.getElementById('kpis').innerHTML = `
    <div class="kpi"><div class="lbl">总条数</div><div class="val">${ITEMS.length}</div></div>
    <div class="kpi g"><div class="lbl">自动 PASS (${pr})</div><div class="val">${c.pass}</div></div>
    <div class="kpi r"><div class="lbl">隔离 / 失败</div><div class="val">${c.quar + c.fail}</div></div>
    <div class="kpi y"><div class="lbl">待复核 / 待捞回</div><div class="val">${c.need + c.resc}</div></div>
    <div class="kpi c"><div class="lbl">平均裁判分</div><div class="val">${c.avgSc}</div></div>
    <div class="kpi p"><div class="lbl">总视频秒数</div><div class="val">${Math.round(META.total_video_sec||0)}s</div></div>
    <div class="kpi g"><div class="lbl">人工已通过</div><div class="val">${c.appr}</div></div>
    <div class="kpi r"><div class="lbl">人工打回回炉</div><div class="val">${c.rej}</div></div>
  `;
  const mb = document.getElementById('machinesBar');
  if (META.machines && META.machines.length) {
    mb.innerHTML = META.machines.map(m =>
      `<div class="mchip ${escHtml(m.status)}"><b>${escHtml(m.name)}</b> [${escHtml(m.slot||'-')}] ${escHtml(m.status)} · PASS ${m.completed_cnt} (捞回 ${m.rescue_pass_cnt||0}) · 429 ${m.rate_limit_hits||0}</div>`
    ).join('');
  } else mb.innerHTML = '';

  const rb = document.getElementById('rotationsBar');
  const rots = META.rotations || [];
  if (rots.length) {
    const okCnt = rots.filter(r => r.success).length;
    const failCnt = rots.length - okCnt;
    rb.style.display = 'block';
    rb.innerHTML = `<details class="rot-details"><summary>🔄 <b>1:1 槽位轮换记录</b>：共 ${rots.length} 次（<span class="rot-ok">成功 ${okCnt}</span>${failCnt ? ` / <span class="rot-fail">失败 ${failCnt}</span>` : ''}）· 点击展开</summary><div class="rot-list">${
      rots.map(r => {
        const dt = r.ts ? new Date(r.ts * 1000).toLocaleString() : '-';
        const from = r.old_machine ? `${r.old_machine}(${r.old_slot||'-'})` : '补位开机';
        const to = r.new_machine ? `${r.new_machine}(${r.new_slot||'-'})` : '仅关机';
        return `<div class="${r.success?'rot-ok':'rot-fail'}">[${escHtml(dt)}] ${r.success?'✓':'✗'} ${escHtml(from)} → ${escHtml(to)} · ${escHtml(r.reason||'')}${r.detail ? ' · ' + escHtml(r.detail) : ''}</div>`;
      }).join('')
    }</div></details>`;
  } else {
    rb.style.display = 'none';
    rb.innerHTML = '';
  }

  const defs = [
    ['all', `全部 (${ITEMS.length})`],
    ['unreviewed', `未审 (${ITEMS.length - c.appr - c.rej})`],
    ['issues', `隔离/失败 (${c.quar + c.fail + c.need})`],
    ['sc_lo', `低分 <80 (${c.lo})`],
    ['sc_mid', `中分 80–89 (${c.mid})`],
    ['sc_hi5', `高分 90+ 5%抽检 (${c.hi5})`],
    ['sc_hi', `高分 90+ (${c.hi})`],
    ['pass', `PASS (${c.pass})`],
    ['approved', `已通过 (${c.appr})`],
    ['rejected', `待回炉 (${c.rej})`],
  ];
  document.getElementById('filterPills').innerHTML = defs.map(([k, txt]) =>
    `<button class="pill ${activeFilter===k?'active':''}" onclick="setFilter('${k}')">${escHtml(txt)}</button>`
  ).join('');
}

function setFilter(k) { activeFilter = k; page = 1; renderAll(); }
function onFilterChange() { page = 1; renderAll(); }

function applyFilterSort() {
  const q = (document.getElementById('searchBox').value || '').trim().toLowerCase();
  const tf = document.getElementById('tierFilter').value;
  const sb = document.getElementById('sortBy').value;

  filtered = ITEMS.filter(it => {
    const d = decisions[it.shot_id] || '';
    if (activeFilter==='unreviewed' && d) return false;
    if (activeFilter==='issues' && !['QUARANTINED','FAILED','NEEDS_REVIEW'].includes(it.status)) return false;
    if (activeFilter==='sc_lo' && !(it.critic_score != null && it.critic_score < 80)) return false;
    if (activeFilter==='sc_mid' && !(it.critic_score != null && it.critic_score >= 80 && it.critic_score < 90)) return false;
    if (activeFilter==='sc_hi' && !(it.critic_score != null && it.critic_score >= 90)) return false;
    if (activeFilter==='sc_hi5' && !(it.critic_score != null && it.critic_score >= 90 && (it.sample_bucket ?? 99) < 5)) return false;
    if (activeFilter==='pass' && it.status!=='PASS') return false;
    if (activeFilter==='approved' && d!=='approved') return false;
    if (activeFilter==='rejected' && d!=='rejected') return false;
    if (tf && !(it.tier||'').toUpperCase().startsWith(tf)) return false;
    if (q) {
      const hay = `${it.shot_id} ${it.movie_title} ${it.machine} ${it.error} ${it.critic_summary} ${it.status}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const prio = {FAILED:0, QUARANTINED:1, NEEDS_REVIEW:2, RESCUE_PENDING:3, RUNNING:4, PENDING:5, PASS:6, UNKNOWN:7};
  filtered.sort((a,b) => {
    if (sb==='score_asc') return (a.critic_score ?? 999) - (b.critic_score ?? 999) || a.shot_id.localeCompare(b.shot_id);
    if (sb==='score_desc') return (b.critic_score ?? -1) - (a.critic_score ?? -1) || a.shot_id.localeCompare(b.shot_id);
    if (sb==='dur_desc') return (b.video_duration_sec||0) - (a.video_duration_sec||0);
    if (sb==='elapsed_desc') return (b.elapsed_sec||0) - (a.elapsed_sec||0);
    if (sb==='id_asc') return a.shot_id.localeCompare(b.shot_id);
    return (prio[a.status]??9)-(prio[b.status]??9) || (a.critic_score ?? 999)-(b.critic_score ?? 999) || a.shot_id.localeCompare(b.shot_id);
  });
}

function renderGrid() {
  const ps = Number(document.getElementById('pageSize').value || 24);
  const pages = Math.max(1, Math.ceil(filtered.length / ps));
  if (page > pages) page = pages;
  const start = (page - 1) * ps;
  const slice = filtered.slice(start, start + ps);
  const grid = document.getElementById('grid');

  if (!slice.length) {
    grid.innerHTML = `<div class="empty-state" style="grid-column:1/-1">当前筛选条件下没有视频记录。</div>`;
  } else {
    grid.innerHTML = slice.map((it, idx) => {
      const gIdx = start + idx;
      const d = decisions[it.shot_id] || '';
      const img0 = it.images && it.images.length ? it.images[0].url : '';
      const thumbHtml = img0
        ? `<img loading="lazy" src="${img0}" alt="${escHtml(it.shot_id)}" />`
        : `<div class="thumb-empty">${it.video_url ? '无预提拼图（点击播放 comparison.mp4）<br/><small>可用 --extract-thumbs 生成 4 帧条带</small>' : '尚无本地预览图'}</div>`;
      const scBadge = it.critic_score != null ? `<span class="tag ${scoreClass(it.critic_score)}">${it.critic_score} 分</span>` : '';
      const tierBadge = it.tier ? `<span class="tag tag-tier">${escHtml(it.tier.slice(0,2))}</span>` : '';
      const rescBadge = it.pass_tier==='rescue_xhigh' ? `<span class="tag tag-rescue">xhigh</span>` : '';
      const errHtml = it.error ? `<div class="err-snippet" title="${escHtml(it.error)}">${escHtml(it.error)}</div>` : '';
      return `
        <article class="card ${d ? 'dec-'+d : ''}">
          <div class="thumb-wrap" onclick="openModalAt(${gIdx})">
            ${thumbHtml}
            <div class="tag-tl"><span class="tag st-${escHtml(it.status)}">${escHtml(it.status)}</span>${tierBadge}${rescBadge}</div>
            <div class="tag-tr">${scBadge}</div>
          </div>
          <div class="card-body">
            <div class="sid" onclick="openModalAt(${gIdx})">${escHtml(it.shot_id)}</div>
            <div class="sub">
              <span>时长 ${it.video_duration_sec ? it.video_duration_sec+'s' : '-'}</span>
              <span>ZIP ${fmtBytes(it.zip_bytes)}</span>
              ${it.elapsed_sec ? `<span>耗时 ${fmtSec(it.elapsed_sec)}</span>` : ''}
              ${it.machine ? `<span>${escHtml(it.machine)}</span>` : ''}
            </div>
            ${errHtml}
          </div>
          <div class="card-foot">
            <button class="${d==='approved'?'ok':''}" data-sid="${escHtml(it.shot_id)}" onclick="markShot(this.dataset.sid,'approved')">✓ 通过</button>
            <button class="${d==='rejected'?'danger':''}" data-sid="${escHtml(it.shot_id)}" onclick="markShot(this.dataset.sid,'rejected')">✗ 回炉</button>
            ${it.zip_url ? `<a href="${escHtml(it.zip_url)}" target="_blank" rel="noopener" style="text-decoration:none;flex:1;display:flex"><button type="button" style="width:100%" title="直接下载 V1.1 成品 ZIP">⬇ ZIP</button></a>` : ''}
            ${it.baidu_url ? `<a href="${escHtml(it.baidu_url)}" target="_blank" rel="noopener" style="text-decoration:none;flex:1;display:flex"><button type="button" style="width:100%" title="百度网盘${it.baidu_pwd ? ' 提取码: '+escHtml(it.baidu_pwd) : ''}">☁ 度盘</button></a>` : ''}
            <button onclick="openModalAt(${gIdx})">放大</button>
          </div>
        </article>`;
    }).join('');
  }

  document.getElementById('pager').innerHTML = `
    <button ${page<=1?'disabled':''} onclick="goPage(1)">首页</button>
    <button ${page<=1?'disabled':''} onclick="goPage(${page-1})">← 上一页</button>
    <span style="font-size:13px;color:var(--muted)">第 <b>${page}</b> / ${pages} 页 · 共 ${filtered.length} 条</span>
    <button ${page>=pages?'disabled':''} onclick="goPage(${page+1})">下一页 →</button>
    <button ${page>=pages?'disabled':''} onclick="goPage(${pages})">末页</button>
  `;
}

function goPage(p) { page = Math.max(1, p); renderGrid(); window.scrollTo({top:0, behavior:'smooth'}); }
function markShot(sid, val) {
  if (decisions[sid] === val || !val) delete decisions[sid]; else decisions[sid] = val;
  saveStore(); renderAll();
}

function openModalAt(idx) {
  if (!filtered.length) return;
  modalPos = Math.max(0, Math.min(filtered.length - 1, idx));
  modalTab = 0;
  document.getElementById('modal').classList.add('open');
  renderModal();
}
function closeModal() {
  const v = document.querySelector('#mMedia video'); if (v) v.pause();
  document.getElementById('modal').classList.remove('open');
  modalPos = -1;
}
function stepModal(delta) {
  if (modalPos < 0 || !filtered.length) return;
  const nxt = modalPos + delta;
  if (nxt < 0 || nxt >= filtered.length) return;
  modalPos = nxt; modalTab = 0; renderModal();
}
function setDecisionCurrent(val, advance=false) {
  if (modalPos < 0 || !filtered[modalPos]) return;
  const sid = filtered[modalPos].shot_id;
  if (!val) delete decisions[sid]; else decisions[sid] = val;
  saveStore(); renderHeader(); renderGrid();
  if (advance && modalPos + 1 < filtered.length) { modalPos++; modalTab = 0; }
  renderModal();
}

function renderModal() {
  const it = filtered[modalPos];
  if (!it) return;
  const d = decisions[it.shot_id] || '';
  document.getElementById('mTitle').textContent = it.shot_id;
  document.getElementById('mIdx').textContent = `${modalPos + 1} / ${filtered.length}`;
  document.getElementById('mBadges').innerHTML =
    `<span class="tag st-${escHtml(it.status)}">${escHtml(it.status)}</span> ` +
    (it.critic_score != null ? `<span class="tag ${scoreClass(it.critic_score)}">${it.critic_score} 分</span> ` : '') +
    (d==='approved' ? `<span class="tag st-PASS">人工: 通过</span>` : (d==='rejected' ? `<span class="tag st-FAILED">人工: 待回炉</span>` : ''));

  const tabs = [];
  (it.images || []).forEach(im => tabs.push({kind:'img', label: im.label || im.name, url: im.url}));
  if (it.video_url) tabs.push({kind:'vid', label:'▶ comparison.mp4', url: it.video_url});
  if (modalTab >= tabs.length) modalTab = 0;

  document.getElementById('mTabs').innerHTML = tabs.map((tb, i) =>
    `<button class="${i===modalTab?'primary':''}" onclick="switchTab(${i})">${escHtml(tb.label)}</button>`
  ).join('');
  const mm = document.getElementById('mMedia');
  if (!tabs.length) {
    mm.innerHTML = `<div class="thumb-empty">暂无本地图片或视频文件</div>`;
  } else if (tabs[modalTab].kind === 'img') {
    mm.innerHTML = `<img src="${tabs[modalTab].url}" alt="${escHtml(it.shot_id)}" />`;
  } else {
    mm.innerHTML = `<video src="${tabs[modalTab].url}" controls autoplay loop playsinline></video>`;
  }

  const tObj = it.timings || {};
  const tStr = Object.keys(tObj).length ? Object.entries(tObj).map(([k,v])=>`${k}: ${v}s`).join('\n') : '无阶段计时';
  const curNote = notes[it.shot_id] || '';
  document.getElementById('mSide').innerHTML = `
    <div>
      <h3>基础信息</h3>
      <div class="kv">
        <span>片名</span><span>${escHtml(it.movie_title||'-')}</span>
        <span>难度/档位</span><span>${escHtml(it.tier||'-')} / ${escHtml(it.pass_tier)}</span>
        <span>模型</span><span>${escHtml(it.model||'-')}</span>
        <span>机器</span><span>${escHtml(it.machine||'-')}</span>
        <span>视频时长</span><span>${it.video_duration_sec ? it.video_duration_sec+' s' : '-'}</span>
        <span>处理耗时</span><span>${fmtSec(it.elapsed_sec)} (返工 ${it.rework_rounds||0} 轮)</span>
        <span>ZIP 大小</span><span>${fmtBytes(it.zip_bytes)}</span>
        <span>SHA-256</span><span style="font-family:monospace;font-size:11px">${escHtml((it.zip_sha256||'').slice(0,16)||'-')}</span>
      </div>
    </div>
    ${it.critic_summary || (it.critic_issues&&it.critic_issues.length) ? `
    <div>
      <h3>视觉裁判意见</h3>
      <pre class="box">${escHtml(it.critic_summary || '')}${it.critic_issues&&it.critic_issues.length ? '\n- ' + it.critic_issues.map(escHtml).join('\n- ') : ''}</pre>
    </div>` : ''}
    ${it.error ? `<div><h3>错误 / 隔离原因</h3><pre class="box" style="color:#fecaca">${escHtml(it.error)}</pre></div>` : ''}
    <div>
      <h3>人工备注</h3>
      <textarea class="note" data-sid="${escHtml(it.shot_id)}" placeholder="写下需要修改的问题（导出 CSV/JSON 会一起带上）..." oninput="saveNote(this.dataset.sid, this.value)">${escHtml(curNote)}</textarea>
    </div>
    <div>
      <h3>分阶段耗时</h3>
      <pre class="box">${escHtml(tStr)}</pre>
    </div>
  `;
}
function switchTab(i) { modalTab = i; renderModal(); }
function saveNote(sid, v) { if (!v.trim()) delete notes[sid]; else notes[sid] = v; saveStore(); }

document.addEventListener('keydown', e => {
  if (modalPos < 0) return;
  if (e.target && (e.target.tagName==='TEXTAREA' || e.target.tagName==='INPUT')) return;
  const k = e.key.toLowerCase();
  if (e.key === 'Escape') closeModal();
  else if (e.key === 'ArrowRight') stepModal(1);
  else if (e.key === 'ArrowLeft') stepModal(-1);
  else if (k === 'a') setDecisionCurrent('approved', true);
  else if (k === 'r') setDecisionCurrent('rejected', true);
  else if (k === 's') setDecisionCurrent('', false);
  else if (k === 'v') {
    const it = filtered[modalPos];
    if (it && it.video_url) {
      const nImg = (it.images||[]).length;
      modalTab = (modalTab === nImg) ? 0 : nImg;
      renderModal();
    }
  }
});

function downloadText(filename, text, mime) {
  const blob = new Blob([text], {type: mime});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

function exportRequeueJson() {
  const rej = ITEMS.filter(it => decisions[it.shot_id]==='rejected' || ['QUARANTINED','FAILED'].includes(it.status) && decisions[it.shot_id]!=='approved');
  const payload = {
    exported_at: new Date().toISOString(),
    count: rej.length,
    usage: 'python local_controller/queue_dispatcher.py --output-dir <dir> --requeue-file requeue_rejected.json',
    shot_ids: rej.map(x => x.shot_id),
    items: rej.map(x => ({shot_id: x.shot_id, status: x.status, critic_score: x.critic_score, human_decision: decisions[x.shot_id]||'', note: notes[x.shot_id]||''}))
  };
  downloadText('requeue_rejected.json', JSON.stringify(payload, null, 2), 'application/json');
}

function exportReportCsv() {
  const hdr = ['shot_id','movie_title','status','pass_tier','tier','critic_score','video_duration_sec','elapsed_sec','zip_bytes','zip_sha256','machine','human_decision','note','error'];
  const csvEsc = v => '"' + String(v ?? '').replace(/"/g, '""') + '"';
  const rows = [hdr.join(',')];
  for (const it of ITEMS) {
    rows.push([
      it.shot_id, it.movie_title, it.status, it.pass_tier, it.tier, it.critic_score ?? '',
      it.video_duration_sec || '', it.elapsed_sec || '', it.zip_bytes || '', it.zip_sha256 || '',
      it.machine || '', decisions[it.shot_id] || '', notes[it.shot_id] || '', it.error || ''
    ].map(csvEsc).join(','));
  }
  downloadText('qa_review_report.csv', '\uFEFF' + rows.join('\n'), 'text/csv;charset=utf-8');
}

function clearDecisions() {
  if (!confirm('确认清空当前看板保存的所有人工通过/打回标记和备注？')) return;
  decisions = {}; notes = {}; saveStore(); renderAll();
}

function renderAll() { renderHeader(); applyFilterSort(); renderGrid(); }
renderAll();
</script>
</body>
</html>
"""


def generate_dashboard(
    root_dir: Path,
    out_html: Path | None = None,
    extract_thumbs: bool = False,
    workers: int = 8,
    quiet: bool = False,
    thumb_dir: Path | None = None,
) -> Path:
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Root directory not found: {root}")
    dst = Path(out_html).resolve() if out_html else (root / "qa_dashboard.html")
    dst.parent.mkdir(parents=True, exist_ok=True)
    items, meta = collect_records(root, dst.parent, extract_thumbs=extract_thumbs, workers=workers, thumb_dir=thumb_dir)
    payload_str = json.dumps({"meta": meta, "items": items}, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (
        HTML_TEMPLATE
        .replace("__TITLE__", root.name.replace("<", "&lt;").replace(">", "&gt;"))
        .replace("__DATA_JSON__", payload_str)
    )
    dst.write_text(html, encoding="utf-8")
    if not quiet:
        print(
            f"QA_DASHBOARD_OK: {dst} ({len(items)} clip(s), {meta['total_video_sec']}s total video, "
            f"{dst.stat().st_size // 1024} KB)",
            flush=True,
        )
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="Build offline paginated HTML QA review dashboard for 1..5,000+ white-model clips")
    ap.add_argument("--root", required=True, help="Batch delivery directory (supports batch_queue.db, manifest_v1.csv, qa_meta/, data/{id}/v1/, or flat {id}/)")
    ap.add_argument("--out", default="", help="Output HTML path (default: <root>/qa_dashboard.html)")
    ap.add_argument("--thumb-dir", default="", help="Optional separate directory for extracted 4-frame JPG strips (leaves --root untouched!)")
    ap.add_argument("--extract-thumbs", action="store_true", help="Generate cached 2x2 4-frame comparison JPG strips via parallel ffmpeg for local comparison.mp4 files")
    ap.add_argument("--workers", type=int, default=8, help="Parallel ffmpeg threads for --extract-thumbs (default 8)")
    ap.add_argument("--open", action="store_true", help="Open generated qa_dashboard.html in default web browser")
    args = ap.parse_args()

    out_p = generate_dashboard(
        Path(args.root),
        out_html=Path(args.out) if args.out.strip() else None,
        extract_thumbs=bool(args.extract_thumbs),
        workers=args.workers,
        thumb_dir=Path(args.thumb_dir) if args.thumb_dir.strip() else None,
    )
    if args.open:
        webbrowser.open(out_p.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
