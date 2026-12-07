#!/usr/bin/env python3
"""
queue_dispatcher.py (V12.17 Industrial Dynamic Work-Stealing Queue + 1:1 Standby Slot Auto-Rotation)

Replaces fixed static slicing (`slices[i % N]`) with a crash-proof SQLite WAL dynamic queue:
  - Per-slot sliding-window dispatch across 1..150 cloud GPU pods (ZERO tail straggler wait!).
  - Fast-first ordering (`G1/G2` short clips grabbed first; `G3/G4` follow smoothly).
  - Lease heartbeat + automatic disconnect/crash recovery (dead pod's clips return to PENDING immediately
    and healthy pods steal & complete them with zero lost work!).
  - Legitimate 429/quota rate-limit detection & per-machine exponential cooldown backoff:
    puts clip back to PENDING without burning attempts, optionally flips to intra-slot `--fallback-model`
    on the 1st 429 hit, pauses dispatching to the cooled account/pod, lets healthy accounts keep draining
    the queue, and optionally terminates cooled idle pods (`--auto-down-cooled`).
  - Opt-in 1:1 isolated standby slot auto-rotation (`--auto-rotate-slots`, default OFF):
    strictly keeps 1 pod = 1 independent `slot_XX` = 1 unique `static_isp_proxy` (never mixes accounts!).
    On repeated 429 quota exhaustion (or `OFFLINE` pod death), backs up & terminates ONLY the exhausted
    pod FIRST (peak active pods <= `--target-active-pods`), boots & deploys the least-recently-used
    rested standby slot from `cluster_config.json`, hot-attaches it mid-batch, and puts the old slot
    into long cooldown (`--rotate-cooldown-min 300` = 5h) before cycling back in automatically!
  - Automatic 2-tier `xhigh` rescue (`standard` -> `RESCUE_PENDING` with `--rescue-model gemini-4-neon-xhigh`)
    for quarantined/failed edge cases so stubborn G4 shots get a clean deep pass automatically.
  - Hot-add standby pods mid-batch: re-reads `cluster_config.json` every 45s and attaches newly booted
    pods (`slot_11..slot_NN`) without restarting the batch!
  - Lightweight per-shot `qa_meta/{shot_id}/` thumbnail sync (~250KB JPG sheets + critic JSON) so the
    offline HTML QA Dashboard (`build_qa_dashboard.py`) updates LIVE without pulling 130GB+ of ZIPs!
  - One-command re-queue of clips rejected in the HTML QA Dashboard (`--requeue-file requeue_rejected.json`).

Examples:
  # Launch / resume a 3,333-clip (50,000s) R2-backed batch across 10 live RTX 4090 pods with auto-rotation
  python queue_dispatcher.py --input D:\\raw_50k_sec --output-dir D:\\out_50k \\
      --model gemini-4-neon --rescue-model gemini-4-neon-xhigh \\
      --auto-rotate-slots --target-active-pods 10 --rotate-cooldown-min 300 \\
      --concurrency 4 --solve-concurrency 2 --no-pull-media --auto-down

  # Check live queue progress / ETA / per-machine throughput ($0, reads local SQLite)
  python queue_dispatcher.py --output-dir D:\\out_50k --status

  # Re-run clips rejected in qa_dashboard.html using xhigh on live pods
  python queue_dispatcher.py --output-dir D:\\out_50k --requeue-file D:\\out_50k\\requeue_rejected.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from deploy_two_machines import _fast_transfer, connect_ssh  # noqa: E402
from dispatch_batch import (  # noqa: E402
    CLUSTER_ROOT,
    RCLONE_CONF,
    _is_local_trio_verified,
    _pull_one_shot_media,
    collect_rclone_shots,
    collect_shots,
    run_local_rclone,
)

TERMINAL_STATUSES = ("PASS", "NEEDS_REVIEW", "QUARANTINED", "FAILED")
RATE_LIMIT_TOKENS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "resource_exhausted",
    "resource exhausted",
    "quota exceeded",
    "quota_exceeded",
    "usage limit",
    "hit your limit",
    "rolling quota",
    "capacity exhausted",
)
_HTTP_429_RE = re.compile(
    r"(?:"
    r"http(?:/\d(?:\.\d)?)?\s+(?:error\s+)?429\b"
    r"|(?:status|status_code|statuscode|http_status|error_code|error|err|code)\s*[\"'`=:(\s]{1,4}429\b"
    r"|\b429\s+(?:too\s+many|rate[\s_-]*limit|quota|resource[\s_-]*exhausted|error|status)\b"
    r")",
    re.IGNORECASE,
)


def is_rate_limit_text(text: str) -> bool:
    s = str(text or "")
    low = s.lower()
    return any(tok in low for tok in RATE_LIMIT_TOKENS) or bool(_HTTP_429_RE.search(s))


def probe_video_duration_fast(path: Path) -> tuple[float, int]:
    """Quick ffprobe / ffmpeg duration (sec) and frame count; returns (0.0, 0) on failure."""
    if not path.is_file():
        return 0.0, 0
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            pr = subprocess.run(
                [
                    ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=nb_frames,duration,r_frame_rate",
                    "-show_entries", "format=duration",
                    "-of", "json", str(path),
                ],
                capture_output=True, text=True, timeout=6,
            )
            if pr.returncode == 0:
                doc = json.loads(pr.stdout or "{}")
                st = (doc.get("streams") or [{}])[0]
                fmt = doc.get("format") or {}
                dur = float(st.get("duration") or fmt.get("duration") or 0.0)
                nbf_raw = str(st.get("nb_frames") or "")
                nbf = int(nbf_raw) if nbf_raw.isdigit() else 0
                if nbf <= 0 and dur > 0:
                    rfr = str(st.get("r_frame_rate") or "24/1")
                    if "/" in rfr:
                        a, b = rfr.split("/", 1)
                        fps = float(a) / max(1.0, float(b))
                    else:
                        fps = float(rfr or 24.0)
                    nbf = int(round(dur * fps))
                return round(dur, 2), max(0, nbf)
        except Exception:
            pass
    try:
        from build_qa_dashboard import _probe_mp4_duration
        dur = _probe_mp4_duration(path)
        if dur > 0:
            return dur, int(round(dur * 24.0))
    except Exception:
        pass
    return 0.0, 0


from manage_runpod_pods import (  # noqa: E402
    active_agy_proxy_hashes,
    is_slot_standby_ready,
    proxy_key_sha256,
)


def terminate_single_runpod(cfg_path: Path, pod_id: str, machine_name: str, skip_backup: bool = False) -> bool:
    """Backup slot & terminate ONLY one cooled/idle RunPod pod (never touches healthy sibling pods!)."""
    if not pod_id:
        return False
    try:
        from manage_runpod_pods import cmd_down_machine
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        api_key = (cfg.get("runpod_api_key") or "").strip()
        if not api_key:
            return False
        cmd_down_machine(api_key, cfg_path, machine_name, skip_backup=skip_backup)
        print(f"[{machine_name}] Auto-terminated cooled idle pod {pod_id} ($0.00/hr saved!).", flush=True)
        return True
    except Exception as exc:
        print(f"[{machine_name}] WARN: Failed to auto-terminate pod {pod_id}: {exc}", flush=True)
        return False


def default_runpod_swap_fn(
    cfg_path: Path,
    old_name: str,
    new_name: str,
    opts: argparse.Namespace,
    reason: str = "",
) -> dict:
    """Default RunPod 1:1 standby slot failover callback (strictly terminate-first!)."""
    from manage_runpod_pods import cmd_down_machine, cmd_swap_machine, cmd_up_machine

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    api_key = (cfg.get("runpod_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("`runpod_api_key` is missing in cluster_config.json")

    gpu_ov = str(getattr(opts, "rotate_gpu", "") or "").strip()
    ctype = str(getattr(opts, "rotate_cloud_type", "SECURE") or "SECURE").strip()
    max_pr = float(getattr(opts, "rotate_max_price", 1.25) or 1.25)
    min_vc = int(getattr(opts, "rotate_min_vcpu", 16) or 16)
    min_mem = int(getattr(opts, "rotate_min_memory", 32) or 32)
    netvol = str(getattr(opts, "rotate_network_volume_id", "") or "").strip()
    allow_unp = bool(getattr(opts, "allow_unproxied_rotate", False))
    skip_bak = reason.upper().startswith("OFFLINE")

    if old_name and new_name:
        return cmd_swap_machine(
            api_key,
            cfg_path,
            old_name,
            new_name,
            gpu_id_override=gpu_ov,
            cloud_type=ctype,
            max_price=max_pr,
            min_vcpu=min_vc,
            min_memory_gb=min_mem,
            network_volume_id=netvol,
            skip_backup=skip_bak,
            skip_deploy=False,
            wait_sec=240,
            require_auth=True,
            allow_unproxied=allow_unp,
        )
    if new_name:
        launched = cmd_up_machine(
            api_key,
            cfg_path,
            new_name,
            gpu_id_override=gpu_ov,
            cloud_type=ctype,
            max_price=max_pr,
            min_vcpu=min_vc,
            min_memory_gb=min_mem,
            network_volume_id=netvol,
            skip_deploy=False,
            wait_sec=240,
            require_auth=True,
            enforce_unique_proxy=True,
        )
        return {"swapped_out": None, "swapped_in": launched}
    if old_name:
        cmd_down_machine(api_key, cfg_path, old_name, skip_backup=skip_bak)
        return {"swapped_out": {"name": old_name}, "swapped_in": None}
    return {}


class BatchQueueDB:
    """Thread-safe, crash-proof SQLite WAL job queue for 1..50,000+ white-model clips."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=60.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=60000;")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                shot_id TEXT PRIMARY KEY,
                movie_title TEXT NOT NULL DEFAULT '',
                local_video TEXT NOT NULL DEFAULT '',
                rclone_source TEXT NOT NULL DEFAULT '',
                ext TEXT NOT NULL DEFAULT '.mp4',
                video_duration_sec REAL NOT NULL DEFAULT 0.0,
                video_frames INTEGER NOT NULL DEFAULT 0,
                weight REAL NOT NULL DEFAULT 500.0,
                tier TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'PENDING',
                pass_tier TEXT NOT NULL DEFAULT 'standard',
                assigned_machine TEXT NOT NULL DEFAULT '',
                lease_expires_at REAL NOT NULL DEFAULT 0.0,
                attempts INTEGER NOT NULL DEFAULT 0,
                rescue_attempts INTEGER NOT NULL DEFAULT 0,
                rework_rounds_used INTEGER NOT NULL DEFAULT 0,
                model_used TEXT NOT NULL DEFAULT '',
                critic_score REAL,
                critic_verdict_json TEXT NOT NULL DEFAULT '',
                zip_name TEXT NOT NULL DEFAULT '',
                zip_bytes INTEGER NOT NULL DEFAULT 0,
                zip_sha256 TEXT NOT NULL DEFAULT '',
                comparison_bytes INTEGER NOT NULL DEFAULT 0,
                comparison_sha256 TEXT NOT NULL DEFAULT '',
                r2_dir TEXT NOT NULL DEFAULT '',
                quarantine_path TEXT NOT NULL DEFAULT '',
                qa_meta_dir TEXT NOT NULL DEFAULT '',
                elapsed_sec REAL NOT NULL DEFAULT 0.0,
                timings_json TEXT NOT NULL DEFAULT '{}',
                error TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                started_at REAL NOT NULL DEFAULT 0.0,
                finished_at REAL NOT NULL DEFAULT 0.0,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_status_weight ON jobs(status, weight, shot_id);

            CREATE TABLE IF NOT EXISTS machines (
                name TEXT PRIMARY KEY,
                slot TEXT NOT NULL DEFAULT '',
                pod_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'ONLINE',
                cooldown_until REAL NOT NULL DEFAULT 0.0,
                cooldown_streak INTEGER NOT NULL DEFAULT 0,
                consecutive_errors INTEGER NOT NULL DEFAULT 0,
                completed_cnt INTEGER NOT NULL DEFAULT 0,
                rescue_pass_cnt INTEGER NOT NULL DEFAULT 0,
                failed_cnt INTEGER NOT NULL DEFAULT 0,
                rate_limit_hits INTEGER NOT NULL DEFAULT 0,
                total_job_sec REAL NOT NULL DEFAULT 0.0,
                last_heartbeat REAL NOT NULL DEFAULT 0.0,
                last_error TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS batch_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rotation_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                old_machine TEXT NOT NULL DEFAULT '',
                old_slot TEXT NOT NULL DEFAULT '',
                new_machine TEXT NOT NULL DEFAULT '',
                new_slot TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                success INTEGER NOT NULL DEFAULT 0,
                detail TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_rotation_events_ts ON rotation_events(ts DESC);
            """
        )
        now = time.time()
        self._conn.execute(
            "INSERT OR IGNORE INTO batch_meta(key, value) VALUES ('started_at', ?)",
            (str(now),),
        )
        self._conn.commit()

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO batch_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, str(value)),
            )
            self._conn.commit()

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute("SELECT value FROM batch_meta WHERE key=?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def enqueue_shots(self, shots: list[dict], out_dir: Path | None = None, skip_verified_local: bool = True) -> dict:
        """Idempotently insert shots into `jobs`. Existing completed shots are preserved."""
        now = time.time()
        inserted = 0
        skipped_existing = 0
        skipped_local = 0
        with self._lock:
            for s in shots:
                sid = str(s["shot_id"])
                row = self._conn.execute("SELECT status FROM jobs WHERE shot_id=?", (sid,)).fetchone()
                if row is not None:
                    # Update rclone_source if newly staged
                    rc_src = str(s.get("rclone_source") or "")
                    if rc_src:
                        self._conn.execute(
                            "UPDATE jobs SET rclone_source=?, updated_at=? WHERE shot_id=? AND rclone_source=''",
                            (rc_src, now, sid),
                        )
                    skipped_existing += 1
                    continue
                lv = str(s.get("local_video") or "")
                ext = str(s.get("ext") or (Path(lv).suffix.lower() if lv else ".mp4") or ".mp4")
                dur = float(s.get("video_duration_sec") or 0.0)
                nbf = int(s.get("video_frames") or 0)
                if "weight" in s and s["weight"] is not None:
                    w = float(s["weight"])
                elif nbf > 0:
                    w = float(nbf)
                elif dur > 0:
                    w = dur * 24.0
                elif lv and Path(lv).is_file():
                    w = Path(lv).stat().st_size / 1e5
                else:
                    w = 500.0
                init_status = "PENDING"
                if skip_verified_local and out_dir is not None and _is_local_trio_verified(out_dir, sid):
                    init_status = "PASS"
                    skipped_local += 1
                self._conn.execute(
                    """
                    INSERT INTO jobs(
                        shot_id, movie_title, local_video, rclone_source, ext,
                        video_duration_sec, video_frames, weight, tier, status,
                        created_at, updated_at, finished_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        str(s.get("movie_title") or sid.rsplit("-", 1)[0]),
                        lv,
                        str(s.get("rclone_source") or ""),
                        ext,
                        dur,
                        nbf,
                        w,
                        str(s.get("tier") or ""),
                        init_status,
                        now,
                        now,
                        now if init_status == "PASS" else 0.0,
                    ),
                )
                if init_status == "PENDING":
                    inserted += 1
            self._conn.commit()
        return {
            "inserted_pending": inserted,
            "skipped_already_in_db": skipped_existing,
            "marked_pass_verified_local": skipped_local,
        }

    def register_machine(self, name: str, slot: str = "", pod_id: str = "", force_online: bool = False) -> None:
        now = time.time()
        with self._lock:
            if force_online:
                self._conn.execute(
                    """
                    INSERT INTO machines(name, slot, pod_id, status, cooldown_until, cooldown_streak, consecutive_errors, last_heartbeat)
                    VALUES (?, ?, ?, 'ONLINE', 0.0, 0, 0, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        slot=CASE WHEN excluded.slot != '' THEN excluded.slot ELSE machines.slot END,
                        pod_id=excluded.pod_id,
                        status='ONLINE',
                        cooldown_until=0.0,
                        cooldown_streak=0,
                        consecutive_errors=0,
                        last_heartbeat=excluded.last_heartbeat
                    """,
                    (name, slot, pod_id, now),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO machines(name, slot, pod_id, status, last_heartbeat)
                    VALUES (?, ?, ?, 'ONLINE', ?)
                    ON CONFLICT(name) DO UPDATE SET
                        slot=CASE WHEN excluded.slot != '' THEN excluded.slot ELSE machines.slot END,
                        pod_id=excluded.pod_id,
                        status=CASE WHEN machines.status='OFFLINE' THEN 'ONLINE' ELSE machines.status END,
                        last_heartbeat=excluded.last_heartbeat
                    """,
                    (name, slot, pod_id, now),
                )
            self._conn.commit()

    def shorten_machine_cooldown(self, name: str, max_cooldown_min: float, cap_streak: int | None = None) -> None:
        """Shorten an active COOLDOWN window (e.g. brief pause before intra-slot fallback model).
        Optionally caps `cooldown_streak` so stale in-flight primary-model 429s do not skip fallback testing."""
        now = time.time()
        cap_until = now + max(0.0, float(max_cooldown_min)) * 60.0
        with self._lock:
            if cap_streak is not None:
                self._conn.execute(
                    """
                    UPDATE machines SET
                        cooldown_until=CASE WHEN cooldown_until > ? THEN ? ELSE cooldown_until END,
                        cooldown_streak=CASE WHEN cooldown_streak > ? THEN ? ELSE cooldown_streak END,
                        last_heartbeat=?
                    WHERE name=? AND status='COOLDOWN'
                    """,
                    (cap_until, cap_until, int(cap_streak), int(cap_streak), now, name),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE machines SET
                        cooldown_until=CASE WHEN cooldown_until > ? THEN ? ELSE cooldown_until END,
                        last_heartbeat=?
                    WHERE name=? AND status='COOLDOWN'
                    """,
                    (cap_until, cap_until, now, name),
                )
            self._conn.commit()

    def mark_machine_rotated_out(self, name: str, cooldown_min: float, reason: str, slot: str = "") -> None:
        """Retire a terminated slot into long COOLDOWN so it becomes eligible again once quota resets."""
        now = time.time()
        until = now + max(0.0, float(cooldown_min)) * 60.0
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO machines(name, slot, pod_id, status, cooldown_until, cooldown_streak, consecutive_errors, last_error, last_heartbeat)
                VALUES (?, ?, '', 'COOLDOWN', ?, 0, 0, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    slot=CASE WHEN excluded.slot != '' THEN excluded.slot ELSE machines.slot END,
                    pod_id='',
                    status='COOLDOWN',
                    cooldown_until=excluded.cooldown_until,
                    cooldown_streak=0,
                    consecutive_errors=0,
                    last_error=excluded.last_error,
                    last_heartbeat=excluded.last_heartbeat
                """,
                (name, slot, until, reason[:400], now),
            )
            self._conn.commit()

    def pick_next_standby(self, candidates: list[dict], now: float | None = None) -> dict | None:
        """Pick the least-recently-used eligible standby slot whose COOLDOWN has expired."""
        if not candidates:
            return None
        ts = time.time() if now is None else float(now)
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, status, cooldown_until, last_heartbeat FROM machines"
            ).fetchall()
        m_state = {str(r["name"]): dict(r) for r in rows}
        eligible: list[tuple[float, str, dict]] = []
        for c in candidates:
            nm = str(c.get("name") or "")
            if not nm:
                continue
            st = m_state.get(nm)
            if st is not None:
                if st["status"] == "COOLDOWN" and float(st["cooldown_until"] or 0.0) > ts:
                    continue
                lru_ts = float(st["last_heartbeat"] or 0.0)
            else:
                lru_ts = 0.0  # Never-used standby slot has highest priority
            eligible.append((lru_ts, nm, c))
        if not eligible:
            return None
        eligible.sort(key=lambda x: (x[0], x[1]))
        return eligible[0][2]

    def log_rotation(
        self,
        old_machine: str,
        old_slot: str,
        new_machine: str,
        new_slot: str,
        reason: str,
        success: bool,
        detail: str = "",
    ) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO rotation_events(ts, old_machine, old_slot, new_machine, new_slot, reason, success, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, old_machine, old_slot, new_machine, new_slot, reason[:240], 1 if success else 0, detail[:400]),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def recent_rotations(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, old_machine, old_slot, new_machine, new_slot, reason, success, detail "
                "FROM rotation_events ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["success"] = bool(d["success"])
                out.append(d)
            return out

    def release_machine_jobs(self, machine_name: str, reason: str) -> int:
        """Immediately return any RUNNING jobs held by a rotated-out/terminated machine to PENDING."""
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT shot_id, pass_tier FROM jobs WHERE status='RUNNING' AND assigned_machine=?",
                (machine_name,),
            ).fetchall()
            if not rows:
                return 0
            for r in rows:
                bst = "RESCUE_PENDING" if r["pass_tier"] == "rescue_xhigh" else "PENDING"
                self._conn.execute(
                    "UPDATE jobs SET status=?, assigned_machine='', lease_expires_at=0.0, error=?, updated_at=? "
                    "WHERE shot_id=? AND status='RUNNING' AND assigned_machine=?",
                    (bst, reason[:800], now, r["shot_id"], machine_name),
                )
            self._conn.commit()
            return len(rows)

    def set_machine_cooldown(self, name: str, base_cooldown_min: float, reason: str) -> tuple[float, int]:
        """Put a machine into exponential backoff COOLDOWN (e.g. after 429 / 5h rolling quota)."""
        now = time.time()
        with self._lock:
            row = self._conn.execute("SELECT cooldown_streak FROM machines WHERE name=?", (name,)).fetchone()
            streak = (int(row["cooldown_streak"]) + 1) if row else 1
            raw_cd = min(90.0, max(0.001, float(base_cooldown_min)) * (1.5 ** (streak - 1)))
            cd_min = round(raw_cd, 4) if raw_cd < 1.0 else round(raw_cd, 1)
            until = now + raw_cd * 60.0
            self._conn.execute(
                """
                UPDATE machines SET
                    status='COOLDOWN', cooldown_until=?, cooldown_streak=?,
                    rate_limit_hits=rate_limit_hits+1, last_error=?, last_heartbeat=?
                WHERE name=?
                """,
                (until, streak, reason[:400], now, name),
            )
            self._conn.commit()
        return cd_min, streak

    def set_machine_offline(self, name: str, reason: str) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE machines SET status='OFFLINE', last_error=?, last_heartbeat=? WHERE name=?",
                (reason[:400], now, name),
            )
            self._conn.commit()

    def record_machine_ssh_error(self, name: str, reason: str, max_consec: int = 4) -> int:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT consecutive_errors, status, cooldown_until FROM machines WHERE name=?", (name,)
            ).fetchone()
            ce = (int(row["consecutive_errors"]) + 1) if row else 1
            cur_st = str(row["status"]) if row else "ONLINE"
            cur_cu = float(row["cooldown_until"] or 0.0) if row else 0.0
            # Never overwrite an active COOLDOWN (e.g. a 5h rotation rest) back to ONLINE!
            if cur_st == "COOLDOWN" and cur_cu > now:
                new_st = "COOLDOWN"
            elif ce >= max_consec:
                new_st = "OFFLINE"
            else:
                new_st = cur_st if cur_st == "OFFLINE" else "ONLINE"
            self._conn.execute(
                "UPDATE machines SET consecutive_errors=?, status=?, last_error=?, last_heartbeat=? WHERE name=?",
                (ce, new_st, reason[:400], now, name),
            )
            self._conn.commit()
        return ce

    def machine_wait_seconds(self, name: str) -> tuple[str, float]:
        """Returns (status, seconds_remaining_in_cooldown)."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT status, cooldown_until FROM machines WHERE name=?", (name,)
            ).fetchone()
            if not row:
                return "ONLINE", 0.0
            st = str(row["status"])
            cu = float(row["cooldown_until"] or 0.0)
            if st == "COOLDOWN":
                if now >= cu:
                    self._conn.execute(
                        "UPDATE machines SET status='ONLINE', cooldown_until=0.0, last_heartbeat=? WHERE name=?",
                        (now, name),
                    )
                    self._conn.commit()
                    return "ONLINE", 0.0
                return "COOLDOWN", cu - now
            return st, 0.0

    def recover_expired_leases(self, force_all: bool = False) -> int:
        now = time.time()
        with self._lock:
            if force_all:
                rows = self._conn.execute(
                    "SELECT shot_id, pass_tier, assigned_machine FROM jobs WHERE status='RUNNING'"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT shot_id, pass_tier, assigned_machine FROM jobs WHERE status='RUNNING' AND lease_expires_at < ?",
                    (now,),
                ).fetchall()
            if not rows:
                return 0
            for r in rows:
                back_st = "RESCUE_PENDING" if r["pass_tier"] == "rescue_xhigh" else "PENDING"
                self._conn.execute(
                    """
                    UPDATE jobs SET status=?, assigned_machine='', lease_expires_at=0.0,
                        error=CASE WHEN error='' THEN 'Recovered expired lease from ' || ? ELSE error END,
                        updated_at=?
                    WHERE shot_id=? AND status='RUNNING'
                    """,
                    (back_st, r["assigned_machine"], now, r["shot_id"]),
                )
            self._conn.commit()
        return len(rows)

    def claim_next(
        self,
        machine_name: str,
        lease_sec: float = 2400.0,
        allow_standard: bool = True,
        allow_rescue: bool = True,
    ) -> dict | None:
        """Atomically steal the highest-priority pending job (fast-first PENDING before RESCUE_PENDING)."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                # Atomic guard: reject claim if a sibling thread just moved this machine into COOLDOWN/OFFLINE!
                mst = self._conn.execute(
                    "SELECT status, cooldown_until FROM machines WHERE name=?", (machine_name,)
                ).fetchone()
                if mst is not None:
                    if mst["status"] == "OFFLINE":
                        self._conn.execute("COMMIT")
                        return None
                    if mst["status"] == "COOLDOWN" and float(mst["cooldown_until"] or 0.0) > now:
                        self._conn.execute("COMMIT")
                        return None
                # Reclaim any expired RUNNING leases inline
                exp = self._conn.execute(
                    "SELECT shot_id, pass_tier FROM jobs WHERE status='RUNNING' AND lease_expires_at < ?",
                    (now,),
                ).fetchall()
                for er in exp:
                    bst = "RESCUE_PENDING" if er["pass_tier"] == "rescue_xhigh" else "PENDING"
                    self._conn.execute(
                        "UPDATE jobs SET status=?, assigned_machine='', lease_expires_at=0.0, updated_at=? "
                        "WHERE shot_id=? AND status='RUNNING'",
                        (bst, now, er["shot_id"]),
                    )

                row = None
                if allow_standard:
                    row = self._conn.execute(
                        "SELECT * FROM jobs WHERE status='PENDING' ORDER BY weight ASC, shot_id ASC LIMIT 1"
                    ).fetchone()
                if row is None and allow_rescue:
                    row = self._conn.execute(
                        "SELECT * FROM jobs WHERE status='RESCUE_PENDING' ORDER BY weight ASC, shot_id ASC LIMIT 1"
                    ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                sid = row["shot_id"]
                self._conn.execute(
                    """
                    UPDATE jobs SET
                        status='RUNNING', assigned_machine=?, lease_expires_at=?,
                        started_at=CASE WHEN started_at=0 THEN ? ELSE started_at END,
                        updated_at=?
                    WHERE shot_id=?
                    """,
                    (machine_name, now + float(lease_sec), now, now, sid),
                )
                self._conn.execute(
                    "UPDATE machines SET last_heartbeat=? WHERE name=?", (now, machine_name)
                )
                self._conn.execute("COMMIT")
                d = dict(row)
                d["status"] = "RUNNING"
                d["assigned_machine"] = machine_name
                return d
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def renew_lease(self, shot_id: str, machine_name: str, lease_sec: float = 2400.0) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET lease_expires_at=?, updated_at=? WHERE shot_id=? AND assigned_machine=? AND status='RUNNING'",
                (now + float(lease_sec), now, shot_id, machine_name),
            )
            self._conn.execute("UPDATE machines SET last_heartbeat=? WHERE name=?", (now, machine_name))
            self._conn.commit()

    def release_job(self, shot_id: str, reason: str, burn_attempt: bool = False) -> None:
        """Put a job cleanly back in PENDING / RESCUE_PENDING (e.g. SSH disconnect or 429 cooldown)."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT pass_tier, attempts, rescue_attempts FROM jobs WHERE shot_id=?", (shot_id,)
            ).fetchone()
            if not row:
                return
            is_r = row["pass_tier"] == "rescue_xhigh"
            back_st = "RESCUE_PENDING" if is_r else "PENDING"
            inc_a = 1 if (burn_attempt and not is_r) else 0
            inc_r = 1 if (burn_attempt and is_r) else 0
            self._conn.execute(
                """
                UPDATE jobs SET
                    status=?, assigned_machine='', lease_expires_at=0.0,
                    attempts=attempts+?, rescue_attempts=rescue_attempts+?,
                    error=?, updated_at=?
                WHERE shot_id=?
                """,
                (back_st, inc_a, inc_r, reason[:800], now, shot_id),
            )
            self._conn.commit()

    def complete_job(
        self,
        shot_id: str,
        machine_name: str,
        res: dict,
        model_used: str = "",
        r2_prefix: str = "raw/batch_v1",
        qa_meta_dir: str = "",
        auto_rescue: bool = True,
        max_standard_attempts: int = 1,
        max_rescue_attempts: int = 1,
        quota_cooldown_min: float = 20.0,
    ) -> tuple[str, float, int]:
        """Apply shot result atomically; returns `(new_status, cooldown_min, cooldown_streak)`.
        On RATE_LIMITED: marks machine COOLDOWN *before* releasing job inside ONE transaction so
        sibling slots on the same rate-limited machine can never immediately re-claim it!"""
        now = time.time()
        raw_st = str(res.get("status") or "FAILED")
        err_txt = str(res.get("error") or "")
        if bool(res.get("rate_limited")) or (raw_st != "SUCCESS" and is_rate_limit_text(err_txt)):
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    mrow = self._conn.execute("SELECT cooldown_streak FROM machines WHERE name=?", (machine_name,)).fetchone()
                    streak = (int(mrow["cooldown_streak"]) + 1) if mrow else 1
                    raw_cd = min(90.0, max(0.001, float(quota_cooldown_min)) * (1.5 ** (streak - 1)))
                    cd_min = round(raw_cd, 4) if raw_cd < 1.0 else round(raw_cd, 1)
                    until = now + raw_cd * 60.0
                    self._conn.execute(
                        """
                        UPDATE machines SET
                            status='COOLDOWN',
                            cooldown_until=MAX(cooldown_until, ?),
                            cooldown_streak=?,
                            rate_limit_hits=rate_limit_hits+1, last_error=?, last_heartbeat=?
                        WHERE name=?
                        """,
                        (until, streak, err_txt[:400], now, machine_name),
                    )
                    jrow = self._conn.execute("SELECT pass_tier FROM jobs WHERE shot_id=?", (shot_id,)).fetchone()
                    if jrow:
                        bst = "RESCUE_PENDING" if jrow["pass_tier"] == "rescue_xhigh" else "PENDING"
                        self._conn.execute(
                            "UPDATE jobs SET status=?, assigned_machine='', lease_expires_at=0.0, error=?, updated_at=? WHERE shot_id=?",
                            (bst, f"[RATE_LIMITED on {machine_name}] {err_txt[:300]}", now, shot_id),
                        )
                    self._conn.execute("COMMIT")
                    return "RATE_LIMITED", cd_min, streak
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

        with self._lock:
            row = self._conn.execute(
                "SELECT pass_tier, attempts, rescue_attempts, video_duration_sec, video_frames FROM jobs WHERE shot_id=?",
                (shot_id,),
            ).fetchone()
            if not row:
                return "FAILED", 0.0, 0
            is_rescue = row["pass_tier"] == "rescue_xhigh"
            cur_att = int(row["attempts"]) + (0 if is_rescue else 1)
            cur_ratt = int(row["rescue_attempts"]) + (1 if is_rescue else 0)
            elapsed = float(res.get("elapsed_sec") or 0.0)
            dur = float(res.get("video_duration_sec") or row["video_duration_sec"] or 0.0)
            nbf = int(res.get("video_frames") or row["video_frames"] or 0)
            tier = str(res.get("tier") or "")
            verdict = res.get("critic_verdict")
            score = res.get("critic_score")
            if score is None and isinstance(verdict, dict):
                for k in ("overall_score", "score", "total_score", "final_score"):
                    if isinstance(verdict.get(k), (int, float)):
                        score = round(float(verdict[k]), 2)
                        break
            v_json = json.dumps(verdict, ensure_ascii=False) if isinstance(verdict, dict) else ""
            t_json = json.dumps(res.get("timings_sec") or {}, ensure_ascii=False)
            r2_dir = f"{r2_prefix.strip('/')}/data/{shot_id}/v1"

            if raw_st == "SUCCESS":
                new_st = "PASS"
                new_pt = row["pass_tier"]
                self._conn.execute(
                    """
                    UPDATE machines SET
                        consecutive_errors=0, cooldown_streak=0,
                        completed_cnt=completed_cnt+1,
                        rescue_pass_cnt=rescue_pass_cnt+?,
                        total_job_sec=total_job_sec+?, last_heartbeat=?
                    WHERE name=?
                    """,
                    (1 if is_rescue else 0, elapsed, now, machine_name),
                )
            elif raw_st.startswith("NEEDS_HUMAN_REVIEW"):
                new_st = "NEEDS_REVIEW"
                new_pt = row["pass_tier"]
                self._conn.execute(
                    "UPDATE machines SET consecutive_errors=0, total_job_sec=total_job_sec+?, last_heartbeat=? WHERE name=?",
                    (elapsed, now, machine_name),
                )
            else:
                # Standard failure / quarantine -> retry standard or auto-promote to xhigh RESCUE_PENDING!
                if (not is_rescue) and cur_att < max(1, int(max_standard_attempts)):
                    new_st = "PENDING"
                    new_pt = "standard"
                elif (not is_rescue) and auto_rescue and max_rescue_attempts > 0:
                    new_st = "RESCUE_PENDING"
                    new_pt = "rescue_xhigh"
                elif is_rescue and cur_ratt < max(1, int(max_rescue_attempts)):
                    new_st = "RESCUE_PENDING"
                    new_pt = "rescue_xhigh"
                else:
                    new_st = "QUARANTINED" if raw_st == "QUARANTINED_NEEDS_HUMAN" else "FAILED"
                    new_pt = row["pass_tier"]
                self._conn.execute(
                    """
                    UPDATE machines SET
                        consecutive_errors=0, cooldown_streak=0,
                        failed_cnt=failed_cnt+1, total_job_sec=total_job_sec+?, last_heartbeat=?
                    WHERE name=?
                    """,
                    (elapsed, now, machine_name),
                )

            self._conn.execute(
                """
                UPDATE jobs SET
                    status=?, pass_tier=?, assigned_machine=?, lease_expires_at=0.0,
                    attempts=?, rescue_attempts=?, rework_rounds_used=?,
                    model_used=?, tier=CASE WHEN ?!='' THEN ? ELSE tier END,
                    video_duration_sec=?, video_frames=?,
                    critic_score=COALESCE(?, critic_score),
                    critic_verdict_json=CASE WHEN ?!='' THEN ? ELSE critic_verdict_json END,
                    zip_name=CASE WHEN ?!='' THEN ? ELSE zip_name END,
                    zip_bytes=CASE WHEN ?>0 THEN ? ELSE zip_bytes END,
                    zip_sha256=CASE WHEN ?!='' THEN ? ELSE zip_sha256 END,
                    comparison_bytes=CASE WHEN ?>0 THEN ? ELSE comparison_bytes END,
                    comparison_sha256=CASE WHEN ?!='' THEN ? ELSE comparison_sha256 END,
                    r2_dir=?,
                    quarantine_path=CASE WHEN ?!='' THEN ? ELSE quarantine_path END,
                    qa_meta_dir=CASE WHEN ?!='' THEN ? ELSE qa_meta_dir END,
                    elapsed_sec=elapsed_sec+?, timings_json=?, error=?,
                    finished_at=CASE WHEN ? IN ('PASS','NEEDS_REVIEW','QUARANTINED','FAILED') THEN ? ELSE 0.0 END,
                    updated_at=?
                WHERE shot_id=?
                """,
                (
                    new_st, new_pt, machine_name if new_st in TERMINAL_STATUSES else "",
                    cur_att, cur_ratt, int(res.get("rework_rounds_used") or 0),
                    model_used, tier, tier,
                    dur, nbf,
                    score,
                    v_json, v_json,
                    str(res.get("zip_name") or ""), str(res.get("zip_name") or ""),
                    int(res.get("zip_bytes") or 0), int(res.get("zip_bytes") or 0),
                    str(res.get("zip_sha256") or ""), str(res.get("zip_sha256") or ""),
                    int(res.get("comparison_bytes") or 0), int(res.get("comparison_bytes") or 0),
                    str(res.get("comparison_sha256") or ""), str(res.get("comparison_sha256") or ""),
                    r2_dir,
                    str(res.get("quarantine_path") or ""), str(res.get("quarantine_path") or ""),
                    str(qa_meta_dir or ""), str(qa_meta_dir or ""),
                    elapsed, t_json, "" if new_st == "PASS" else err_txt[:1000],
                    new_st, now, now, shot_id,
                ),
            )
            self._conn.commit()
        return new_st, 0.0, 0

    def requeue_ids(self, shot_ids: list[str], use_rescue_model: bool = True) -> int:
        """Re-enqueue specific shot_ids (e.g. rejected in qa_dashboard.html)."""
        now = time.time()
        cnt = 0
        target_st = "RESCUE_PENDING" if use_rescue_model else "PENDING"
        target_pt = "rescue_xhigh" if use_rescue_model else "standard"
        with self._lock:
            for sid in shot_ids:
                sid = str(sid).strip()
                if not sid:
                    continue
                cur = self._conn.execute(
                    """
                    UPDATE jobs SET
                        status=?, pass_tier=?, assigned_machine='', lease_expires_at=0.0,
                        rescue_attempts=CASE WHEN ?='rescue_xhigh' THEN 0 ELSE rescue_attempts END,
                        attempts=CASE WHEN ?='standard' THEN 0 ELSE attempts END,
                        finished_at=0.0, updated_at=?
                    WHERE shot_id=?
                    """,
                    (target_st, target_pt, target_pt, target_pt, now, sid),
                )
                cnt += cur.rowcount
            self._conn.commit()
        return cnt

    def requeue_by_status(self, statuses: tuple[str, ...] = ("QUARANTINED", "FAILED"), use_rescue_model: bool = True) -> int:
        with self._lock:
            ph = ",".join("?" for _ in statuses)
            rows = self._conn.execute(f"SELECT shot_id FROM jobs WHERE status IN ({ph})", statuses).fetchall()
        return self.requeue_ids([r["shot_id"] for r in rows], use_rescue_model=use_rescue_model)

    def has_unfinished_work(self) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('PENDING','RESCUE_PENDING','RUNNING')"
            ).fetchone()
            return int(row["c"]) > 0

    def count_pending_jobs(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('PENDING','RESCUE_PENDING')"
            ).fetchone()
            return int(row["c"])

    def all_jobs(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM jobs ORDER BY shot_id ASC").fetchall()
            return [dict(r) for r in rows]

    def get_summary(self) -> dict:
        now = time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt, COALESCE(SUM(video_duration_sec),0) AS dur, "
                "COALESCE(AVG(critic_score), NULL) AS avg_sc, COALESCE(SUM(elapsed_sec),0) AS gpu_s "
                "FROM jobs GROUP BY status"
            ).fetchall()
            counts = {r["status"]: int(r["cnt"]) for r in rows}
            total = sum(counts.values())
            total_vid_s = round(sum(float(r["dur"] or 0.0) for r in rows), 1)
            total_gpu_s = round(sum(float(r["gpu_s"] or 0.0) for r in rows), 1)
            pass_vid_s = round(sum(float(r["dur"] or 0.0) for r in rows if r["status"] == "PASS"), 1)
            sc_row = self._conn.execute(
                "SELECT AVG(critic_score) AS a, COUNT(critic_score) AS n FROM jobs WHERE critic_score IS NOT NULL"
            ).fetchone()
            avg_score = round(float(sc_row["a"]), 2) if (sc_row and sc_row["a"] is not None) else None
            done_cnt = sum(counts.get(k, 0) for k in TERMINAL_STATUSES)
            started_row = self._conn.execute("SELECT value FROM batch_meta WHERE key='started_at'").fetchone()
            started_at = float(started_row["value"]) if started_row else now
            wall_hr = max(1e-4, (now - started_at) / 3600.0)
            cph = round(done_cnt / wall_hr, 2) if done_cnt > 0 and (now - started_at) > 5 else 0.0
            rem = total - done_cnt
            eta_min = round((rem / cph) * 60.0, 1) if cph > 0 and rem > 0 else (0.0 if rem == 0 else None)
            m_rows = self._conn.execute("SELECT * FROM machines ORDER BY name ASC").fetchall()
            machines = [dict(m) for m in m_rows]
            rc_row = self._conn.execute(
                "SELECT COUNT(*) AS tot, COALESCE(SUM(success), 0) AS ok FROM rotation_events"
            ).fetchone()
            r_rows = self._conn.execute(
                "SELECT id, ts, old_machine, old_slot, new_machine, new_slot, reason, success, detail "
                "FROM rotation_events ORDER BY id DESC LIMIT 50"
            ).fetchall()
            rotations = [{**dict(rr), "success": bool(rr["success"])} for rr in r_rows]
        return {
            "total": total,
            "done": done_cnt,
            "remaining": total - done_cnt,
            "pass": counts.get("PASS", 0),
            "needs_review": counts.get("NEEDS_REVIEW", 0),
            "pending": counts.get("PENDING", 0),
            "rescue_pending": counts.get("RESCUE_PENDING", 0),
            "running": counts.get("RUNNING", 0),
            "quarantined": counts.get("QUARANTINED", 0),
            "failed": counts.get("FAILED", 0),
            "pass_rate_pct": round(100.0 * counts.get("PASS", 0) / max(1, done_cnt), 1) if done_cnt else 0.0,
            "avg_critic_score": avg_score,
            "total_video_sec": total_vid_s,
            "passed_video_sec": pass_vid_s,
            "total_gpu_job_hours": round(total_gpu_s / 3600.0, 2),
            "wall_minutes": round((now - started_at) / 60.0, 1),
            "throughput_clips_per_hr": cph,
            "eta_minutes": eta_min,
            "rotation_total": int(rc_row["tot"]) if rc_row else 0,
            "rotation_succeeded": int(rc_row["ok"]) if rc_row else 0,
            "rotations": rotations,
            "machines": machines,
        }

    def export_v11_csvs(self, out_dir: Path, r2_prefix: str = "raw/batch_v1") -> tuple[Path, Path]:
        jobs = self.all_jobs()
        out_dir.mkdir(parents=True, exist_ok=True)
        m_csv = out_dir / "manifest_v1.csv"
        t_csv = out_dir / "movie_titles_v1.csv"
        prefix = r2_prefix.strip("/")
        with m_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.writer(f)
            w.writerow([
                "package_id", "version", "zip_filename", "zip_bytes", "zip_sha256",
                "comparison_filename", "comparison_bytes", "comparison_sha256",
                "sha256_filename", "r2_dir", "status", "pass_tier", "critic_score", "machine",
            ])
            for j in jobs:
                sid = j["shot_id"]
                st_out = "SUCCESS" if j["status"] == "PASS" else j["status"]
                zn = j["zip_name"] or (f"{sid}.zip" if j["status"] == "PASS" else "")
                w.writerow([
                    sid, "v1", zn, j["zip_bytes"], j["zip_sha256"],
                    "comparison.mp4", j["comparison_bytes"], j["comparison_sha256"],
                    f"{zn}.sha256" if zn else "", j["r2_dir"] or f"{prefix}/data/{sid}/v1",
                    st_out, j["pass_tier"], "" if j["critic_score"] is None else j["critic_score"],
                    j["assigned_machine"],
                ])
        with t_csv.open("w", encoding="utf-8", newline="\n") as f:
            w = csv.writer(f)
            w.writerow(["package_id", "movie_title", "r2_path", "zip_sha256"])
            for j in jobs:
                sid = j["shot_id"]
                zn = j["zip_name"] or f"{sid}.zip"
                w.writerow([sid, j["movie_title"], f"{prefix}/data/{sid}/v1/{zn}", j["zip_sha256"]])
        return m_csv, t_csv


def load_requeue_file(path: Path) -> list[str]:
    """Read shot_ids from either JSON (`["id-1", ...]` or `{"shot_ids": [...]}`) or CSV (`package_id`/`shot_id`)."""
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Requeue file not found: {p}")
    if p.suffix.lower() == ".json":
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, list):
            return [str(x["shot_id"] if isinstance(x, dict) else x).strip() for x in doc if x]
        if isinstance(doc, dict):
            lst = doc.get("shot_ids") or doc.get("rejected") or doc.get("items") or []
            return [str(x["shot_id"] if isinstance(x, dict) else x).strip() for x in lst if x]
        return []
    out = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames and any(k in rd.fieldnames for k in ("shot_id", "package_id")):
            col = "shot_id" if "shot_id" in rd.fieldnames else "package_id"
            for row in rd:
                v = (row.get(col) or "").strip()
                if v:
                    out.append(v)
        else:
            fh.seek(0)
            for line in fh:
                v = line.strip().split(",")[0].strip()
                if v and v not in ("shot_id", "package_id"):
                    out.append(v)
    return out


def _sync_remote_qa_meta(client, m: dict, remote_qa_dir: str, local_qa_dir: Path) -> str:
    """Pull tiny JPG contact sheets + critic JSON (~250KB) for live HTML dashboard preview."""
    try:
        _, out, _ = client.exec_command(
            f"ls -1 {shlex.quote(remote_qa_dir)} 2>/dev/null || true", timeout=20
        )
        names = [ln.strip() for ln in out.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
        wanted = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png", ".json"))]
        if not wanted:
            return ""
        local_qa_dir.mkdir(parents=True, exist_ok=True)
        for fn in wanted:
            _fast_transfer(client, m, "get", local_qa_dir / fn, f"{remote_qa_dir}/{fn}")
        return str(local_qa_dir)
    except Exception:
        return ""


def _kill_remote_shot_pgroup(client, r_pidfile: str, r_manifest: str) -> None:
    """Best-effort termination of an entire isolated shot process group (worker + agy + blender)."""
    try:
        q_pf = shlex.quote(r_pidfile)
        q_mf = shlex.quote(r_manifest)
        kill_cmd = (
            f"if [ -s {q_pf} ]; then "
            f"pg=$(cat {q_pf} 2>/dev/null); "
            f"[ -n \"$pg\" ] && kill -TERM -- -\"$pg\" 2>/dev/null || true; "
            f"sleep 0.5; "
            f"[ -n \"$pg\" ] && kill -KILL -- -\"$pg\" 2>/dev/null || true; "
            f"rm -f {q_pf}; "
            f"fi; "
            f"pkill -f {q_mf} 2>/dev/null || true"
        )
        _, ko, _ = client.exec_command(kill_cmd, timeout=12)
        ko.channel.recv_exit_status()
    except Exception:
        pass


def default_ssh_shot_executor(
    m: dict,
    job: dict,
    cfg: dict,
    out_dir: Path,
    opts: argparse.Namespace,
    model_to_use: str,
    heartbeat_cb,
    stop_evt: threading.Event | None = None,
) -> tuple[dict, str, bool]:
    """Execute 1 isolated shot on cloud pod `m` over SSH with cross-process pod-wide GPU/solve/LLM locks.
    Returns `(result_dict, local_qa_meta_dir, is_ssh_infra_error)`."""
    sid = job["shot_id"]
    mname = m["name"]
    ext = job.get("ext") or ".mp4"
    r_in = "/data/raw_inputs"
    r_out = "/data/batch_output"
    r_meta = "/data/queue_meta"
    r_manifest = f"{r_meta}/{sid}_manifest.json"
    r_report = f"{r_meta}/{sid}_report.json"
    r_prog = f"{r_meta}/{sid}_progress.jsonl"
    r_pidfile = f"{r_meta}/{sid}.pgid"
    r_video = f"{r_in}/{sid}{ext}"
    rclone_dest = (cfg.get("rclone_dest") or "").strip()

    client = None
    try:
        client = connect_ssh(m)
        _, so, se = client.exec_command(f"mkdir -p {r_in} {r_out} {r_meta}", timeout=25)
        so.channel.recv_exit_status()
        # Clean any stale leftover worker for this exact shot_id before resuming
        _kill_remote_shot_pgroup(client, r_pidfile, r_manifest)

        task_entry = {
            "shot_id": sid,
            "movie_title": job.get("movie_title") or sid.rsplit("-", 1)[0],
            "source_video": r_video,
        }
        if job.get("rclone_source"):
            task_entry["rclone_source"] = job["rclone_source"]
        else:
            lv = Path(job.get("local_video") or "")
            if not lv.is_file():
                return ({"shot_id": sid, "status": "FAILED", "error": f"Local source missing: {lv}"}, "", False)
            _, chk_o, _ = client.exec_command(
                f"test -s {shlex.quote(r_video)} && echo HAVE_VID || echo NEED_VID", timeout=15
            )
            if "HAVE_VID" not in chk_o.read().decode("utf-8", errors="replace"):
                _fast_transfer(client, m, "put", lv, r_video)

        sftp = client.open_sftp()
        try:
            with sftp.file(r_manifest, "w") as mf:
                mf.write(json.dumps([task_entry], ensure_ascii=False, indent=2))
        finally:
            sftp.close()

        eff_engine = (opts.engine or m.get("engine") or cfg.get("default_engine") or "agy").strip()
        solve_slots = max(1, int(opts.solve_concurrency or 2))
        llm_slots = int(opts.llm_concurrency or 0)
        env_prefix = f"WM_POD_SOLVE_SLOTS={solve_slots} "
        if llm_slots > 0:
            env_prefix += f"WM_POD_LLM_SLOTS={llm_slots} "

        wcmd = [
            "python3", "/opt/wm_cluster/cloud_scripts/run_machine_worker.py",
            "--manifest-json", shlex.quote(r_manifest),
            "--batch-out-root", r_out,
            "--concurrency", "1",
            "--solve-concurrency", str(solve_slots),
            "--engine", shlex.quote(eff_engine),
            "--critic-rounds", str(int(opts.critic_rounds)),
            "--license-mode", shlex.quote(opts.license_mode),
            "--no-sort-fast-first",
            "--progress-jsonl", shlex.quote(r_prog),
            "--report-out", shlex.quote(r_report),
        ]
        if model_to_use:
            wcmd += ["--model", shlex.quote(model_to_use)]
        if opts.critic_engine:
            wcmd += ["--critic-engine", shlex.quote(opts.critic_engine)]
        if opts.critic_model:
            wcmd += ["--critic-model", shlex.quote(opts.critic_model)]
        if opts.no_micro_floor_pin:
            wcmd.append("--no-micro-floor-pin")
        if opts.enable_auto_polish:
            wcmd.append("--enable-auto-polish")
        if cfg.get("dual_model_pool"):
            wcmd.append("--dual-model-pool")
        if rclone_dest:
            wcmd += ["--rclone-dest", shlex.quote(rclone_dest)]

        # On rescue_xhigh pass, clear stale previous quarantine/audit flags while preserving v125 prepass cache!
        prep_cmd = ""
        if job.get("pass_tier") == "rescue_xhigh":
            prep_cmd = f"rm -f /data/workspaces/{shlex.quote(sid)}/_scratch/.blend_solved_patch_sha && "

        inner_cmd = f"echo $$ > {shlex.quote(r_pidfile)}; rm -f {shlex.quote(r_report)}; {prep_cmd}exec env {env_prefix}" + " ".join(wcmd)
        full_cmd = f"setsid bash -c {shlex.quote(inner_cmd)}"
        stdin, stdout, stderr = client.exec_command(full_cmd, get_pty=False)
        stdin.close()
        chan = stdout.channel
        out_tail: list[str] = []
        last_hb = time.time()
        shot_t0 = time.time()
        shot_hard_sec = max(600, int(opts.shot_timeout_minutes * 60))

        while not chan.exit_status_ready():
            while chan.recv_ready():
                chunk = chan.recv(8192).decode("utf-8", errors="replace")
                for ln in chunk.splitlines():
                    if ln.strip():
                        out_tail.append(ln.strip())
                        if len(out_tail) > 80:
                            out_tail.pop(0)
            now = time.time()
            if now - last_hb >= 30.0:
                heartbeat_cb()
                last_hb = now
            if stop_evt is not None and stop_evt.is_set():
                chan.close()
                _kill_remote_shot_pgroup(client, r_pidfile, r_manifest)
                return (
                    {"shot_id": sid, "status": "CANCELLED", "cancelled": True,
                     "elapsed_sec": round(now - shot_t0, 1),
                     "error": "Cancelled by controller shutdown / max-batch-minutes deadline"},
                    "", False,
                )
            if now - shot_t0 > shot_hard_sec:
                chan.close()
                _kill_remote_shot_pgroup(client, r_pidfile, r_manifest)
                return (
                    {"shot_id": sid, "status": "FAILED", "elapsed_sec": round(now - shot_t0, 1),
                     "error": f"Controller shot hard timeout ({opts.shot_timeout_minutes:.0f}m)"},
                    "", False,
                )
            time.sleep(0.6)

        rem_out = stdout.read().decode("utf-8", errors="replace")
        rem_err = stderr.read().decode("utf-8", errors="replace")
        if rem_out:
            out_tail.extend([x.strip() for x in rem_out.splitlines() if x.strip()][-25:])
        rc = chan.recv_exit_status()

        # Fetch isolated 1-shot report JSON
        res_dict = None
        try:
            sftp = client.open_sftp()
            try:
                with sftp.file(r_report, "r") as rf:
                    rep = json.loads(rf.read().decode("utf-8"))
                rs = rep.get("results") or []
                if rs:
                    res_dict = rs[0]
            finally:
                sftp.close()
        except Exception:
            res_dict = None

        if res_dict is None:
            combined = "\n".join(out_tail[-15:]) + "\n" + rem_err[-600:]
            return (
                {
                    "shot_id": sid,
                    "status": "FAILED",
                    "elapsed_sec": round(time.time() - shot_t0, 1),
                    "rate_limited": is_rate_limit_text(combined),
                    "error": f"Worker rc={rc} without report JSON: {combined[-500:]}",
                },
                "",
                False,
            )

        # Pull lightweight QA thumbnails (~250KB JPG sheets + critic JSON) for instant local HTML dashboard!
        local_qa_dir = ""
        if not opts.no_pull_qa_thumbs:
            src_qa = f"{r_out}/qa_meta/{sid}" if res_dict.get("status") == "SUCCESS" else f"{r_out}/quarantine/{sid}"
            local_qa_dir = _sync_remote_qa_meta(client, m, src_qa, out_dir / "qa_meta" / sid)

        # Pull media inline over SSH only when R2 is NOT configured; when R2 IS configured,
        # DynamicClusterRunner streams each finished shot asynchronously in the background from R2
        # so this GPU pod slot immediately claims the next clip with ZERO download wait!
        use_bg_r2_pull = bool(rclone_dest and RCLONE_CONF.is_file())
        if res_dict.get("status") == "SUCCESS" and (not opts.no_pull_media) and (not use_bg_r2_pull):
            _pull_one_shot_media(client, m, r_out, out_dir, res_dict, bool(opts.pull_full_trio), tag="queue-pull")

        return res_dict, local_qa_dir, False
    except Exception as exc:
        return ({"shot_id": sid, "status": "FAILED", "error": f"SSH infra error on {mname}: {exc}"}, "", True)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def _pull_one_shot_from_r2_verified(rclone_dest: str, out_dir: Path, shot_id: str, zip_name: str = "") -> tuple[bool, str]:
    """Download ONE newly completed V1.1 trio directly from Cloudflare R2 ($0 egress) and verify SHA-256."""
    zn = zip_name or f"{shot_id}.zip"
    dst_v1 = Path(out_dir).resolve() / "data" / shot_id / "v1"
    dst_v1.mkdir(parents=True, exist_ok=True)
    if _is_local_trio_verified(Path(out_dir).resolve(), shot_id):
        return True, str(dst_v1)
    src_v1 = f"{rclone_dest.rstrip('/')}/data/{shot_id}/v1"
    try:
        for fn in (zn, "comparison.mp4", f"{zn}.sha256"):
            run_local_rclone(["copyto", f"{src_v1}/{fn}", str(dst_v1 / fn), "--retries", "5", "--low-level-retries", "10"])
        if not _is_local_trio_verified(Path(out_dir).resolve(), shot_id):
            return False, f"SHA-256 verification failed after pulling {shot_id}"
        return True, str(dst_v1)
    except Exception as exc:
        return False, str(exc)


def refresh_delivery_links(
    db: BatchQueueDB,
    out_dir: Path,
    rclone_dest: str,
    public_base_url: str = "",
    expires_hours: float = 168.0,
    publish_r2_index: bool = False,
) -> dict | None:
    """Regenerate `download_links.{json,csv,txt}` + `delivery_portal.html` for all PASS jobs."""
    if not rclone_dest:
        return None
    if (not public_base_url) and (not RCLONE_CONF.is_file()):
        return None
    try:
        from r2_delivery_links import MAX_PRESIGN_SEC, build_shot_links, write_delivery_link_files
        ttl = max(60, min(MAX_PRESIGN_SEC, int(round(float(expires_hours) * 3600.0))))
        items = []
        for j in db.all_jobs():
            if j.get("status") != "PASS":
                continue
            sid = str(j["shot_id"])
            items.append(build_shot_links(
                sid,
                rclone_dest,
                rclone_conf=RCLONE_CONF,
                public_base_url=public_base_url,
                expires_sec=ttl,
                zip_name=str(j.get("zip_name") or f"{sid}.zip"),
                zip_bytes=int(j.get("zip_bytes") or 0),
                zip_sha256=str(j.get("zip_sha256") or ""),
                comparison_bytes=int(j.get("comparison_bytes") or 0),
                critic_score=j.get("critic_score"),
                video_duration_sec=float(j.get("video_duration_sec") or 0.0),
                finished_at=float(j.get("finished_at") or j.get("updated_at") or time.time()),
            ))
        return write_delivery_link_files(
            out_dir,
            items,
            rclone_dest=rclone_dest,
            publish_r2_index=bool(publish_r2_index),
            rclone_conf=RCLONE_CONF,
            public_base_url=public_base_url,
            expires_sec=ttl,
        )
    except Exception as exc:
        print(f"[WARN] Delivery link refresh skipped: {exc}", flush=True)
        return None


def refresh_outputs(
    db: BatchQueueDB,
    out_dir: Path,
    r2_prefix: str,
    rclone_dest: str = "",
    upload_csv: bool = False,
    public_base_url: str = "",
    expires_hours: float = 168.0,
    publish_r2_index: bool = False,
) -> None:
    m_csv, t_csv = db.export_v11_csvs(out_dir, r2_prefix=r2_prefix)
    if rclone_dest:
        refresh_delivery_links(
            db, out_dir, rclone_dest=rclone_dest,
            public_base_url=public_base_url,
            expires_hours=expires_hours,
            publish_r2_index=publish_r2_index,
        )
    try:
        from build_qa_dashboard import generate_dashboard
        generate_dashboard(out_dir, out_html=out_dir / "qa_dashboard.html", extract_thumbs=False, quiet=True)
    except Exception as exc:
        print(f"[WARN] Dashboard auto-refresh skipped: {exc}", flush=True)
    if upload_csv and rclone_dest and RCLONE_CONF.is_file():
        for fp in (m_csv, t_csv):
            try:
                run_local_rclone(["copyto", str(fp), f"{rclone_dest.rstrip('/')}/{fp.name}"])
            except Exception:
                pass


class DynamicClusterRunner:
    """Multi-pod per-slot sliding-window dynamic scheduler with hot-add & 1:1 standby slot auto-rotation."""

    def __init__(
        self,
        db: BatchQueueDB,
        cfg_path: Path,
        out_dir: Path,
        opts: argparse.Namespace,
        shot_executor=default_ssh_shot_executor,
        pod_swap_fn=default_runpod_swap_fn,
        swap_drain_sec: float = 180.0,
    ):
        self.db = db
        self.cfg_path = cfg_path
        self.out_dir = out_dir
        self.opts = opts
        self.shot_executor = shot_executor
        self.pod_swap_fn = pod_swap_fn
        self.swap_drain_sec = max(0.0, float(swap_drain_sec))
        self.stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._machine_threads: dict[str, list[threading.Thread]] = {}
        self._spawned_machines: set[str] = set()
        self._machine_cfgs: dict[str, dict] = {}
        self._machine_active_model: dict[str, str] = {}
        self._machine_fb_tried: dict[str, bool] = {}
        self._inflight_slots: dict[str, int] = {}
        self._cfg_lock = threading.Lock()
        self._swap_lock = threading.Lock()
        self._swapping_machines: set[str] = set()
        self._pending_new_machines: set[str] = set()
        self._replenishing_new: set[str] = set()
        self._pending_rotate_reasons: dict[str, str] = {}
        self._swap_threads: list[threading.Thread] = []
        self._rotation_count = 0
        self._last_failed_swap_ts = 0.0
        self._last_skip_log: dict[str, float] = {}
        self.target_active_pods = 0
        self._loop_tick_s = 1.0
        self._done_since_export = 0
        self._export_lock = threading.Lock()
        self._cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        pull_workers = max(1, min(8, int(getattr(opts, "stream_pull_workers", 2) or 2)))
        self._delivery_pool = ThreadPoolExecutor(max_workers=pull_workers, thread_name_prefix="dl-stream")
        self._pull_fn = _pull_one_shot_from_r2_verified
        self._baidu_upload_fn = None
        self._stream_pulled_ok = 0
        self._baidu_uploaded_ok = 0
        self._stream_pull_lock = threading.Lock()
        self._portal_url_logged = False

    def _read_cfg_fresh(self) -> dict:
        try:
            cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
            self._cfg = cfg
            return cfg
        except Exception:
            return self._cfg

    def _load_active_machines(self) -> list[dict]:
        cfg = self._read_cfg_fresh()
        return [m for m in (cfg.get("machines") or []) if (m.get("ssh_host") or "").strip()]

    def _spawn_machine_slots(self, m: dict, force_online: bool = False) -> None:
        mname = m["name"]
        need_spawn = False
        with self._cfg_lock:
            self._machine_cfgs[mname] = dict(m)
            if force_online:
                self._machine_active_model.pop(mname, None)
                self._machine_fb_tried.pop(mname, None)
            alive_ts = [t for t in self._machine_threads.get(mname, []) if t.is_alive()]
            if mname not in self._spawned_machines or not alive_ts:
                self._spawned_machines.add(mname)
                need_spawn = True
            self._machine_threads[mname] = alive_ts
        self.db.register_machine(
            mname,
            slot=str(m.get("slot") or ""),
            pod_id=str(m.get("pod_id") or ""),
            force_online=force_online,
        )
        if not need_spawn:
            print(
                f"[queue] Reactivated machine '{mname}' (slot={m.get('slot','')}, pod={m.get('pod_id','')}) on dormant pool threads.",
                flush=True,
            )
            return
        conc = int(self.opts.concurrency) if int(self.opts.concurrency or 0) > 0 else int(self._cfg.get("concurrency_per_machine", 4))
        conc = max(1, min(conc, 12))
        print(f"[queue] Attached live machine '{mname}' (slot={m.get('slot','')}, slots={conc}) to dynamic pool.", flush=True)
        spawned_list: list[threading.Thread] = []
        for slot_idx in range(conc):
            t = threading.Thread(
                target=self._slot_worker_loop,
                args=(mname, slot_idx),
                name=f"q-{mname}-s{slot_idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
            spawned_list.append(t)
        with self._cfg_lock:
            self._machine_threads[mname] = spawned_list

    def _retire_local_machine_cfg(self, mname: str) -> None:
        with self._cfg_lock:
            cur = self._machine_cfgs.get(mname)
            if cur is not None:
                cur = dict(cur)
                cur["ssh_host"] = ""
                cur["pod_id"] = ""
                cur["pod_name"] = ""
                self._machine_cfgs[mname] = cur
            self._machine_active_model.pop(mname, None)
            self._machine_fb_tried.pop(mname, None)

    def _log_skip_throttled(self, key: str, msg: str, interval_s: float = 60.0) -> None:
        now = time.time()
        prev = self._last_skip_log.get(key, 0.0)
        if now - prev >= interval_s:
            self._last_skip_log[key] = now
            print(msg, flush=True)

    def _maybe_schedule_rotation(self, old_name: str, reason: str) -> bool:
        """Attempt to reserve an eligible 1:1 standby slot and launch a terminate-first swap thread.
        Pass `old_name=""` to replenish a rested standby slot up to `self.target_active_pods`."""
        if not bool(getattr(self.opts, "auto_rotate_slots", False)) or self.stop_evt.is_set():
            return False
        max_rot = max(0, int(getattr(self.opts, "max_rotations", 30)))
        min_rem = max(1, int(getattr(self.opts, "min_remaining_jobs_to_rotate", 2)))
        min_fail_iv = max(0.0, float(getattr(self.opts, "min_swap_interval_sec", 120.0)))
        allow_unp = bool(getattr(self.opts, "allow_unproxied_rotate", False))

        with self._swap_lock:
            now = time.time()
            in_prog_swaps = len(self._pending_new_machines)
            if self._rotation_count + in_prog_swaps >= max_rot:
                self._log_skip_throttled(
                    "max_rot",
                    f"[rotate] Guardrail: reached max_rotations={max_rot}; skipping rotation ({reason}).",
                )
                if old_name:
                    self._pending_rotate_reasons.pop(old_name, None)
                return False

            if self._last_failed_swap_ts > 0 and (now - self._last_failed_swap_ts) < min_fail_iv:
                return False

            if old_name:
                if old_name in self._swapping_machines:
                    return False
                with self._cfg_lock:
                    cur_live = bool((self._machine_cfgs.get(old_name) or {}).get("ssh_host", "").strip())
                if not cur_live:
                    self._pending_rotate_reasons.pop(old_name, None)
                    return False

            cfg = self._read_cfg_fresh()
            machines = cfg.get("machines") or []
            live_names = {str(m.get("name") or "") for m in machines if (m.get("ssh_host") or "").strip()}

            if not old_name:
                # Replenish only if active live count + pending replenish boots < target_active_pods
                eff_live = len(live_names) + len(self._replenishing_new)
                if self.target_active_pods > 0 and eff_live >= self.target_active_pods:
                    return False
            else:
                if old_name not in live_names:
                    self._retire_local_machine_cfg(old_name)
                    self._pending_rotate_reasons.pop(old_name, None)
                    return False

            pend_cnt = self.db.count_pending_jobs()
            if pend_cnt < min_rem:
                self._log_skip_throttled(
                    f"min_rem:{old_name}",
                    f"[rotate] Guardrail: pending_jobs={pend_cnt} < min_remaining_jobs_to_rotate={min_rem}; skipping swap for '{old_name or 'replenish'}'.",
                )
                return False

            # Strict 1:1 proxy isolation: forbid sharing proxy with ANY live agy OAuth pod,
            # any currently booting replacement pod, OR `old_name` itself!
            used_proxies = active_agy_proxy_hashes(cfg)
            for m in machines:
                mn = str(m.get("name") or "")
                if mn == old_name or mn in self._pending_new_machines:
                    ph = proxy_key_sha256(m)
                    if ph:
                        used_proxies.add(ph)

            old_slot = ""
            if old_name:
                om = next((x for x in machines if x.get("name") == old_name), None)
                old_slot = str((om or {}).get("slot") or "")

            candidates: list[dict] = []
            for m in machines:
                mn = str(m.get("name") or "")
                if not mn or mn == old_name or mn in self._swapping_machines or mn in self._pending_new_machines:
                    continue
                ok, _why = is_slot_standby_ready(
                    m, cfg, used_proxies, self.cfg_path.parent, allow_unproxied=allow_unp
                )
                if ok:
                    candidates.append(m)

            chosen = self.db.pick_next_standby(candidates, now=now)
            if chosen is None:
                if old_name:
                    self._pending_rotate_reasons[old_name] = reason
                self._log_skip_throttled(
                    f"no_standby:{old_name}",
                    f"[rotate] No rested & proxy-unique standby slot ready right now for '{old_name or 'replenish'}' (will retry when a cooldown expires).",
                    interval_s=30.0,
                )
                return False

            new_name = str(chosen["name"])
            new_slot = str(chosen.get("slot") or "")
            if old_name:
                self._swapping_machines.add(old_name)
            else:
                self._replenishing_new.add(new_name)
            self._pending_new_machines.add(new_name)

        t = threading.Thread(
            target=self._execute_rotation_worker,
            args=(old_name, old_slot, new_name, new_slot, reason),
            name=f"rot-{old_name or 'up'}-to-{new_name}",
            daemon=True,
        )
        with self._swap_lock:
            self._swap_threads.append(t)
        t.start()
        return True

    def _execute_rotation_worker(
        self,
        old_name: str,
        old_slot: str,
        new_name: str,
        new_slot: str,
        reason: str,
    ) -> None:
        rot_cd_min = max(0.0, float(getattr(self.opts, "rotate_cooldown_min", 300.0)))
        min_rem = max(1, int(getattr(self.opts, "min_remaining_jobs_to_rotate", 2)))
        try:
            # For non-OFFLINE quota rotation, briefly let already-running sibling clips finish on old pod
            if old_name and (not reason.upper().startswith("OFFLINE")) and self.swap_drain_sec > 0:
                drain_t0 = time.time()
                while not self.stop_evt.is_set() and (time.time() - drain_t0) < self.swap_drain_sec:
                    with self._cfg_lock:
                        infl = int(self._inflight_slots.get(old_name, 0))
                    if infl <= 0:
                        break
                    self.stop_evt.wait(min(1.0, max(0.02, self._loop_tick_s)))

            if self.stop_evt.is_set() or self.db.count_pending_jobs() < min_rem:
                print(
                    f"[rotate] Aborted swap {old_name or '(new)'} -> {new_name}: queue drained/stopping during pre-swap check.",
                    flush=True,
                )
                return

            print(
                f"[rotate] Executing 1:1 isolated swap: {old_name or '(replenish)'} [{old_slot or '-'}] -> "
                f"{new_name} [{new_slot}] (reason={reason}, old_cooldown={rot_cd_min}m)...",
                flush=True,
            )
            swap_res = self.pod_swap_fn(self.cfg_path, old_name, new_name, self.opts, reason)

            if old_name:
                self._retire_local_machine_cfg(old_name)
                self.db.release_machine_jobs(old_name, f"Rotated out -> {new_name} ({reason})")
                self.db.mark_machine_rotated_out(old_name, rot_cd_min, f"Rotated out ({reason})", slot=old_slot)

            # Resolve fresh config for new_name from cluster_config.json (fallback to swap_res dict)
            fresh_cfg = self._read_cfg_fresh()
            new_m = next(
                (m for m in (fresh_cfg.get("machines") or []) if m.get("name") == new_name and (m.get("ssh_host") or "").strip()),
                None,
            )
            if new_m is None and isinstance(swap_res, dict):
                si = swap_res.get("swapped_in") if isinstance(swap_res.get("swapped_in"), dict) else swap_res
                if (si.get("ssh_host") or "").strip():
                    base_m = next((dict(m) for m in (fresh_cfg.get("machines") or []) if m.get("name") == new_name), {"name": new_name, "slot": new_slot})
                    base_m.update({
                        "pod_id": str(si.get("pod_id") or ""),
                        "pod_name": str(si.get("pod_name") or f"wm-{new_slot}"),
                        "ssh_host": str(si.get("ssh_host") or ""),
                        "ssh_port": int(si.get("ssh_port") or 22),
                    })
                    new_m = base_m

            if new_m is None:
                raise RuntimeError(f"Swap callback returned without live ssh_host for '{new_name}'")

            with self._swap_lock:
                self._rotation_count += 1
                if old_name:
                    self._pending_rotate_reasons.pop(old_name, None)

            pod_id_new = str(new_m.get("pod_id") or "")
            self.db.log_rotation(
                old_name, old_slot, new_name, new_slot, reason, True, detail=f"new_pod={pod_id_new}"
            )
            self._spawn_machine_slots(new_m, force_online=True)
            print(
                f"[rotate] OK: {old_name or '(replenish)'} -> {new_name} [{new_slot}] attached "
                f"(pod={pod_id_new}, total_rotations={self._rotation_count}).",
                flush=True,
            )
        except Exception as exc:
            err_msg = str(exc)[:400]
            with self._swap_lock:
                self._last_failed_swap_ts = time.time()
            # If old pod was already torn down before new pod boot failed, reflect retired state cleanly!
            if old_name:
                fresh_cfg = self._read_cfg_fresh()
                om_now = next((m for m in (fresh_cfg.get("machines") or []) if m.get("name") == old_name), None)
                if om_now is not None and not (om_now.get("ssh_host") or "").strip():
                    self._retire_local_machine_cfg(old_name)
                    self.db.release_machine_jobs(old_name, f"Pod terminated before failed swap -> {new_name}")
                    self.db.mark_machine_rotated_out(old_name, rot_cd_min, f"Rotated out (new boot failed: {err_msg[:120]})", slot=old_slot)
                    with self._swap_lock:
                        self._pending_rotate_reasons.pop(old_name, None)
            # Put failed replacement slot `new_name` into cooldown so a broken/expired standby slot
            # (with last_heartbeat=0.0) never causes an infinite poison-slot retry loop!
            if new_name:
                low_err = err_msg.lower()
                is_auth_or_proxy = any(
                    tok in low_err for tok in ("auth_ready=false", "missing_auth", "unauthenticated", "duplicate_proxy")
                )
                fail_cd = rot_cd_min if is_auth_or_proxy else min(rot_cd_min, 15.0)
                if fail_cd > 0:
                    self.db.mark_machine_rotated_out(
                        new_name,
                        fail_cd,
                        f"Standby boot/deploy failed ({'auth/proxy' if is_auth_or_proxy else 'infra'}): {err_msg[:180]}",
                        slot=new_slot,
                    )
            self.db.log_rotation(old_name, old_slot, new_name, new_slot, reason, False, detail=err_msg)
            print(f"[rotate] WARN: Swap {old_name or '(replenish)'} -> {new_name} failed: {err_msg}", flush=True)
        finally:
            with self._swap_lock:
                if old_name:
                    self._swapping_machines.discard(old_name)
                self._pending_new_machines.discard(new_name)
                self._replenishing_new.discard(new_name)

    def _tick_rotations(self) -> None:
        if not bool(getattr(self.opts, "auto_rotate_slots", False)) or self.stop_evt.is_set():
            return
        with self._swap_lock:
            pending_pairs = list(self._pending_rotate_reasons.items())
        for mname, rsn in pending_pairs:
            self._maybe_schedule_rotation(mname, rsn)
        # Also replenish live pod count up to target_active_pods whenever a rested standby wakes up
        self._maybe_schedule_rotation("", "replenish_to_target")

    def _on_shot_passed_stream(self, sid: str, res: dict) -> None:
        """Non-blocking per-shot post-PASS delivery: immediately refresh signed R2 links,
        optionally stream-pull locally, upload DIRECT (no proxy!) to Baidu Netdisk via BaiduPCS-Go,
        optionally publish live R2 index page, and fire webhook notification."""
        rclone_dest = (self._cfg.get("rclone_dest") or "").strip().rstrip("/")
        pub_base = (self._cfg.get("r2_public_base_url") or "").strip().rstrip("/")
        exp_h = float(getattr(self.opts, "link_expires_hours", 168.0) or 168.0)
        pub_idx = bool(getattr(self.opts, "publish_r2_index", True)) and bool(rclone_dest)
        webhook_url = (str(getattr(self.opts, "notify_webhook", "") or "") or str(self._cfg.get("notify_webhook") or "")).strip()
        baidu_dir = (str(getattr(self.opts, "baidu_dir", "") or "") or str(self._cfg.get("baidu_remote_dir") or "")).strip()
        baidu_share = bool(getattr(self.opts, "baidu_share", False) or self._cfg.get("baidu_share", False))
        baidu_period = int(getattr(self.opts, "baidu_share_period", 7))
        baidu_pwd = (str(getattr(self.opts, "baidu_share_pwd", "") or "") or str(self._cfg.get("baidu_share_pwd") or "")).strip()
        baidu_parallel = max(1, min(16, int(getattr(self.opts, "baidu_parallel", 4) or 4)))
        baidu_del_local = bool(getattr(self.opts, "baidu_delete_local", False) or self._cfg.get("baidu_delete_local", False))

        # Local Baidu upload requires the verified trio locally first (if --baidu-delete-local is set, heavy files are deleted immediately after 3/3 remote check!)
        need_local_for_baidu = bool(baidu_dir)
        do_pull = (
            bool(rclone_dest)
            and RCLONE_CONF.is_file()
            and (
                need_local_for_baidu
                or (
                    (not bool(getattr(self.opts, "no_pull_media", False)))
                    and (bool(getattr(self.opts, "stream_pull", True)) or bool(getattr(self.opts, "pull_full_trio", False)))
                )
            )
        )
        zn = str(res.get("zip_name") or f"{sid}.zip")

        def _bg_deliver() -> None:
            local_v1 = ""
            v1_candidate = self.out_dir / "data" / sid / "v1"
            if do_pull:
                ok, info = self._pull_fn(rclone_dest, self.out_dir, sid, zn)
                if ok:
                    local_v1 = info
                    with self._stream_pull_lock:
                        self._stream_pulled_ok += 1
                    print(f"[stream-pull] ✓ '{sid}' downloaded & SHA-256 verified -> {info}", flush=True)
                else:
                    print(f"[stream-pull] WARN: background pull failed for '{sid}' (still safe in R2): {info}", flush=True)
            elif v1_candidate.is_dir():
                local_v1 = str(v1_candidate)

            baidu_rec = None
            if baidu_dir and local_v1:
                try:
                    up_fn = self._baidu_upload_fn
                    if up_fn is None:
                        from baidu_pan_uploader import upload_shot_trio
                        up_fn = upload_shot_trio
                    baidu_rec = up_fn(
                        Path(local_v1),
                        sid,
                        remote_root=baidu_dir,
                        zip_name=zn,
                        parallel=baidu_parallel,
                        create_share=baidu_share,
                        share_period_days=baidu_period,
                        share_pwd=baidu_pwd,
                        delete_local_after=baidu_del_local,
                        out_dir_for_links=self.out_dir,
                        critic_score=res.get("critic_score"),
                        video_duration_sec=float(res.get("video_duration_sec") or 0.0),
                    )
                    if isinstance(baidu_rec, dict) and baidu_rec.get("ok"):
                        with self._stream_pull_lock:
                            self._baidu_uploaded_ok += 1
                        sh_tag = f" | 分享: {baidu_rec['share_url']}" if baidu_rec.get("share_url") else ""
                        del_tag = " [已清本地省盘]" if baidu_rec.get("deleted_local") else ""
                        print(
                            f"[baidu-direct] ✓ '{sid}' -> {baidu_rec.get('remote_dir')} "
                            f"(3/3 size verified, {baidu_rec.get('elapsed_sec', 0)}s, DIRECT 0-proxy){sh_tag}{del_tag}",
                            flush=True,
                        )
                    else:
                        err_b = (baidu_rec or {}).get("error", "unknown error") if isinstance(baidu_rec, dict) else str(baidu_rec)
                        print(f"[baidu-direct] WARN: upload failed for '{sid}' (safe in R2/local): {err_b}", flush=True)
                except Exception as exc:
                    print(f"[baidu-direct] WARN: upload exception for '{sid}': {exc}", flush=True)

            if rclone_dest:
                with self._export_lock:
                    link_info = refresh_delivery_links(
                        self.db,
                        self.out_dir,
                        rclone_dest=rclone_dest,
                        public_base_url=pub_base,
                        expires_hours=exp_h,
                        publish_r2_index=pub_idx,
                    )
                if link_info and link_info.get("has_portal_url") and not self._portal_url_logged:
                    self._portal_url_logged = True
                    print(f"[links] 🌐 Live single-link R2 delivery portal updated -> {link_info['portal_url_file']}", flush=True)

            if webhook_url:
                try:
                    from r2_delivery_links import MAX_PRESIGN_SEC, build_shot_links, send_shot_webhook
                    if rclone_dest:
                        ttl = max(60, min(MAX_PRESIGN_SEC, int(round(exp_h * 3600.0))))
                        sl = build_shot_links(
                            sid, rclone_dest, rclone_conf=RCLONE_CONF, public_base_url=pub_base,
                            expires_sec=ttl, zip_name=zn,
                            zip_bytes=int(res.get("zip_bytes") or 0),
                            zip_sha256=str(res.get("zip_sha256") or ""),
                            comparison_bytes=int(res.get("comparison_bytes") or 0),
                            critic_score=res.get("critic_score"),
                            video_duration_sec=float(res.get("video_duration_sec") or 0.0),
                            local_dir=local_v1,
                        )
                    else:
                        sl = {
                            "shot_id": sid,
                            "zip_bytes": int(res.get("zip_bytes") or 0),
                            "zip_sha256": str(res.get("zip_sha256") or ""),
                            "critic_score": res.get("critic_score"),
                            "local_dir": local_v1,
                            "expires_str": "本地目录",
                        }
                    if isinstance(baidu_rec, dict) and baidu_rec.get("ok"):
                        sl["baidu_remote_dir"] = baidu_rec.get("remote_dir", "")
                        sl["baidu_share_url"] = baidu_rec.get("share_url", "")
                        sl["baidu_share_pwd"] = baidu_rec.get("share_pwd", "")
                    send_shot_webhook(webhook_url, sl, summary=self.db.get_summary())
                except Exception as exc:
                    print(f"[webhook] WARN: {exc}", flush=True)

        if do_pull or rclone_dest or baidu_dir or webhook_url:
            try:
                self._delivery_pool.submit(_bg_deliver)
            except RuntimeError:
                pass

    def _maybe_export(self, force: bool = False) -> None:
        with self._export_lock:
            if not force:
                self._done_since_export += 1
                if self._done_since_export < max(1, int(self.opts.export_every)):
                    return
            self._done_since_export = 0
            rclone_dest = (self._cfg.get("rclone_dest") or "").strip().rstrip("/")
            refresh_outputs(
                self.db,
                self.out_dir,
                r2_prefix=self._cfg.get("r2_prefix", "raw/batch_v1"),
                rclone_dest=rclone_dest,
                upload_csv=force,
                public_base_url=(self._cfg.get("r2_public_base_url") or "").strip().rstrip("/"),
                expires_hours=float(getattr(self.opts, "link_expires_hours", 168.0) or 168.0),
                publish_r2_index=bool(force and getattr(self.opts, "publish_r2_index", True) and rclone_dest),
            )

    def _slot_worker_loop(self, mname: str, slot_idx: int) -> None:
        lease_sec = max(600.0, float(self.opts.shot_timeout_minutes) * 60.0 + 300.0)
        allow_std = not bool(self.opts.rescue_only)
        allow_rsc = bool(self.opts.auto_rescue or self.opts.rescue_only)
        r2_prefix = self._cfg.get("r2_prefix", "raw/batch_v1")
        auto_rot = bool(getattr(self.opts, "auto_rotate_slots", False))
        rot_streak = max(1, int(getattr(self.opts, "rotate_after_streak", 2)))
        rot_on_off = bool(getattr(self.opts, "rotate_on_offline", True))
        rot_cd_min = max(0.0, float(getattr(self.opts, "rotate_cooldown_min", 300.0)))
        fb_model = str(getattr(self.opts, "fallback_model", "") or "").strip()

        while not self.stop_evt.is_set():
            with self._cfg_lock:
                cur_cfg = self._machine_cfgs.get(mname) or {}
                is_live_cfg = bool((cur_cfg.get("ssh_host") or "").strip())
            with self._swap_lock:
                is_swapping = mname in self._swapping_machines
            if (not is_live_cfg) or is_swapping:
                if not self.db.has_unfinished_work():
                    return
                self.stop_evt.wait(min(1.5, max(0.03, self._loop_tick_s)))
                continue

            st, wait_s = self.db.machine_wait_seconds(mname)
            if st == "OFFLINE":
                if not self.db.has_unfinished_work():
                    return
                self.stop_evt.wait(min(5.0 if auto_rot else 10.0, max(0.04, self._loop_tick_s * 2.0)))
                continue
            if st == "COOLDOWN":
                self.stop_evt.wait(min(15.0, max(0.02, wait_s)))
                continue

            job = self.db.claim_next(
                mname, lease_sec=lease_sec, allow_standard=allow_std, allow_rescue=allow_rsc
            )
            if job is None:
                if not self.db.has_unfinished_work():
                    return
                self.stop_evt.wait(min(2.0, max(0.03, self._loop_tick_s)))
                continue

            sid = job["shot_id"]
            is_rescue = job["pass_tier"] == "rescue_xhigh"
            with self._cfg_lock:
                m_cfg = dict(self._machine_cfgs[mname])
                if not (m_cfg.get("ssh_host") or "").strip():
                    # Retired right between check and claim; cleanly return job without executing!
                    self.db.release_job(sid, f"Machine {mname} rotated out prior to dispatch", burn_attempt=False)
                    continue
                if is_rescue:
                    model_use = self.opts.rescue_model.strip()
                else:
                    model_use = self._machine_active_model.get(mname, self.opts.model.strip())
                    if fb_model and model_use == fb_model:
                        self._machine_fb_tried[mname] = True
                self._inflight_slots[mname] = int(self._inflight_slots.get(mname, 0)) + 1

            tag = "RESCUE-XHIGH" if is_rescue else "STD"
            print(f"[{mname}#s{slot_idx}] Claimed '{sid}' ({tag}, model={model_use or 'default'})", flush=True)

            try:
                if self.shot_executor is default_ssh_shot_executor:
                    res, qa_local, is_infra = self.shot_executor(
                        m_cfg, job, self._cfg, self.out_dir, self.opts, model_use,
                        lambda: self.db.renew_lease(sid, mname, lease_sec=lease_sec),
                        stop_evt=self.stop_evt,
                    )
                else:
                    res, qa_local, is_infra = self.shot_executor(
                        m_cfg, job, self._cfg, self.out_dir, self.opts, model_use,
                        lambda: self.db.renew_lease(sid, mname, lease_sec=lease_sec),
                    )
            finally:
                with self._cfg_lock:
                    self._inflight_slots[mname] = max(0, int(self._inflight_slots.get(mname, 1)) - 1)

            if bool(res.get("cancelled")):
                self.db.release_job(sid, str(res.get("error") or "Cancelled on shutdown"), burn_attempt=False)
                return

            with self._cfg_lock:
                live_now = self._machine_cfgs.get(mname) or {}
                pod_stale = (
                    not (live_now.get("ssh_host") or "").strip()
                    or (str(m_cfg.get("pod_id") or "") != str(live_now.get("pod_id") or ""))
                )

            if is_infra:
                err_s = str(res.get("error") or "SSH disconnect")
                self.db.release_job(sid, err_s, burn_attempt=False)
                if pod_stale:
                    print(
                        f"[{mname}#s{slot_idx}] Stale SSH exit on already-rotated pod for '{sid}' -> returned to queue (ignored for new slot state).",
                        flush=True,
                    )
                    continue
                ce = self.db.record_machine_ssh_error(mname, err_s, max_consec=4)
                print(
                    f"[{mname}#s{slot_idx}] SSH error on '{sid}' -> returned to PENDING "
                    f"(consec_err={ce}/4): {err_s[:160]}",
                    flush=True,
                )
                if ce >= 4 and auto_rot and rot_on_off:
                    rsn = f"OFFLINE_ssh_errors_{ce}"
                    with self._swap_lock:
                        self._pending_rotate_reasons[mname] = rsn
                    self._maybe_schedule_rotation(mname, rsn)
                else:
                    self.stop_evt.wait(min(20.0, max(0.02, self._loop_tick_s * ce)))
                continue

            if pod_stale and (
                bool(res.get("rate_limited"))
                or (str(res.get("status") or "FAILED") != "SUCCESS" and is_rate_limit_text(str(res.get("error") or "")))
            ):
                self.db.release_job(sid, f"[Stale RATE_LIMITED on rotated {mname}] {str(res.get('error') or '')[:260]}", burn_attempt=False)
                continue

            new_st, cd_min, streak = self.db.complete_job(
                sid, mname, res,
                model_used=model_use,
                r2_prefix=r2_prefix,
                qa_meta_dir=qa_local,
                auto_rescue=bool(self.opts.auto_rescue),
                max_standard_attempts=int(self.opts.max_standard_attempts),
                max_rescue_attempts=int(self.opts.max_rescue_attempts),
                quota_cooldown_min=float(self.opts.quota_cooldown_min),
            )
            if new_st == "RATE_LIMITED":
                switched_fb = False
                stale_primary_before_fb = False
                if fb_model and (not is_rescue) and model_use != fb_model:
                    with self._cfg_lock:
                        cur_m = self._machine_active_model.get(mname, self.opts.model.strip())
                        fb_tried = bool(self._machine_fb_tried.get(mname, False))
                        if cur_m != fb_model and streak < rot_streak:
                            self._machine_active_model[mname] = fb_model
                            switched_fb = True
                        elif cur_m == fb_model and not fb_tried:
                            stale_primary_before_fb = True

                if switched_fb:
                    brief_cd = min(float(self.opts.quota_cooldown_min), 0.25)
                    self.db.shorten_machine_cooldown(mname, brief_cd)
                    print(
                        f"[{mname}#s{slot_idx}] RATE-LIMITED on '{sid}' (streak={streak}) -> switching intra-slot model "
                        f"'{model_use}' -> fallback '{fb_model}' after {brief_cd * 60.0:.1f}s pause!",
                        flush=True,
                    )
                    continue

                if stale_primary_before_fb:
                    brief_cd = min(float(self.opts.quota_cooldown_min), 0.25)
                    self.db.shorten_machine_cooldown(mname, brief_cd, cap_streak=max(1, rot_streak - 1))
                    print(
                        f"[{mname}#s{slot_idx}] Stale primary-model 429 on '{sid}' while waiting to test fallback '{fb_model}' "
                        f"-> returned to queue (keeping {brief_cd * 60.0:.1f}s pause).",
                        flush=True,
                    )
                    continue

                print(
                    f"[{mname}#s{slot_idx}] RATE-LIMITED/QUOTA on '{sid}' -> returned to queue (0 attempt burned); "
                    f"machine '{mname}' cooling down {cd_min}m (streak={streak})!",
                    flush=True,
                )

                rot_scheduled = False
                if auto_rot and streak >= rot_streak:
                    rsn = f"rate_limit_streak_{streak}"
                    with self._swap_lock:
                        self._pending_rotate_reasons[mname] = rsn
                    rot_scheduled = self._maybe_schedule_rotation(mname, rsn)

                if (not rot_scheduled) and self.opts.auto_down_cooled and streak >= int(self.opts.auto_down_cooled_streak) and m_cfg.get("pod_id"):
                    # Atomic single-terminator guard so two sibling slots never double-terminate the same pod
                    do_term = False
                    with self._cfg_lock:
                        cur_c = self._machine_cfgs.get(mname) or {}
                        if cur_c.get("pod_id") == m_cfg.get("pod_id") and (cur_c.get("ssh_host") or "").strip():
                            cur_copy = dict(cur_c)
                            cur_copy["ssh_host"] = ""
                            cur_copy["pod_id"] = ""
                            cur_copy["pod_name"] = ""
                            self._machine_cfgs[mname] = cur_copy
                            self._machine_active_model.pop(mname, None)
                            self._machine_fb_tried.pop(mname, None)
                            do_term = True
                    if do_term:
                        if auto_rot:
                            self.db.mark_machine_rotated_out(
                                mname, rot_cd_min, f"Auto-terminated after {streak} quota hits (waiting for cooldown)", slot=str(m_cfg.get("slot") or "")
                            )
                            with self._swap_lock:
                                self._pending_rotate_reasons.pop(mname, None)
                        else:
                            self.db.set_machine_offline(mname, f"Auto-terminated after {streak} quota cooldown hits")
                        terminate_single_runpod(self.cfg_path, str(m_cfg["pod_id"]), mname)
                continue

            # Clear any stale pending rotation if this live machine recovered and finished a shot cleanly!
            if not pod_stale:
                with self._swap_lock:
                    self._pending_rotate_reasons.pop(mname, None)

            sc_s = f" score={res.get('critic_score')}" if res.get("critic_score") is not None else ""
            el_s = f" in {float(res.get('elapsed_sec') or 0.0):.1f}s"
            print(f"[{mname}#s{slot_idx}] '{sid}' -> {new_st}{sc_s}{el_s}", flush=True)
            if new_st == "PASS":
                self._on_shot_passed_stream(sid, res)
            self._maybe_export(force=False)

    def run(self, max_batch_minutes: float = 0.0, reload_interval_s: float = 45.0) -> dict:
        t0 = time.time()
        deadline = (t0 + max_batch_minutes * 60.0) if max_batch_minutes > 0 else 0.0
        self._loop_tick_s = min(1.5, max(0.03, float(reload_interval_s) * 0.5))
        initial_active = self._load_active_machines()
        req_target = int(getattr(self.opts, "target_active_pods", 0) or 0)
        self.target_active_pods = req_target if req_target > 0 else len(initial_active)
        for m in initial_active:
            self._spawn_machine_slots(m)
        if not self._spawned_machines:
            if bool(getattr(self.opts, "auto_rotate_slots", False)) and self.target_active_pods > 0:
                self._tick_rotations()
            else:
                raise SystemExit("No machines have `ssh_host` configured in cluster_config.json yet!")

        if bool(getattr(self.opts, "auto_rotate_slots", False)):
            print(
                f"[rotate] Auto-rotation ENABLED: target_active_pods={self.target_active_pods}, "
                f"rotate_after_streak={getattr(self.opts, 'rotate_after_streak', 2)}, "
                f"rotate_cooldown_min={getattr(self.opts, 'rotate_cooldown_min', 300.0)}, "
                f"min_remaining={getattr(self.opts, 'min_remaining_jobs_to_rotate', 2)}, "
                f"max_rotations={getattr(self.opts, 'max_rotations', 30)}"
                + (f", fallback_model={getattr(self.opts, 'fallback_model', '')}" if getattr(self.opts, "fallback_model", "") else ""),
                flush=True,
            )

        last_reload = time.time()
        last_rot_chk = time.time()
        last_stat = time.time()
        rot_check_iv = min(5.0, max(0.04, float(reload_interval_s) * 0.5))
        while not self.stop_evt.is_set():
            if not self.db.has_unfinished_work():
                break
            now = time.time()
            if deadline > 0 and now >= deadline:
                print(f"[queue] Hard deadline ({max_batch_minutes:.1f}m) reached -> draining gracefully...", flush=True)
                self.stop_evt.set()
                break
            if now - last_reload >= reload_interval_s:
                fresh_all = self._read_cfg_fresh().get("machines") or []
                live_by_name = {m["name"]: m for m in fresh_all if (m.get("ssh_host") or "").strip()}
                cleared_names = {m["name"] for m in fresh_all if not (m.get("ssh_host") or "").strip()}
                for mn, m in live_by_name.items():
                    with self._swap_lock:
                        if mn in self._swapping_machines or mn in self._pending_new_machines:
                            continue
                    with self._cfg_lock:
                        prev = self._machine_cfgs.get(mn)
                    if mn not in self._spawned_machines:
                        self._spawn_machine_slots(m)
                    elif prev and (prev.get("ssh_host") != m.get("ssh_host") or prev.get("pod_id") != m.get("pod_id")):
                        self._spawn_machine_slots(m, force_online=True)
                        print(f"[queue] Hot-updated endpoint for '{mn}' (pod={m.get('pod_id','')}).", flush=True)
                # Detect external manual `--down-machine` clearing ssh_host mid-batch
                for mn in cleared_names:
                    with self._swap_lock:
                        if mn in self._swapping_machines or mn in self._pending_new_machines:
                            continue
                    with self._cfg_lock:
                        prev = self._machine_cfgs.get(mn)
                        was_live = bool(prev and (prev.get("ssh_host") or "").strip())
                    if was_live:
                        self._retire_local_machine_cfg(mn)
                        with self._swap_lock:
                            self._pending_rotate_reasons.pop(mn, None)
                        print(f"[queue] Detected cleared ssh_host for '{mn}' -> retired locally.", flush=True)
                last_reload = now
            if bool(getattr(self.opts, "auto_rotate_slots", False)) and (now - last_rot_chk >= rot_check_iv):
                self._tick_rotations()
                last_rot_chk = now
            if now - last_stat >= 60.0:
                sm = self.db.get_summary()
                eta_txt = f"ETA={sm['eta_minutes']}m" if sm["eta_minutes"] is not None else "ETA=..."
                rot_txt = f", ROT={sm['rotation_succeeded']}/{sm['rotation_total']}" if sm.get("rotation_total") else ""
                print(
                    f"[queue-status] PASS={sm['pass']} | RUN={sm['running']} | PEND={sm['pending']} | "
                    f"RESCUE={sm['rescue_pending']} | QUAR={sm['quarantined']} | FAIL={sm['failed']} "
                    f"/ {sm['total']} ({sm['throughput_clips_per_hr']} clips/h, {eta_txt}{rot_txt})",
                    flush=True,
                )
                last_stat = now
            # Check if ALL known machines are OFFLINE
            sm_chk = self.db.get_summary()
            if sm_chk["machines"] and all(x["status"] == "OFFLINE" for x in sm_chk["machines"]):
                with self._swap_lock:
                    swapping_any = bool(self._swapping_machines or self._pending_new_machines)
                if not swapping_any:
                    self._log_skip_throttled(
                        "all_offline",
                        "[queue] WARN: All attached machines are OFFLINE; waiting for standby rotation or hot-added pod in cluster_config.json...",
                        interval_s=15.0,
                    )
                time.sleep(self._loop_tick_s if bool(getattr(self.opts, "auto_rotate_slots", False)) else min(10.0, max(0.05, reload_interval_s)))
            else:
                time.sleep(self._loop_tick_s)

        self.stop_evt.set()
        for t in self._threads:
            t.join(timeout=10.0)
        with self._swap_lock:
            st_copy = list(self._swap_threads)
        for st in st_copy:
            st.join(timeout=15.0)
            if st.is_alive():
                print(f"[rotate] Waiting for in-flight swap thread '{st.name}' to finish recording pod state (up to 90s)...", flush=True)
                st.join(timeout=90.0)
        self.db.recover_expired_leases(force_all=True)
        self._delivery_pool.shutdown(wait=True)
        self._maybe_export(force=True)
        return self.db.get_summary()


def stage_local_clips_to_r2(shots: list[dict], cfg: dict) -> bool:
    r2_in_root = (cfg.get("rclone_input_root") or "").strip()
    if not (r2_in_root and RCLONE_CONF.is_file() and shots):
        return False
    need = [s for s in shots if not s.get("rclone_source") and s.get("local_video")]
    if not need:
        return True
    batch_tag = f"qbatch_{int(time.time())}"
    r2_stage = f"{r2_in_root.rstrip('/')}/{batch_tag}"
    print(f"[queue] Staging {len(need)} clip(s) ONCE to {r2_stage} via 16-stream rclone (0 per-pod upload)...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        for s in need:
            lv = Path(s["local_video"])
            ext = lv.suffix.lower() or ".mp4"
            fn = f"{s['shot_id']}{ext}"
            dst = tp / fn
            try:
                dst.hardlink_to(lv)
            except Exception:
                shutil.copy2(lv, dst)
            s["rclone_source"] = f"{r2_stage}/{fn}"
            s["ext"] = ext
        run_local_rclone(["copy", str(tp), r2_stage, "--transfers", "16", "--checkers", "32"])
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V12.18 Dynamic SQLite Work-Stealing Queue + Per-Shot Streaming Delivery & 1:1 Standby Auto-Rotation")
    ap.add_argument("--config", default=str(CLUSTER_ROOT / "cluster_config.json"))
    ap.add_argument("--input", default="", help="Local directory of raw videos OR .zip archive")
    ap.add_argument("--rclone-input", default="", help="Remote R2/S3 prefix of raw videos (0 local bandwidth)")
    ap.add_argument("--movie-prefix", default="clip", help="Default English prefix for {prefix}-{n}")
    ap.add_argument("--mapping-csv", default="", help="Optional CSV mapping original filenames to shot_id & movie_title")
    ap.add_argument("--output-dir", default=str(CLUSTER_ROOT / "batch_deliveries" / "queue_latest"))
    ap.add_argument("--db", default="", help="Optional custom SQLite DB path (default: <output-dir>/batch_queue.db)")
    ap.add_argument("--status", action="store_true", help="Print live queue progress, ETA & per-machine stats ($0)")
    ap.add_argument("--export-only", action="store_true", help="Re-export V1.1 CSVs & qa_dashboard.html from SQLite ($0)")
    ap.add_argument("--requeue-file", default="", help="JSON/CSV list of shot_ids (e.g. exported from qa_dashboard.html) to re-run")
    ap.add_argument("--retry-quarantined", action="store_true", help="Re-enqueue all QUARANTINED & FAILED clips for rescue pass")
    ap.add_argument("--no-run", action="store_true", help="Only enqueue/requeue into DB without starting cloud workers")
    ap.add_argument("--skip-probe", action="store_true", help="Skip parallel ffprobe duration scan (use file size for fast-first ordering)")
    ap.add_argument("--no-skip-done", action="store_true", help="Do not auto-mark already-verified local trios as PASS")
    ap.add_argument("--engine", default="", choices=["", "agy", "claude", "codex"])
    ap.add_argument("--model", default="gemini-4-neon", help="Primary fast model for standard pass (default: gemini-4-neon)")
    ap.add_argument("--rescue-model", default="gemini-4-neon-xhigh", help="Deep model for automatic rescue pass (default: gemini-4-neon-xhigh)")
    ap.add_argument("--no-auto-rescue", dest="auto_rescue", action="store_false", help="Disable automatic promotion of failed/quarantined clips to xhigh rescue tier")
    ap.set_defaults(auto_rescue=True)
    ap.add_argument("--rescue-only", action="store_true", help="Only claim RESCUE_PENDING jobs (for dedicated xhigh rescue pods)")
    ap.add_argument("--max-standard-attempts", type=int, default=1)
    ap.add_argument("--max-rescue-attempts", type=int, default=1)
    ap.add_argument("--critic-rounds", type=int, default=-1)
    ap.add_argument("--critic-engine", default="", choices=["", "agy", "claude", "codex"])
    ap.add_argument("--critic-model", default="gemini-4-neon")
    ap.add_argument("--license-mode", default="noncommercial", choices=["noncommercial", "commercial"])
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent sliding-window shot slots per machine (default 4)")
    ap.add_argument("--llm-concurrency", type=int, default=0, help="Pod-wide cross-process LLM slot cap (0 = match --concurrency)")
    ap.add_argument("--solve-concurrency", type=int, default=2, help="Pod-wide cross-process CPU solve slot cap (default 2)")
    ap.add_argument("--shot-timeout-minutes", type=float, default=35.0, help="Per-shot controller hard timeout before release/fail")
    ap.add_argument("--quota-cooldown-min", type=float, default=20.0, help="Initial per-machine cooldown minutes after 429/quota hit (exponential backoff to 90m)")
    ap.add_argument("--auto-down-cooled", action="store_true", help="Auto-terminate ONLY an individual pod whose account hits repeated quota cooldowns (saves $/hr!)")
    ap.add_argument("--auto-down-cooled-streak", type=int, default=2, help="Consecutive quota cooldown hits before --auto-down-cooled terminates that pod (default 2)")
    ap.add_argument("--fallback-model", default="", help="Optional intra-slot secondary model tried on 1st 429 before triggering pod rotation on next 429")
    ap.add_argument("--auto-rotate-slots", action="store_true", help="Opt-in 1:1 isolated standby slot failover: backup+terminate exhausted/OFFLINE pod FIRST, then boot least-recently-used rested standby slot (default OFF)")
    ap.add_argument("--target-active-pods", type=int, default=0, help="Max live concurrent pods during --auto-rotate-slots (0 = freeze at initial live pod count)")
    ap.add_argument("--rotate-after-streak", type=int, default=2, help="Consecutive 429/quota hits before replacing a pod (default 2)")
    ap.add_argument("--rotate-cooldown-min", type=float, default=300.0, help="Minutes a rotated-out slot rests before cycling back into standby eligibility (default 300 = 5h)")
    ap.add_argument("--no-rotate-on-offline", dest="rotate_on_offline", action="store_false", help="Disable automatic pod replacement when a pod goes OFFLINE after 4 SSH errors")
    ap.set_defaults(rotate_on_offline=True)
    ap.add_argument("--min-remaining-jobs-to-rotate", type=int, default=2, help="Skip booting a replacement pod when remaining PENDING/RESCUE jobs < N (default 2)")
    ap.add_argument("--max-rotations", type=int, default=30, help="Hard cap on automatic pod swaps per batch run (default 30)")
    ap.add_argument("--min-swap-interval-sec", type=float, default=120.0, help="Backoff seconds after a failed pod swap before retrying (default 120)")
    ap.add_argument("--allow-unproxied-rotate", action="store_true", help="Allow rotating into agy OAuth slots without static_isp_proxy (NOT recommended)")
    ap.add_argument("--rotate-gpu", default="", help="Optional RunPod gpuTypeId override when booting replacement pods")
    ap.add_argument("--rotate-cloud-type", choices=["SECURE", "COMMUNITY", "ALL"], default="SECURE", help="RunPod cloudType for replacement pods (default SECURE)")
    ap.add_argument("--rotate-max-price", type=float, default=1.25, help="Max $/hr for replacement single-GPU pods (default 1.25)")
    ap.add_argument("--rotate-min-vcpu", type=int, default=16, help="Preferred min vCPU for replacement pods with auto-fallback 16->12->8 (default 16)")
    ap.add_argument("--rotate-min-memory", type=int, default=32, help="Minimum host RAM in GB for replacement pods (default 32)")
    ap.add_argument("--rotate-network-volume-id", default="", help="Optional RunPod Network Volume ID mounted on replacement pods")
    ap.add_argument("--no-micro-floor-pin", action="store_true")
    ap.add_argument("--enable-auto-polish", action="store_true")
    ap.add_argument("--pull-full-trio", action="store_true", help="Force background download of .zip + comparison.mp4 + .sha256 for each finished shot")
    ap.add_argument("--no-stream-pull", dest="stream_pull", action="store_false", help="Disable automatic per-shot background R2 download (still uploads to R2 & refreshes live HTTPS links!)")
    ap.set_defaults(stream_pull=True)
    ap.add_argument("--stream-pull-workers", type=int, default=2, help="Background download worker threads for per-shot streaming pull (default 2, zero GPU wait)")
    ap.add_argument("--no-pull-media", action="store_true", help="Keep heavy media in Cloudflare R2 only (still generates instant HTTPS download links for every finished clip!)")
    ap.add_argument("--no-pull-qa-thumbs", action="store_true", help="Skip syncing tiny ~250KB JPG sheets into local qa_meta/ during run")
    ap.add_argument("--link-expires-hours", type=float, default=168.0, help="Presigned Cloudflare R2 HTTPS link lifetime in hours (max 168 = 7 days)")
    ap.add_argument("--no-publish-r2-index", dest="publish_r2_index", action="store_false", help="Do not upload live delivery_portal.html index to R2 after each finished clip")
    ap.set_defaults(publish_r2_index=True)
    ap.add_argument("--notify-webhook", default="", help="Optional Feishu/DingTalk/WeCom/Discord/JSON webhook URL to push clickable download links right as EACH shot finishes")
    ap.add_argument("--baidu-dir", default="", help="Auto-upload EACH finished trio DIRECT (0 proxy!) to this Baidu Netdisk folder via BaiduPCS-Go (e.g. /白模成品交付/wm_v11)")
    ap.add_argument("--baidu-share", action="store_true", help="Auto-generate a Baidu Netdisk share link + extraction code for each uploaded shot")
    ap.add_argument("--baidu-share-period", type=int, default=7, help="Baidu share link validity in days (0 = permanent, 1/7/30; default 7)")
    ap.add_argument("--baidu-share-pwd", default="", help="Optional 4-char custom extraction code for Baidu share links")
    ap.add_argument("--baidu-parallel", type=int, default=4, help="Upload threads per file for BaiduPCS-Go (default 4)")
    ap.add_argument("--baidu-delete-local", action="store_true", help="Delete heavy local .zip & comparison.mp4 ONLY AFTER 3/3 remote Baidu byte-size verification (saves SSD space!)")
    ap.add_argument("--serve-portal", action="store_true", help="Also run a live local/LAN HTTP receiver web page (http://127.0.0.1:8788/) while the batch runs")
    ap.add_argument("--portal-port", type=int, default=8788, help="Port for --serve-portal (default 8788)")
    ap.add_argument("--export-every", type=int, default=1, help="Refresh CSVs & qa_dashboard.html every N completed shots (default 1 = instant per-shot update)")
    ap.add_argument("--max-batch-minutes", type=float, default=0.0, help="Optional global wall-clock cutoff in minutes (0 = run until queue empty)")
    ap.add_argument("--auto-down", action="store_true", help="Backup slots & Terminate ALL RunPod pods to $0.00/hr once queue finishes!")
    ap.add_argument("--pull-r2-mode", default="none", choices=["none", "qa_meta", "comparisons", "full", "quarantine"])
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).resolve() if args.db.strip() else (out_dir / "batch_queue.db")
    db = BatchQueueDB(db_path)

    try:
        if args.status:
            print(json.dumps(db.get_summary(), ensure_ascii=False, indent=2))
            return 0

        if args.requeue_file.strip():
            ids = load_requeue_file(Path(args.requeue_file))
            n = db.requeue_ids(ids, use_rescue_model=True)
            print(f"[queue] Re-queued {n}/{len(ids)} shot(s) from {args.requeue_file} -> RESCUE_PENDING ({args.rescue_model}).", flush=True)

        if args.retry_quarantined:
            n = db.requeue_by_status(("QUARANTINED", "FAILED"), use_rescue_model=True)
            print(f"[queue] Re-queued {n} QUARANTINED/FAILED shot(s) -> RESCUE_PENDING ({args.rescue_model}).", flush=True)

        temp_extract = None
        try:
            if args.rclone_input.strip():
                shots = collect_rclone_shots(args.rclone_input.strip(), args.movie_prefix)
                info = db.enqueue_shots(shots, out_dir=out_dir, skip_verified_local=not args.no_skip_done)
                print(f"[queue] Enqueued R2 input: {info}", flush=True)
            elif args.input.strip():
                in_p = Path(args.input).resolve()
                if in_p.is_file() and in_p.suffix.lower() == ".zip":
                    temp_extract = tempfile.TemporaryDirectory()
                    with zipfile.ZipFile(in_p, "r") as zf:
                        zf.extractall(temp_extract.name)
                    scan_dir = Path(temp_extract.name)
                else:
                    scan_dir = in_p
                shots = collect_shots(scan_dir, args.movie_prefix, args.mapping_csv)
                if not args.skip_probe and shots:
                    print(f"[queue] Fast-probing durations for {len(shots)} clip(s) (8 threads)...", flush=True)
                    with ThreadPoolExecutor(max_workers=8) as pp:
                        durs = list(pp.map(lambda s: probe_video_duration_fast(Path(s["local_video"])), shots))
                    for s, (d_s, nbf) in zip(shots, durs):
                        s["video_duration_sec"] = d_s
                        s["video_frames"] = nbf
                if not args.no_run and not args.export_only:
                    stage_local_clips_to_r2(shots, cfg)
                info = db.enqueue_shots(shots, out_dir=out_dir, skip_verified_local=not args.no_skip_done)
                print(f"[queue] Enqueued local input: {info}", flush=True)

            rc_dest_main = (cfg.get("rclone_dest") or "").strip().rstrip("/")
            pub_base_main = (cfg.get("r2_public_base_url") or "").strip().rstrip("/")

            if args.export_only or args.no_run:
                refresh_outputs(
                    db, out_dir, r2_prefix=cfg.get("r2_prefix", "raw/batch_v1"),
                    rclone_dest=rc_dest_main, public_base_url=pub_base_main,
                    expires_hours=float(args.link_expires_hours),
                    publish_r2_index=bool(args.publish_r2_index and rc_dest_main and args.export_only),
                )
                print(json.dumps(db.get_summary(), ensure_ascii=False, indent=2))
                return 0

            if not db.has_unfinished_work():
                print("[queue] All jobs already finished! Refreshing CSVs, links & dashboard...", flush=True)
                refresh_outputs(
                    db, out_dir, r2_prefix=cfg.get("r2_prefix", "raw/batch_v1"),
                    rclone_dest=rc_dest_main, public_base_url=pub_base_main,
                    expires_hours=float(args.link_expires_hours),
                    publish_r2_index=bool(args.publish_r2_index and rc_dest_main),
                )
                print(json.dumps(db.get_summary(), ensure_ascii=False, indent=2))
                return 0

            if args.serve_portal:
                from r2_delivery_links import serve_live_portal
                pt = threading.Thread(
                    target=serve_live_portal,
                    args=(out_dir, rc_dest_main, RCLONE_CONF, pub_base_main, "0.0.0.0", int(args.portal_port), False),
                    name="live-portal-http",
                    daemon=True,
                )
                pt.start()

            runner = DynamicClusterRunner(db, cfg_path, out_dir, args)

            def _sig_handler(signum, frame):
                print("\n[queue] Interrupt received -> gracefully stopping new claims & saving state...", flush=True)
                runner.stop_evt.set()

            signal.signal(signal.SIGINT, _sig_handler)
            summary = runner.run(max_batch_minutes=float(args.max_batch_minutes or 0.0))
            print("\n=== DYNAMIC QUEUE SUMMARY ===")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print(f"  Dashboard      : {out_dir / 'qa_dashboard.html'}")
            if (out_dir / "delivery_portal.html").is_file():
                print(f"  Delivery Portal: {out_dir / 'delivery_portal.html'}")
                print(f"  Download Links : {out_dir / 'download_links.txt'} (and .csv / .json)")
            if (out_dir / "LIVE_PORTAL_URL.txt").is_file():
                print(f"  Cloud PortalURL: {out_dir / 'LIVE_PORTAL_URL.txt'}")
            if (out_dir / "baidu_links.txt").is_file():
                print(f"  Baidu Pan Links: {out_dir / 'baidu_links.txt'} (and .csv / .json)")
            print(f"  SQLite DB      : {db_path}")

            if args.auto_down:
                print("\n[--auto-down] Backing up slots & terminating ALL RunPod pods to $0.00/hr...", flush=True)
                subprocess.run([sys.executable, str(HERE / "manage_runpod_pods.py"), "--config", str(cfg_path), "--down"], check=False)

            rclone_dest = (cfg.get("rclone_dest") or "").strip()
            if args.pull_r2_mode != "none" and rclone_dest and RCLONE_CONF.is_file():
                subprocess.run(
                    [sys.executable, str(HERE / "pull_r2_deliveries.py"), "--config", str(cfg_path),
                     "--mode", args.pull_r2_mode, "--out-dir", str(out_dir)],
                    check=True,
                )
                refresh_outputs(db, out_dir, r2_prefix=cfg.get("r2_prefix", "raw/batch_v1"))
            return 0
        finally:
            if temp_extract is not None:
                temp_extract.cleanup()
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
