#!/usr/bin/env python3
"""
queue_dispatcher.py (V12.16 Industrial Dynamic Work-Stealing Queue for 50,000s+ / 3,000-10,000+ Clips)

Replaces fixed static slicing (`slices[i % N]`) with a crash-proof SQLite WAL dynamic queue:
  - Per-slot sliding-window dispatch across 1..150 cloud GPU pods (ZERO tail straggler wait!).
  - Fast-first ordering (`G1/G2` short clips grabbed first; `G3/G4` follow smoothly).
  - Lease heartbeat + automatic disconnect/crash recovery (dead pod's clips return to PENDING immediately
    and healthy pods steal & complete them with zero lost work!).
  - Legitimate 429/quota rate-limit detection & per-machine exponential cooldown backoff:
    puts clip back to PENDING without burning attempts, pauses dispatching to the cooled account/pod,
    lets healthy accounts keep draining the queue, and optionally terminates cooled idle pods (`--auto-down-cooled`).
  - Automatic 2-tier `xhigh` rescue (`standard` -> `RESCUE_PENDING` with `--rescue-model gemini-4-neon-xhigh`)
    for quarantined/failed edge cases so stubborn G4 shots get a clean deep pass automatically.
  - Hot-add standby pods mid-batch: re-reads `cluster_config.json` every 45s and attaches newly booted
    pods (`slot_11..slot_NN`) without restarting the batch!
  - Lightweight per-shot `qa_meta/{shot_id}/` thumbnail sync (~250KB JPG sheets + critic JSON) so the
    offline HTML QA Dashboard (`build_qa_dashboard.py`) updates LIVE without pulling 130GB+ of ZIPs!
  - One-command re-queue of clips rejected in the HTML QA Dashboard (`--requeue-file requeue_rejected.json`).

Examples:
  # Launch / resume a 3,333-clip (50,000s) R2-backed batch across 10 live RTX 4090 pods
  python queue_dispatcher.py --input D:\\raw_50k_sec --output-dir D:\\out_50k \\
      --model gemini-4-neon --rescue-model gemini-4-neon-xhigh \\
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
    "429",
    "rate limit",
    "rate_limit",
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


def is_rate_limit_text(text: str) -> bool:
    low = str(text or "").lower()
    return any(tok in low for tok in RATE_LIMIT_TOKENS)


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


def terminate_single_runpod(cfg_path: Path, pod_id: str, machine_name: str) -> bool:
    """Terminate ONLY one cooled/idle RunPod pod (never touches healthy sibling pods!)."""
    if not pod_id:
        return False
    try:
        from manage_runpod_pods import gql
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        api_key = (cfg.get("runpod_api_key") or "").strip()
        if not api_key:
            return False
        mut = "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }"
        gql(api_key, mut, {"input": {"podId": pod_id}})
        for m in cfg.get("machines") or []:
            if m.get("name") == machine_name and m.get("pod_id") == pod_id:
                m["pod_id"] = ""
                m["pod_name"] = ""
                m["ssh_host"] = ""
                m["ssh_port"] = 22
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{machine_name}] Auto-terminated cooled idle pod {pod_id} ($0.00/hr saved!).", flush=True)
        return True
    except Exception as exc:
        print(f"[{machine_name}] WARN: Failed to auto-terminate pod {pod_id}: {exc}", flush=True)
        return False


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

    def register_machine(self, name: str, slot: str = "", pod_id: str = "") -> None:
        now = time.time()
        with self._lock:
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

    def set_machine_cooldown(self, name: str, base_cooldown_min: float, reason: str) -> tuple[float, int]:
        """Put a machine into exponential backoff COOLDOWN (e.g. after 429 / 5h rolling quota)."""
        now = time.time()
        with self._lock:
            row = self._conn.execute("SELECT cooldown_streak FROM machines WHERE name=?", (name,)).fetchone()
            streak = (int(row["cooldown_streak"]) + 1) if row else 1
            cd_min = min(90.0, max(1.0, float(base_cooldown_min)) * (1.5 ** (streak - 1)))
            until = now + cd_min * 60.0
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
        return round(cd_min, 1), streak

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
            row = self._conn.execute("SELECT consecutive_errors FROM machines WHERE name=?", (name,)).fetchone()
            ce = (int(row["consecutive_errors"]) + 1) if row else 1
            new_st = "OFFLINE" if ce >= max_consec else "ONLINE"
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
                    cd_min = round(min(90.0, max(1.0, float(quota_cooldown_min)) * (1.5 ** (streak - 1))), 1)
                    until = now + cd_min * 60.0
                    self._conn.execute(
                        """
                        UPDATE machines SET
                            status='COOLDOWN', cooldown_until=?, cooldown_streak=?,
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


def default_ssh_shot_executor(
    m: dict,
    job: dict,
    cfg: dict,
    out_dir: Path,
    opts: argparse.Namespace,
    model_to_use: str,
    heartbeat_cb,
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
    r_video = f"{r_in}/{sid}{ext}"
    rclone_dest = (cfg.get("rclone_dest") or "").strip()

    client = None
    try:
        client = connect_ssh(m)
        _, so, se = client.exec_command(f"mkdir -p {r_in} {r_out} {r_meta}", timeout=25)
        so.channel.recv_exit_status()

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

        full_cmd = f"{prep_cmd}{env_prefix}" + " ".join(wcmd)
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
            if now - shot_t0 > shot_hard_sec:
                chan.close()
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

        # Pull media locally if requested (or when R2 is not configured)
        no_pull = bool(opts.no_pull_media or (rclone_dest and not opts.pull_full_trio))
        if res_dict.get("status") == "SUCCESS" and not no_pull:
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


def refresh_outputs(db: BatchQueueDB, out_dir: Path, r2_prefix: str, rclone_dest: str = "", upload_csv: bool = False) -> None:
    m_csv, t_csv = db.export_v11_csvs(out_dir, r2_prefix=r2_prefix)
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
    """Multi-pod per-slot sliding-window dynamic scheduler with hot-add machine discovery."""

    def __init__(
        self,
        db: BatchQueueDB,
        cfg_path: Path,
        out_dir: Path,
        opts: argparse.Namespace,
        shot_executor=default_ssh_shot_executor,
    ):
        self.db = db
        self.cfg_path = cfg_path
        self.out_dir = out_dir
        self.opts = opts
        self.shot_executor = shot_executor
        self.stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._spawned_machines: set[str] = set()
        self._machine_cfgs: dict[str, dict] = {}
        self._cfg_lock = threading.Lock()
        self._done_since_export = 0
        self._export_lock = threading.Lock()
        self._cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    def _load_active_machines(self) -> list[dict]:
        try:
            cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
            self._cfg = cfg
        except Exception:
            cfg = self._cfg
        return [m for m in (cfg.get("machines") or []) if (m.get("ssh_host") or "").strip()]

    def _spawn_machine_slots(self, m: dict) -> None:
        mname = m["name"]
        with self._cfg_lock:
            self._machine_cfgs[mname] = m
            if mname in self._spawned_machines:
                return
            self._spawned_machines.add(mname)
        self.db.register_machine(mname, slot=str(m.get("slot") or ""), pod_id=str(m.get("pod_id") or ""))
        conc = int(self.opts.concurrency) if int(self.opts.concurrency or 0) > 0 else int(self._cfg.get("concurrency_per_machine", 4))
        conc = max(1, min(conc, 12))
        print(f"[queue] Attached live machine '{mname}' (slot={m.get('slot','')}, slots={conc}) to dynamic pool.", flush=True)
        for slot_idx in range(conc):
            t = threading.Thread(
                target=self._slot_worker_loop,
                args=(mname, slot_idx),
                name=f"q-{mname}-s{slot_idx}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _maybe_export(self, force: bool = False) -> None:
        with self._export_lock:
            if not force:
                self._done_since_export += 1
                if self._done_since_export < max(1, int(self.opts.export_every)):
                    return
            self._done_since_export = 0
        refresh_outputs(
            self.db,
            self.out_dir,
            r2_prefix=self._cfg.get("r2_prefix", "raw/batch_v1"),
            rclone_dest=(self._cfg.get("rclone_dest") or "").strip(),
            upload_csv=force,
        )

    def _slot_worker_loop(self, mname: str, slot_idx: int) -> None:
        lease_sec = max(600.0, float(self.opts.shot_timeout_minutes) * 60.0 + 300.0)
        allow_std = not bool(self.opts.rescue_only)
        allow_rsc = bool(self.opts.auto_rescue or self.opts.rescue_only)
        r2_prefix = self._cfg.get("r2_prefix", "raw/batch_v1")

        while not self.stop_evt.is_set():
            st, wait_s = self.db.machine_wait_seconds(mname)
            if st == "OFFLINE":
                time.sleep(10.0)
                # Stay dormant unless config reloads a fresh ssh_host for this slot
                continue
            if st == "COOLDOWN":
                self.stop_evt.wait(min(15.0, max(1.0, wait_s)))
                continue

            job = self.db.claim_next(
                mname, lease_sec=lease_sec, allow_standard=allow_std, allow_rescue=allow_rsc
            )
            if job is None:
                if not self.db.has_unfinished_work():
                    return
                self.stop_evt.wait(2.0)
                continue

            sid = job["shot_id"]
            is_rescue = job["pass_tier"] == "rescue_xhigh"
            model_use = (self.opts.rescue_model if is_rescue else self.opts.model).strip()
            tag = "RESCUE-XHIGH" if is_rescue else "STD"
            print(f"[{mname}#s{slot_idx}] Claimed '{sid}' ({tag}, model={model_use or 'default'})", flush=True)

            with self._cfg_lock:
                m_cfg = dict(self._machine_cfgs[mname])

            res, qa_local, is_infra = self.shot_executor(
                m_cfg, job, self._cfg, self.out_dir, self.opts, model_use,
                lambda: self.db.renew_lease(sid, mname, lease_sec=lease_sec),
            )

            if is_infra:
                err_s = str(res.get("error") or "SSH disconnect")
                self.db.release_job(sid, err_s, burn_attempt=False)
                ce = self.db.record_machine_ssh_error(mname, err_s, max_consec=4)
                print(
                    f"[{mname}#s{slot_idx}] SSH error on '{sid}' -> returned to PENDING "
                    f"(consec_err={ce}/4): {err_s[:160]}",
                    flush=True,
                )
                self.stop_evt.wait(min(20.0, 4.0 * ce))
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
                print(
                    f"[{mname}#s{slot_idx}] RATE-LIMITED/QUOTA on '{sid}' -> returned to queue (0 attempt burned); "
                    f"machine '{mname}' cooling down {cd_min:.1f}m (streak={streak})!",
                    flush=True,
                )
                if self.opts.auto_down_cooled and streak >= int(self.opts.auto_down_cooled_streak) and m_cfg.get("pod_id"):
                    self.db.set_machine_offline(mname, f"Auto-terminated after {streak} quota cooldown hits")
                    terminate_single_runpod(self.cfg_path, str(m_cfg["pod_id"]), mname)
                continue

            sc_s = f" score={res.get('critic_score')}" if res.get("critic_score") is not None else ""
            el_s = f" in {float(res.get('elapsed_sec') or 0.0):.1f}s"
            print(f"[{mname}#s{slot_idx}] '{sid}' -> {new_st}{sc_s}{el_s}", flush=True)
            self._maybe_export(force=False)

    def run(self, max_batch_minutes: float = 0.0, reload_interval_s: float = 45.0) -> dict:
        t0 = time.time()
        deadline = (t0 + max_batch_minutes * 60.0) if max_batch_minutes > 0 else 0.0
        for m in self._load_active_machines():
            self._spawn_machine_slots(m)
        if not self._spawned_machines:
            raise SystemExit("No machines have `ssh_host` configured in cluster_config.json yet!")

        last_reload = time.time()
        last_stat = time.time()
        while not self.stop_evt.is_set():
            if not self.db.has_unfinished_work():
                break
            now = time.time()
            if deadline > 0 and now >= deadline:
                print(f"[queue] Hard deadline ({max_batch_minutes:.1f}m) reached -> draining gracefully...", flush=True)
                self.stop_evt.set()
                break
            if now - last_reload >= reload_interval_s:
                for m in self._load_active_machines():
                    prev = self._machine_cfgs.get(m["name"])
                    if m["name"] not in self._spawned_machines:
                        self._spawn_machine_slots(m)
                    elif prev and (prev.get("ssh_host") != m.get("ssh_host") or prev.get("pod_id") != m.get("pod_id")):
                        with self._cfg_lock:
                            self._machine_cfgs[m["name"]] = m
                        self.db.register_machine(m["name"], slot=str(m.get("slot") or ""), pod_id=str(m.get("pod_id") or ""))
                        print(f"[queue] Hot-updated endpoint for '{m['name']}' (pod={m.get('pod_id','')}).", flush=True)
                last_reload = now
            if now - last_stat >= 60.0:
                sm = self.db.get_summary()
                eta_txt = f"ETA={sm['eta_minutes']}m" if sm["eta_minutes"] is not None else "ETA=..."
                print(
                    f"[queue-status] PASS={sm['pass']} | RUN={sm['running']} | PEND={sm['pending']} | "
                    f"RESCUE={sm['rescue_pending']} | QUAR={sm['quarantined']} | FAIL={sm['failed']} "
                    f"/ {sm['total']} ({sm['throughput_clips_per_hr']} clips/h, {eta_txt})",
                    flush=True,
                )
                last_stat = now
            # Check if ALL known machines are OFFLINE
            sm_chk = self.db.get_summary()
            if sm_chk["machines"] and all(x["status"] == "OFFLINE" for x in sm_chk["machines"]):
                print("[queue] WARN: All attached machines are OFFLINE; waiting for hot-added pod in cluster_config.json...", flush=True)
                time.sleep(10.0)
            else:
                time.sleep(min(1.5, max(0.04, float(reload_interval_s) * 0.5)))

        self.stop_evt.set()
        for t in self._threads:
            t.join(timeout=10.0)
        self.db.recover_expired_leases(force_all=True)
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
    ap = argparse.ArgumentParser(description="V12.16 Industrial Dynamic SQLite Work-Stealing Queue Dispatcher")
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
    ap.add_argument("--no-micro-floor-pin", action="store_true")
    ap.add_argument("--enable-auto-polish", action="store_true")
    ap.add_argument("--pull-full-trio", action="store_true", help="Also download .zip + comparison.mp4 + .sha256 live to local PC")
    ap.add_argument("--no-pull-media", action="store_true", help="Keep heavy media in Cloudflare R2 (recommended for 3,000+ clips!)")
    ap.add_argument("--no-pull-qa-thumbs", action="store_true", help="Skip syncing tiny ~250KB JPG sheets into local qa_meta/ during run")
    ap.add_argument("--export-every", type=int, default=5, help="Refresh CSVs & qa_dashboard.html every N completed shots (default 5)")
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

            if args.export_only or args.no_run:
                refresh_outputs(db, out_dir, r2_prefix=cfg.get("r2_prefix", "raw/batch_v1"))
                print(json.dumps(db.get_summary(), ensure_ascii=False, indent=2))
                return 0

            if not db.has_unfinished_work():
                print("[queue] All jobs already finished! Refreshing CSVs & dashboard...", flush=True)
                refresh_outputs(db, out_dir, r2_prefix=cfg.get("r2_prefix", "raw/batch_v1"))
                print(json.dumps(db.get_summary(), ensure_ascii=False, indent=2))
                return 0

            runner = DynamicClusterRunner(db, cfg_path, out_dir, args)

            def _sig_handler(signum, frame):
                print("\n[queue] Interrupt received -> gracefully stopping new claims & saving state...", flush=True)
                runner.stop_evt.set()

            signal.signal(signal.SIGINT, _sig_handler)
            summary = runner.run(max_batch_minutes=float(args.max_batch_minutes or 0.0))
            print("\n=== DYNAMIC QUEUE SUMMARY ===")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            print(f"  Dashboard: {out_dir / 'qa_dashboard.html'}")
            print(f"  SQLite DB: {db_path}")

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
