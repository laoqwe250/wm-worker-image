"""
dispatch_batch.py
Zero-Token Local 2-Machine Batch Dispatcher, Comparison Video Puller & V1.1 CSV Aggregator.

Workflow from your local Windows 2060 PC:
  1. Reads an input directory of raw shots OR a WeChat raw `.zip` archive (+ optional Excel/CSV shot table).
  2. Assigns compliant V1.1 permanent package IDs (`^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$`).
  3. Splits shots evenly across active cloud machines (`machine_01` gets 1..N/2, `machine_02` gets N/2+1..N).
  4. Uploads raw videos over direct SFTP (0 MB proxy traffic!) and runs `run_machine_worker.py` in parallel.
  5. Pulls back `comparison.mp4` (or full 3-file trios with `--pull-full-trio`) for instant local inspection.
  6. Generates batch-level `manifest_v1.csv` and `movie_titles_v1.csv` with verified SHA-256 & byte counts.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

from deploy_two_machines import _fast_transfer, connect_ssh, run_remote

CLUSTER_ROOT = Path(__file__).resolve().parent.parent
RCLONE_EXE = CLUSTER_ROOT / "tools" / "rclone" / "rclone.exe"
RCLONE_CONF = CLUSTER_ROOT / "rclone.conf"

ID_REGEX = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def rclone_bin() -> str:
    return str(RCLONE_EXE) if RCLONE_EXE.is_file() else "rclone"


def run_local_rclone(args_list: list[str]) -> subprocess.CompletedProcess:
    cmd = [rclone_bin()]
    if RCLONE_CONF.is_file():
        cmd += ["--config", str(RCLONE_CONF)]
    cmd += args_list
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def collect_rclone_shots(rclone_input: str, movie_prefix: str) -> list[dict]:
    """List video files directly inside a remote R2/S3 prefix (0 local download!)."""
    res = run_local_rclone(["lsjson", "--files-only", "-R", rclone_input])
    items = json.loads(res.stdout or "[]")
    items.sort(key=lambda x: x.get("Path", ""))
    prefix_slug = slugify_prefix(movie_prefix)
    shots = []
    idx = 0
    for it in items:
        rel_path = it.get("Path", "")
        ext = Path(rel_path).suffix.lower()
        if ext not in VIDEO_EXTS:
            continue
        idx += 1
        stem = Path(rel_path).stem
        shot_id = stem if ID_REGEX.match(stem) else f"{prefix_slug}-{idx}"
        shots.append({
            "shot_id": shot_id,
            "local_video": None,
            "rclone_source": f"{rclone_input.rstrip('/')}/{rel_path}",
            "movie_title": movie_prefix,
            "ext": ext,
        })
    if not shots:
        raise RuntimeError(f"No video files found in remote rclone path: {rclone_input}")
    return shots


def slugify_prefix(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s or "shot_batch"


def collect_shots(input_path: Path, movie_prefix: str, mapping_csv: str) -> list[dict]:
    """Build list of {shot_id, local_video, movie_title} from directory or WeChat .zip."""
    mapping = {}
    if mapping_csv and Path(mapping_csv).is_file():
        with open(mapping_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                fname = (row.get("filename") or row.get("file") or row.get("原片文件名") or "").strip()
                sid = (row.get("shot_id") or row.get("id") or row.get("包名") or "").strip()
                title = (row.get("movie_title") or row.get("片名") or movie_prefix).strip()
                if fname and sid:
                    mapping[fname] = (sid, title)

    files = sorted([p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS])
    if not files:
        raise RuntimeError(f"No video files found in {input_path}")

    shots = []
    prefix_slug = slugify_prefix(movie_prefix)
    for idx, vf in enumerate(files, start=1):
        if vf.name in mapping:
            shot_id, mtitle = mapping[vf.name]
        elif ID_REGEX.match(vf.stem):
            shot_id, mtitle = vf.stem, movie_prefix
        else:
            shot_id, mtitle = f"{prefix_slug}-{idx}", movie_prefix

        if not ID_REGEX.match(shot_id):
            raise ValueError(f"Generated/mapped shot_id '{shot_id}' violates regex ^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")
        shots.append({"shot_id": shot_id, "local_video": vf, "movie_title": mtitle})
    return shots


def _is_local_trio_verified(out_dir: Path, shot_id: str) -> bool:
    """Return True if local data/{shot_id}/v1/{shot_id}.zip + .sha256 + comparison.mp4 exist and pass SHA-256."""
    v1 = out_dir / "data" / shot_id / "v1"
    zp = v1 / f"{shot_id}.zip"
    sp = v1 / f"{shot_id}.zip.sha256"
    cp = v1 / "comparison.mp4"
    if not (zp.is_file() and sp.is_file() and cp.is_file() and zp.stat().st_size > 100_000):
        return False
    try:
        line = sp.read_text(encoding="utf-8").strip()
        exp_hex = line.split()[0].lower()
        h = hashlib.sha256()
        with zp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest().lower() == exp_hex
    except Exception:
        return False


def _pull_one_shot_media(
    client,
    m: dict,
    remote_out_dir: str,
    local_out_dir: Path,
    res: dict,
    pull_full_trio: bool,
    tag: str = "",
) -> bool:
    sid = res["shot_id"]
    r_dir = f"{remote_out_dir}/data/{sid}/v1"
    l_dir = local_out_dir / "data" / sid / "v1"
    l_dir.mkdir(parents=True, exist_ok=True)
    comp_dst = l_dir / "comparison.mp4"
    if not comp_dst.is_file() or comp_dst.stat().st_size == 0:
        _fast_transfer(client, m, "get", comp_dst, f"{r_dir}/comparison.mp4")
    if pull_full_trio:
        zname = res.get("zip_name") or f"{sid}.zip"
        z_dst = l_dir / zname
        s_dst = l_dir / f"{zname}.sha256"
        if not z_dst.is_file() or z_dst.stat().st_size == 0:
            _fast_transfer(client, m, "get", z_dst, f"{r_dir}/{zname}")
        if not s_dst.is_file() or s_dst.stat().st_size == 0:
            _fast_transfer(client, m, "get", s_dst, f"{r_dir}/{zname}.sha256")
    if tag:
        print(f"[{m['name']}][{tag}] Pulled finished shot '{sid}' -> {l_dir}", flush=True)
    return True


def run_slice_on_machine(
    m: dict,
    slice_shots: list[dict],
    cfg: dict,
    local_out_dir: Path,
    pull_full_trio: bool,
    engine_override: str = "",
    engines_override: str = "",
    claude_model: str = "",
    codex_model: str = "",
    critic_rounds: int = -1,
    critic_engine: str = "",
    r2_direct: bool = False,
    no_pull_media: bool = False,
    license_mode: str = "noncommercial",
    model_override: str = "",
    critic_model: str = "",
    concurrency_override: int = 0,
    llm_concurrency: int = 0,
    max_batch_minutes: float = 0.0,
    solve_concurrency: int = 2,
    no_micro_floor_pin: bool = False,
    enable_auto_polish: bool = False,
    no_sort_fast_first: bool = False,
    stream_pull: bool = True,
) -> list[dict]:
    name = m["name"]
    if not slice_shots:
        return []

    client = connect_ssh(m)
    try:
        remote_in_dir = "/data/raw_inputs"
        remote_out_dir = "/data/batch_output"
        run_remote(client, f"mkdir -p {remote_in_dir} {remote_out_dir}", name)

        sftp = client.open_sftp()
        remote_manifest = []
        if r2_direct:
            # Zero local bandwidth! Only send tiny manifest.json; each GPU pod pulls raw clips directly from R2 over 10Gbps!
            for item in slice_shots:
                ext = item.get("ext") or (item["local_video"].suffix.lower() if item.get("local_video") else ".mp4")
                remote_manifest.append({
                    "shot_id": item["shot_id"],
                    "movie_title": item["movie_title"],
                    "rclone_source": item["rclone_source"],
                    "source_video": f"{remote_in_dir}/{item['shot_id']}{ext}",
                })
            print(f"[{name}] Dispatching {len(slice_shots)} R2-direct clip(s) (0 MB local SFTP upload)...", flush=True)
            with sftp.file(f"{remote_in_dir}/manifest.json", "w") as mf:
                mf.write(json.dumps(remote_manifest, ensure_ascii=False, indent=2))
        else:
            # Pack this machine's assigned raw clips into 1 uncompressed zip for fast single-stream SFTP upload
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmpz:
                tmp_zip_path = Path(tmpz.name)
            try:
                with zipfile.ZipFile(tmp_zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
                    for item in slice_shots:
                        arc_name = f"{item['shot_id']}{item['local_video'].suffix.lower()}"
                        zf.write(item["local_video"], arcname=arc_name)
                        remote_manifest.append({
                            "shot_id": item["shot_id"],
                            "movie_title": item["movie_title"],
                            "source_video": f"{remote_in_dir}/{arc_name}",
                        })

                print(f"[{name}] Uploading {len(slice_shots)} clip(s) ({tmp_zip_path.stat().st_size / 1e6:.1f} MB) via direct SFTP...", flush=True)
                sftp.put(str(tmp_zip_path), f"{remote_in_dir}/slice_inputs.zip")
                with sftp.file(f"{remote_in_dir}/manifest.json", "w") as mf:
                    mf.write(json.dumps(remote_manifest, ensure_ascii=False, indent=2))
            finally:
                tmp_zip_path.unlink(missing_ok=True)
            run_remote(client, f"unzip -oq {remote_in_dir}/slice_inputs.zip -d {remote_in_dir} && rm -f {remote_in_dir}/slice_inputs.zip", name)

        # Close initial SFTP channel BEFORE long-running remote worker pool (prevents NAT/idle channel EOF!)
        sftp.close()

        # Run worker pool on cloud GPU machine (supports agy / claude / codex / mixed!)
        eff_engine = (engine_override or m.get("engine") or cfg.get("default_engine") or "agy").strip()
        eff_conc = int(concurrency_override) if int(concurrency_override or 0) > 0 else int(cfg.get("concurrency_per_machine", 5))
        worker_cmd = [
            "python3", "/opt/wm_cluster/cloud_scripts/run_machine_worker.py",
            "--manifest-json", f"{remote_in_dir}/manifest.json",
            "--batch-out-root", remote_out_dir,
            "--concurrency", str(eff_conc),
            "--engine", shlex.quote(eff_engine),
            "--report-out", f"{remote_out_dir}/worker_report.json",
        ]
        if int(llm_concurrency or 0) > 0:
            worker_cmd += ["--llm-concurrency", str(int(llm_concurrency))]
        if int(solve_concurrency or 0) > 0:
            worker_cmd += ["--solve-concurrency", str(int(solve_concurrency))]
        if no_micro_floor_pin:
            worker_cmd.append("--no-micro-floor-pin")
        if enable_auto_polish:
            worker_cmd.append("--enable-auto-polish")
        if no_sort_fast_first:
            worker_cmd.append("--no-sort-fast-first")
        if float(max_batch_minutes or 0.0) > 0:
            worker_cmd += ["--max-batch-minutes", f"{float(max_batch_minutes):.1f}"]
        worker_cmd += ["--progress-jsonl", f"{remote_out_dir}/worker_progress.jsonl"]
        if engines_override.strip():
            worker_cmd += ["--engines", shlex.quote(engines_override.strip())]
        if model_override.strip():
            worker_cmd += ["--model", shlex.quote(model_override.strip())]
        if claude_model.strip():
            worker_cmd += ["--claude-model", shlex.quote(claude_model.strip())]
        if codex_model.strip():
            worker_cmd += ["--codex-model", shlex.quote(codex_model.strip())]
        worker_cmd += ["--critic-rounds", str(int(critic_rounds))]
        worker_cmd += ["--license-mode", shlex.quote(license_mode)]
        if critic_engine.strip():
            worker_cmd += ["--critic-engine", shlex.quote(critic_engine.strip())]
        if critic_model.strip():
            worker_cmd += ["--critic-model", shlex.quote(critic_model.strip())]
        if cfg.get("dual_model_pool"):
            worker_cmd.append("--dual-model-pool")
        if cfg.get("rclone_dest", "").strip():
            worker_cmd += ["--rclone-dest", shlex.quote(cfg["rclone_dest"].strip())]

        # V12.15 Instant Per-Shot Streaming Pull: downloads each finished ZIP+comparison the SECOND it completes!
        pulled_sids: set[str] = set()
        stop_evt = threading.Event()
        poll_thr = None
        if stream_pull and not no_pull_media:
            def _stream_pull_loop():
                p_cli = None
                try:
                    while not stop_evt.wait(12.0):
                        try:
                            if p_cli is None:
                                p_cli = connect_ssh(m)
                            _, p_out, _ = p_cli.exec_command(
                                f"cat {remote_out_dir}/worker_progress.jsonl 2>/dev/null || true",
                                timeout=20,
                            )
                            raw_lines = p_out.read().decode("utf-8", errors="replace").splitlines()
                            for ln in raw_lines:
                                ln = ln.strip()
                                if not ln:
                                    continue
                                try:
                                    rec = json.loads(ln)
                                except Exception:
                                    continue
                                sid = str(rec.get("shot_id") or "")
                                if not sid or sid in pulled_sids or rec.get("status") != "SUCCESS":
                                    continue
                                _pull_one_shot_media(p_cli, m, remote_out_dir, local_out_dir, rec, pull_full_trio, tag="stream-pull")
                                pulled_sids.add(sid)
                        except Exception:
                            if p_cli is not None:
                                try:
                                    p_cli.close()
                                except Exception:
                                    pass
                                p_cli = None
                finally:
                    if p_cli is not None:
                        try:
                            p_cli.close()
                        except Exception:
                            pass

            poll_thr = threading.Thread(target=_stream_pull_loop, daemon=True)
            poll_thr.start()

        try:
            rc, _ = run_remote(client, " ".join(worker_cmd), name)
        finally:
            stop_evt.set()
            if poll_thr is not None:
                poll_thr.join(timeout=8.0)

        # Open a FRESH SFTP channel (with automatic SSH reconnect fallback after multi-hour runs!)
        try:
            sftp = client.open_sftp()
        except Exception:
            try:
                client.close()
            except Exception:
                pass
            client = connect_ssh(m)
            sftp = client.open_sftp()

        # Download tiny worker_report.json (and any remaining media not already streamed!)
        with sftp.file(f"{remote_out_dir}/worker_report.json", "r") as rf:
            report = json.loads(rf.read().decode("utf-8"))
        sftp.close()

        for res in report.get("results", []):
            res["machine"] = name
            if res.get("status") != "SUCCESS" or no_pull_media:
                continue
            sid = res["shot_id"]
            if sid in pulled_sids:
                continue
            _pull_one_shot_media(client, m, remote_out_dir, local_out_dir, res, pull_full_trio, tag="final-pull")
            pulled_sids.add(sid)

        return report.get("results", [])
    finally:
        client.close()


def write_batch_csvs(all_results: list[dict], shots_meta: dict[str, dict], out_dir: Path, r2_prefix: str) -> None:
    manifest_csv = out_dir / "manifest_v1.csv"
    titles_csv = out_dir / "movie_titles_v1.csv"
    prefix = r2_prefix.strip("/")

    with manifest_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow([
            "package_id", "version", "zip_filename", "zip_bytes", "zip_sha256",
            "comparison_filename", "comparison_bytes", "comparison_sha256",
            "sha256_filename", "r2_dir", "status",
        ])
        for r in sorted(all_results, key=lambda x: x["shot_id"]):
            sid = r["shot_id"]
            r2_dir = f"{prefix}/data/{sid}/v1"
            w.writerow([
                sid, "v1", r.get("zip_name", ""), r.get("zip_bytes", 0), r.get("zip_sha256", ""),
                "comparison.mp4", r.get("comparison_bytes", 0), r.get("comparison_sha256", ""),
                f"{r.get('zip_name', '')}.sha256", r2_dir, r.get("status", "FAILED"),
            ])

    with titles_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["package_id", "movie_title", "r2_path", "zip_sha256"])
        for r in sorted(all_results, key=lambda x: x["shot_id"]):
            sid = r["shot_id"]
            mtitle = shots_meta.get(sid, {}).get("movie_title", sid.rsplit("-", 1)[0])
            r2_path = f"{prefix}/data/{sid}/v1/{r.get('zip_name', '')}"
            w.writerow([sid, mtitle, r2_path, r.get("zip_sha256", "")])


def main():
    ap = argparse.ArgumentParser(description="Dispatch white-model batch across 1..150 cloud GPU machines (SFTP or R2-direct)")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "cluster_config.json"))
    ap.add_argument("--input", default="", help="Local directory of raw video clips OR WeChat .zip archive")
    ap.add_argument("--rclone-input", default="", help="Remote R2/S3 folder of raw videos (e.g. r2:bucket/raw_inputs) for 0-local-bandwidth 120-pod dispatch!")
    ap.add_argument("--movie-prefix", default="pilot_clip", help="Default English movie prefix for {prefix}-{n}")
    ap.add_argument("--mapping-csv", default="", help="Optional CSV mapping original filenames to shot_id & movie_title")
    ap.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "batch_deliveries" / "latest"))
    ap.add_argument("--pull-full-trio", action="store_true", help="Pull .zip + comparison.mp4 + .sha256 back to local PC (ignored if --no-pull-media)")
    ap.add_argument("--no-pull-media", action="store_true", help="Skip downloading media back to local PC when streaming directly to R2/S3 (essential for 100+ pods!)")
    ap.add_argument("--engine", default="", choices=["", "agy", "claude", "codex", "mixed"], help="Override agent engine across machines")
    ap.add_argument("--engines", default="", help="Custom comma-separated engine pool, e.g. 'agy,claude,codex'")
    ap.add_argument("--model", default="", help="Optional explicit primary model override (e.g. gemini-4-neon for fast <=30m batches, or gemini-4-neon-xhigh for deep G4)")
    ap.add_argument("--claude-model", default="", help="Optional Claude model override")
    ap.add_argument("--codex-model", default="", help="Optional Codex model override")
    ap.add_argument("--critic-rounds", type=int, default=-1, help="V11.4 MANDATORY Post-Render Visual Inspection + hard-capped rework rounds (-1 = max 2 reworks / 3 renders total, then auto-quarantine; NEVER skipped!)")
    ap.add_argument("--critic-engine", default="", choices=["", "agy", "claude", "codex"], help="Optional cross-engine visual critic")
    ap.add_argument("--critic-model", default="", help="Optional visual critic model override (e.g. gemini-4-neon to avoid 6-min xhigh timeouts)")
    ap.add_argument("--concurrency", type=int, default=0, help="Override per-machine concurrent shot workers (0 = use cluster_config.json)")
    ap.add_argument("--llm-concurrency", type=int, default=0, help="Max simultaneous active LLM sessions per machine (0 = match --concurrency)")
    ap.add_argument("--solve-concurrency", type=int, default=2, help="V12.15 max simultaneous CPU outer finalize_and_solve_scene() jobs per machine (default 2)")
    ap.add_argument("--no-micro-floor-pin", action="store_true", help="Disable V12.15 safe <=2.0cm foot/ankle C1 floor lift")
    ap.add_argument("--enable-auto-polish", action="store_true", help="Opt-in full 0-token post-audit residual polisher (OFF by default)")
    ap.add_argument("--no-sort-fast-first", action="store_true", help="Keep original input order instead of dispatching fast/short clips first")
    ap.add_argument("--no-stream-pull", action="store_true", help="Wait until whole batch finishes before pulling media (default: instant per-shot stream pull)")
    ap.add_argument("--skip-done", action="store_true", help="Skip clips whose local output trio already exists and passes SHA-256 verification (ideal for hot-pod resume)")
    ap.add_argument("--watch-dir", default="", help="V12.15 Hot-Pod continuous inbox folder: keep live pod(s) warm across multiple incoming video drops (zero cold boot!)")
    ap.add_argument("--idle-shutdown-minutes", type=float, default=15.0, help="In --watch-dir mode, auto-terminate pods to $0.00/hr after M idle minutes (default 15.0, 0 = never)")
    ap.add_argument("--poll-interval-sec", type=float, default=15.0, help="Poll interval in seconds for --watch-dir mode (default 15)")
    ap.add_argument("--max-batch-minutes", type=float, default=0.0, help="Hard batch deadline in minutes passed to run_machine_worker.py (0 = unlimited)")
    ap.add_argument("--license-mode", default="noncommercial", choices=["noncommercial", "commercial"], help="noncommercial: GVHMR+VGGT-1B; commercial: RTMW3D-X+blender-json")
    ap.add_argument("--auto-down", action="store_true", help="Automatically backup slots & Terminate ALL RunPod GPU pods to $0.00/hr the instant batch finishes uploading to R2!")
    ap.add_argument("--pull-r2-mode", default="none", choices=["none", "qa_meta", "comparisons", "full", "quarantine"], help="After batch (and --auto-down), automatically pull finished deliveries (or tiny qa_meta JPGs) from Cloudflare R2 via 16-stream rclone!")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    active_machines = [m for m in cfg["machines"] if m.get("ssh_host", "").strip()]
    if not active_machines:
        raise SystemExit("No machines have `ssh_host` configured in cluster_config.json yet!")
    if not args.input and not args.rclone_input and not args.watch_dir:
        raise SystemExit("Provide --input <local_dir_or_zip>, --rclone-input <r2:bucket/raw_dir>, or --watch-dir <inbox_dir>.")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rclone_dest = cfg.get("rclone_dest", "").strip()

    def _run_one_batch(input_src: str, rclone_in: str, skip_done_flag: bool) -> list[dict]:
        r2_direct = bool(rclone_in.strip())
        no_pull = bool(args.no_pull_media or (r2_direct and rclone_dest and not args.pull_full_trio))
        temp_extract = None
        try:
            if r2_direct:
                shots = collect_rclone_shots(rclone_in.strip(), args.movie_prefix)
            else:
                in_path = Path(input_src).resolve()
                if in_path.is_file() and in_path.suffix.lower() == ".zip":
                    temp_extract = tempfile.TemporaryDirectory()
                    with zipfile.ZipFile(in_path, "r") as zf:
                        zf.extractall(temp_extract.name)
                    scan_dir = Path(temp_extract.name)
                else:
                    scan_dir = in_path
                shots = collect_shots(scan_dir, args.movie_prefix, args.mapping_csv)

            if skip_done_flag:
                before_n = len(shots)
                shots = [s for s in shots if not _is_local_trio_verified(out_dir, s["shot_id"])]
                skipped_n = before_n - len(shots)
                if skipped_n > 0:
                    print(f"[--skip-done] Skipped {skipped_n}/{before_n} already-verified local trio(s).", flush=True)
            if not shots:
                print("No pending shots to dispatch.", flush=True)
                return []

            if not r2_direct:
                # Whenever R2 is configured, auto-stage raw clips via 16-stream rclone edge -> 10Gbps pod pull
                r2_in_root = cfg.get("rclone_input_root", "").strip()
                if r2_in_root and RCLONE_CONF.is_file() and len(active_machines) >= 1:
                    batch_tag = f"batch_{int(time.time())}"
                    r2_stage = f"{r2_in_root.rstrip('/')}/{batch_tag}"
                    print(f"Staging {len(shots)} clip(s) ONCE to {r2_stage} via 16-stream rclone (saves {len(active_machines)}x local upload)...")
                    with tempfile.TemporaryDirectory() as stage_td:
                        stage_p = Path(stage_td)
                        for s in shots:
                            fname = f"{s['shot_id']}{s['local_video'].suffix.lower()}"
                            dst_f = stage_p / fname
                            try:
                                dst_f.hardlink_to(s["local_video"])
                            except Exception:
                                import shutil
                                shutil.copy2(s["local_video"], dst_f)
                            s["rclone_source"] = f"{r2_stage}/{fname}"
                            s["ext"] = s["local_video"].suffix.lower()
                        run_local_rclone(["copy", str(stage_p), r2_stage, "--transfers", "16"])
                    r2_direct = True
                    if rclone_dest and not args.pull_full_trio:
                        no_pull = True

            shots_meta = {s["shot_id"]: s for s in shots}
            stream_flag = not bool(args.no_stream_pull)
            print(
                f"Collected {len(shots)} shot(s). Dispatching across {len(active_machines)} hot cloud GPU machine(s) "
                f"(r2_direct={r2_direct}, no_pull_media={no_pull}, stream_pull={stream_flag}, solve_conc={args.solve_concurrency})...",
                flush=True,
            )

            m_cnt = len(active_machines)
            slices = [[] for _ in range(m_cnt)]
            for idx, s in enumerate(shots):
                slices[idx % m_cnt].append(s)

            t0 = time.time()
            all_results = []
            with ThreadPoolExecutor(max_workers=max(1, min(m_cnt, 32))) as pool:
                futs = {
                    pool.submit(
                        run_slice_on_machine,
                        m, slices[i], cfg, out_dir, args.pull_full_trio,
                        args.engine, args.engines, args.claude_model, args.codex_model,
                        args.critic_rounds, args.critic_engine, r2_direct, no_pull, args.license_mode,
                        args.model, args.critic_model, args.concurrency, args.llm_concurrency, args.max_batch_minutes,
                        args.solve_concurrency, args.no_micro_floor_pin, args.enable_auto_polish,
                        args.no_sort_fast_first, stream_flag,
                    ): m["name"]
                    for i, m in enumerate(active_machines)
                }
                for fut in as_completed(futs):
                    mname = futs[fut]
                    try:
                        all_results.extend(fut.result())
                    except Exception as exc:
                        print(f"[{mname}] MACHINE SLICE ERROR (isolated — other machines preserved!): {exc}", flush=True)
                        m_idx = next((i for i, mm in enumerate(active_machines) if mm["name"] == mname), None)
                        if m_idx is not None:
                            for s_item in slices[m_idx]:
                                all_results.append({
                                    "shot_id": s_item["shot_id"],
                                    "machine": mname,
                                    "status": "FAILED",
                                    "error": f"Machine slice error: {exc}",
                                })

            write_batch_csvs(all_results, shots_meta, out_dir, cfg.get("r2_prefix", "raw/batch_v1"))
            if rclone_dest and RCLONE_CONF.is_file():
                for csv_name in ("manifest_v1.csv", "movie_titles_v1.csv"):
                    run_local_rclone(["copyto", str(out_dir / csv_name), f"{rclone_dest.rstrip('/')}/{csv_name}"])
                print(f"  Uploaded manifest_v1.csv & movie_titles_v1.csv -> {rclone_dest}")
            ok_cnt = sum(1 for r in all_results if r.get("status") == "SUCCESS")
            q_cnt = sum(1 for r in all_results if r.get("status") == "QUARANTINED_NEEDS_HUMAN")
            fail_cnt = len(all_results) - ok_cnt - q_cnt
            print(
                f"\n=== BATCH COMPLETE: {ok_cnt} PASS | {q_cnt} QUARANTINED | {fail_cnt} FAILED / {len(shots)} total in {time.time() - t0:.1f}s ===\n"
                f"  Local QA & CSV directory: {out_dir}\n"
                f"  Generated: {out_dir / 'manifest_v1.csv'} & {out_dir / 'movie_titles_v1.csv'}",
                flush=True,
            )
            return all_results
        finally:
            if temp_extract:
                temp_extract.cleanup()

    if args.watch_dir.strip():
        watch_p = Path(args.watch_dir).resolve()
        watch_p.mkdir(parents=True, exist_ok=True)
        state_p = out_dir / ".watch_done.json"
        seen: dict[str, dict] = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}
        idle_since = time.time()
        idle_lim_s = max(0.0, float(args.idle_shutdown_minutes) * 60.0)
        print(
            f"=== V12.15 HOT-POD CONTINUOUS WATCH MODE ===\n"
            f"  Inbox: {watch_p} | Live pods: {len(active_machines)} | "
            f"Auto-shutdown after idle: {args.idle_shutdown_minutes:.1f} min",
            flush=True,
        )
        while True:
            new_files = []
            for fp in sorted(watch_p.iterdir()):
                if not fp.is_file() or fp.suffix.lower() not in VIDEO_EXTS:
                    continue
                sig = f"{fp.name}:{fp.stat().st_size}:{int(fp.stat().st_mtime)}"
                if sig in seen:
                    continue
                # Wait briefly to verify file copy has finished (size stable over 1.5s)
                sz0 = fp.stat().st_size
                time.sleep(1.5)
                if fp.is_file() and fp.stat().st_size == sz0 and sz0 > 10_000:
                    new_files.append((fp, sig))
            if new_files:
                with tempfile.TemporaryDirectory() as drop_td:
                    drop_p = Path(drop_td)
                    for fp, _ in new_files:
                        dst = drop_p / fp.name
                        try:
                            dst.hardlink_to(fp)
                        except Exception:
                            import shutil
                            shutil.copy2(fp, dst)
                    print(f"\n[watch] Detected {len(new_files)} new clip(s) on HOT pod(s) — zero cold boot!", flush=True)
                    batch_res = _run_one_batch(str(drop_p), "", skip_done_flag=args.skip_done)
                for fp, sig in new_files:
                    seen[sig] = {"file": fp.name, "dispatched_at": int(time.time())}
                state_p.write_text(json.dumps(seen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                idle_since = time.time()
            else:
                idle_elapsed = time.time() - idle_since
                if idle_lim_s > 0 and idle_elapsed >= idle_lim_s:
                    print(
                        f"\n[watch] Idle for {idle_elapsed / 60.0:.1f} min (>= {args.idle_shutdown_minutes:.1f}m) "
                        f"-> auto-terminating all RunPod pods to $0.00/hr!",
                        flush=True,
                    )
                    mgr = Path(__file__).resolve().parent / "manage_runpod_pods.py"
                    subprocess.run([sys.executable, str(mgr), "--config", str(args.config), "--down"], check=False)
                    break
                time.sleep(max(3.0, float(args.poll_interval_sec)))
    else:
        _run_one_batch(args.input, args.rclone_input, skip_done_flag=args.skip_done)

        # Optional unattended billing zero-out: backup slots & Terminate ALL cloud GPU pods immediately!
        if args.auto_down:
            print("\n[--auto-down] Backing up slots & terminating ALL RunPod GPU pods to $0.00/hr...", flush=True)
            mgr = Path(__file__).resolve().parent / "manage_runpod_pods.py"
            subprocess.run([sys.executable, str(mgr), "--config", str(args.config), "--down"], check=False)

    # Optional zero-egress-fee 16-stream R2 pull + local SHA-256 verification (runs AFTER GPUs are shut down!)
    if args.pull_r2_mode != "none" and rclone_dest and RCLONE_CONF.is_file():
        print(f"\n[--pull-r2-mode {args.pull_r2_mode}] Pulling verified deliveries from {rclone_dest} -> {out_dir}...", flush=True)
        puller = Path(__file__).resolve().parent / "pull_r2_deliveries.py"
        subprocess.run(
            [sys.executable, str(puller), "--config", str(args.config), "--mode", args.pull_r2_mode, "--out-dir", str(out_dir)],
            check=True,
        )


if __name__ == "__main__":
    main()
