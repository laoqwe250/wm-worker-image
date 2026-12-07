"""
pull_r2_deliveries.py
Zero-Egress-Fee 16-Stream Local Puller & SHA-256 Verifier for Cloudflare R2 White-Model Deliveries.

Pulls completed deliveries streamed from cloud RTX 4090 / PRO 4500 pods (`r2:wm-deliveries/wm_v11`)
down to your local Windows PC with breakpoint resume and strict local SHA-256 verification!

Usage:
  # List all completed & quarantined clips currently in R2
  python pull_r2_deliveries.py --list

  # Pull EVERYTHING (full V1.1 3-file trios + quarantine + CSVs) and verify every ZIP SHA-256!
  python pull_r2_deliveries.py --out-dir D:\\white_model_deliveries

  # Fast preview pull: ONLY comparison.mp4 + quarantine + CSVs (skip heavy .zip)
  python pull_r2_deliveries.py --mode comparisons --out-dir D:\\white_model_qa

  # Pull ONLY quarantined clips needing human review
  python pull_r2_deliveries.py --mode quarantine --out-dir D:\\white_model_quarantine
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


CLUSTER_ROOT = Path(__file__).resolve().parent.parent
RCLONE_EXE = CLUSTER_ROOT / "tools" / "rclone" / "rclone.exe"
RCLONE_CONF = CLUSTER_ROOT / "rclone.conf"
DEFAULT_CONFIG = CLUSTER_ROOT / "cluster_config.json"


def rclone_bin() -> str:
    return str(RCLONE_EXE) if RCLONE_EXE.is_file() else "rclone"


def direct_env() -> dict:
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    return env


def run_rclone(args_list: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    cmd = [rclone_bin()]
    if RCLONE_CONF.is_file():
        cmd += ["--config", str(RCLONE_CONF)]
    cmd += args_list
    return subprocess.run(
        cmd,
        check=True,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=direct_env(),
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_downloaded_trios(out_dir: Path) -> dict:
    """Verify every downloaded *.zip.sha256 in data/ & repair/ matches its ZIP byte-for-byte."""
    checked = 0
    failed = []
    missing_comp = []
    for sha_fp in sorted(out_dir.rglob("*.zip.sha256")):
        raw = sha_fp.read_text(encoding="utf-8").strip()
        parts = raw.split("  ")
        if len(parts) != 2:
            failed.append({"file": str(sha_fp), "reason": f"Invalid two-space sha256 format: {raw!r}"})
            continue
        exp_hash, zip_name = parts[0].strip().lower(), parts[1].strip()
        zip_fp = sha_fp.parent / zip_name
        if not zip_fp.is_file():
            failed.append({"file": str(zip_fp), "reason": "Referenced ZIP missing on disk"})
            continue
        actual_hash = sha256_file(zip_fp)
        checked += 1
        if actual_hash != exp_hash:
            failed.append({"file": str(zip_fp), "reason": f"SHA256 mismatch: got {actual_hash}, expected {exp_hash}"})
        if not (sha_fp.parent / "comparison.mp4").is_file():
            missing_comp.append(str(sha_fp.parent))
    return {"verified_zips": checked, "failed": failed, "missing_comparison_dirs": missing_comp}


def list_remote(r2_root: str) -> dict:
    try:
        res = run_rclone(["lsjson", "--files-only", "-R", r2_root], capture=True)
        items = json.loads(res.stdout or "[]")
    except subprocess.CalledProcessError:
        items = []

    data_shots = set()
    quarantine_shots = set()
    csvs = []
    total_bytes = 0
    for it in items:
        p = it.get("Path", "")
        sz = int(it.get("Size", 0) or 0)
        if p.startswith("raw_inputs/"):
            continue
        total_bytes += sz
        parts = p.split("/")
        if len(parts) >= 2 and parts[0] == "data":
            data_shots.add(parts[1])
        elif len(parts) >= 2 and parts[0] == "quarantine":
            quarantine_shots.add(parts[1])
        elif p.endswith(".csv"):
            csvs.append(p)

    summary = {
        "r2_root": r2_root,
        "completed_shots_count": len(data_shots),
        "completed_shots": sorted(data_shots),
        "quarantined_shots_count": len(quarantine_shots),
        "quarantined_shots": sorted(quarantine_shots),
        "csv_files": sorted(csvs),
        "total_delivery_mb": round(total_bytes / 1e6, 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description="Pull & verify completed white-model deliveries from Cloudflare R2")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to cluster_config.json")
    ap.add_argument("--remote", default="", help="Optional explicit rclone remote root (default: cluster_config rclone_dest)")
    ap.add_argument("--out-dir", default=str(CLUSTER_ROOT / "batch_deliveries" / "r2_synced"), help="Local destination folder")
    ap.add_argument("--mode", choices=["full", "comparisons", "quarantine", "qa_meta"], default="full", help="What to pull from R2 (qa_meta = tiny JPG sheets + critic JSONs for 3,000+ clip HTML dashboard!)")
    ap.add_argument("--transfers", type=int, default=16, help="Parallel download streams (default 16)")
    ap.add_argument("--list", action="store_true", help="Only list finished & quarantined clips currently in R2")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    r2_root = (args.remote or cfg.get("rclone_dest", "")).strip().rstrip("/")
    if not r2_root:
        raise SystemExit("ERROR: `rclone_dest` is empty in cluster_config.json and --remote was not passed.")

    if args.list:
        list_remote(r2_root)
        return

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tx = str(max(1, min(32, int(args.transfers))))

    print(f"Pulling from {r2_root} -> {out_dir} (mode={args.mode}, transfers={tx})...", flush=True)
    common = ["--transfers", tx, "--checkers", "16", "--retries", "5", "--low-level-retries", "10", "--stats-one-line", "-v"]

    if args.mode == "quarantine":
        run_rclone(["copy", f"{r2_root}/quarantine", str(out_dir / "quarantine")] + common)
    elif args.mode == "qa_meta":
        run_rclone(["copy", f"{r2_root}/qa_meta", str(out_dir / "qa_meta")] + common)
        run_rclone(["copy", f"{r2_root}/quarantine", str(out_dir / "quarantine"), "--include", "*.jpg", "--include", "*.json"] + common)
        for csv_n in ("manifest_v1.csv", "movie_titles_v1.csv"):
            subprocess.run(
                [rclone_bin()] + (["--config", str(RCLONE_CONF)] if RCLONE_CONF.is_file() else [])
                + ["copyto", f"{r2_root}/{csv_n}", str(out_dir / csv_n)],
                check=False, env=direct_env(),
            )
        print(f"R2_QA_META_PULL_OK -> {out_dir / 'qa_meta'}")
        return
    elif args.mode == "comparisons":
        run_rclone(
            [
                "copy", r2_root, str(out_dir),
                "--exclude", "raw_inputs/**",
                "--exclude", "*.zip",
                "--exclude", "*.sha256",
            ]
            + common
        )
    else:  # full
        run_rclone(
            [
                "copy", r2_root, str(out_dir),
                "--exclude", "raw_inputs/**",
            ]
            + common
        )

    ver = verify_downloaded_trios(out_dir)
    print("\n=== LOCAL R2 PULL & SHA-256 VERIFICATION SUMMARY ===")
    print(json.dumps({"out_dir": str(out_dir), "mode": args.mode, **ver}, ensure_ascii=False, indent=2))
    if ver["failed"] or ver["missing_comparison_dirs"]:
        print("R2_PULL_VERIFY_FAILED", file=sys.stderr)
        sys.exit(2)
    print("R2_PULL_AND_VERIFY_OK")


if __name__ == "__main__":
    main()
