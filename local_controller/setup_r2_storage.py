"""
setup_r2_storage.py
One-Command Cloud Object Storage (Cloudflare R2 / AWS S3 / Aliyun OSS) & rclone Setup + Live Smoke Test.

Eliminates local Windows bandwidth bottlenecks when running 10..150 cloud 4090 pods:
  - Writes clean `white-model-cloud-cluster/rclone.conf` (gitignored, auto-pushed to every cloud pod!)
  - Updates `cluster_config.json` with `rclone_remote`, `rclone_dest`, `rclone_input_root`, `r2_prefix`
  - Runs a live write + read + delete verification check against your bucket via portable `tools/rclone/rclone.exe`!

Examples:
  # Cloudflare R2 (recommended: $0 egress fee!)
  python setup_r2_storage.py --provider r2 --account-id <CF_ACCOUNT_ID> --access-key <KEY> --secret-key <SECRET> --bucket wm-deliveries --prefix raw/batch_v1

  # Generic S3 / Aliyun OSS / MinIO
  python setup_r2_storage.py --provider s3 --endpoint https://oss-us-west-1.aliyuncs.com --access-key <KEY> --secret-key <SECRET> --bucket wm-deliveries
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time


CLUSTER_ROOT = Path(__file__).resolve().parent.parent
RCLONE_EXE = CLUSTER_ROOT / "tools" / "rclone" / "rclone.exe"
RCLONE_CONF = CLUSTER_ROOT / "rclone.conf"


def find_rclone() -> str:
    if RCLONE_EXE.is_file():
        return str(RCLONE_EXE)
    return "rclone"


def main():
    ap = argparse.ArgumentParser(description="Configure Cloudflare R2 / S3 / OSS direct high-speed storage for 4090 fleet")
    ap.add_argument("--config", default=str(CLUSTER_ROOT / "cluster_config.json"))
    ap.add_argument("--provider", choices=["r2", "s3", "oss"], default="r2")
    ap.add_argument("--remote-name", default="r2")
    ap.add_argument("--account-id", default="", help="Cloudflare Account ID (for --provider r2)")
    ap.add_argument("--endpoint", default="", help="Explicit S3/OSS endpoint URL (optional for r2 if --account-id given)")
    ap.add_argument("--access-key", required=True)
    ap.add_argument("--secret-key", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="wm_v11", help="Root key prefix inside bucket")
    ap.add_argument("--region", default="auto")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    endpoint = args.endpoint.strip()
    if args.provider == "r2":
        if not endpoint:
            if not args.account_id.strip():
                raise SystemExit("For --provider r2, provide --account-id or --endpoint.")
            endpoint = f"https://{args.account_id.strip()}.r2.cloudflarestorage.com"
        s3_provider = "Cloudflare"
    elif args.provider == "oss":
        if not endpoint:
            raise SystemExit("For --provider oss, --endpoint is required.")
        s3_provider = "Alibaba"
    else:
        s3_provider = "Other" if endpoint else "AWS"

    conf_text = (
        f"[{args.remote_name}]\n"
        f"type = s3\n"
        f"provider = {s3_provider}\n"
        f"access_key_id = {args.access_key.strip()}\n"
        f"secret_access_key = {args.secret_key.strip()}\n"
        f"region = {args.region.strip()}\n"
    )
    if endpoint:
        conf_text += f"endpoint = {endpoint}\n"
    if args.provider == "r2":
        conf_text += "no_check_bucket = true\n"
    conf_text += "acl = private\n"

    RCLONE_CONF.write_text(conf_text, encoding="utf-8", newline="\n")
    print(f"Wrote {RCLONE_CONF} (LF normalized, gitignored).")

    prefix = args.prefix.strip("/")
    rclone_dest = f"{args.remote_name}:{args.bucket.strip()}/{prefix}"
    rclone_in = f"{args.remote_name}:{args.bucket.strip()}/{prefix}/raw_inputs"

    if not args.skip_test:
        rc_bin = find_rclone()
        probe_name = f"_wm_probe_{int(time.time())}.txt"
        remote_probe = f"{rclone_dest}/_health/{probe_name}"
        with tempfile.TemporaryDirectory() as td:
            local_up = Path(td) / probe_name
            local_dn = Path(td) / "down.txt"
            payload = f"WM_CLUSTER_R2_OK_{int(time.time())}\n"
            local_up.write_text(payload, encoding="utf-8")

            print(f"Running live upload/download/delete smoke test -> {remote_probe} ...")
            subprocess.run([rc_bin, "--config", str(RCLONE_CONF), "copyto", str(local_up), remote_probe], check=True)
            subprocess.run([rc_bin, "--config", str(RCLONE_CONF), "copyto", remote_probe, str(local_dn)], check=True)
            assert local_dn.read_text(encoding="utf-8") == payload, "Downloaded probe content mismatch!"
            subprocess.run([rc_bin, "--config", str(RCLONE_CONF), "deletefile", remote_probe], check=True)
        print("LIVE_R2_SMOKE_TEST_OK!")

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["rclone_remote"] = args.remote_name
    cfg["rclone_dest"] = rclone_dest
    cfg["rclone_input_root"] = rclone_in
    cfg["r2_prefix"] = prefix
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {cfg_path}: rclone_dest={rclone_dest} | rclone_input_root={rclone_in}")
    print("SETUP_R2_STORAGE_OK")


if __name__ == "__main__":
    main()
