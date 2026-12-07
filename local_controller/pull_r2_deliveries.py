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
import time

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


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


def _is_trio_ok(v1_dir: Path, zip_name: str) -> bool:
    zp = v1_dir / zip_name
    sp = v1_dir / f"{zip_name}.sha256"
    cp = v1_dir / "comparison.mp4"
    if not (zp.is_file() and sp.is_file() and cp.is_file()):
        return False
    try:
        raw = sp.read_text(encoding="utf-8").strip()
        exp, fn = raw.split("  ", 1)
        return fn.strip() == zip_name and sha256_file(zp) == exp.strip().lower()
    except Exception:
        return False


def watch_and_pull_per_shot(
    r2_root: str,
    out_dir: Path,
    interval_sec: float = 15.0,
    public_base_url: str = "",
    publish_index: bool = False,
    expires_hours: float = 168.0,
    once: bool = False,
    baidu_dir: str = "",
    baidu_share: bool = False,
    baidu_share_period: int = 7,
    baidu_share_pwd: str = "",
    baidu_parallel: int = 4,
    baidu_delete_local: bool = False,
) -> int:
    """Continuously poll Cloudflare R2, download+verify EACH newly finished V1.1 trio one by one,
    and optionally upload DIRECT (no proxy!) straight to Baidu Netdisk via BaiduPCS-Go!"""
    from r2_delivery_links import MAX_PRESIGN_SEC, build_shot_links, list_r2_completed_trios, write_delivery_link_files

    out_dir.mkdir(parents=True, exist_ok=True)
    ttl = max(60, min(MAX_PRESIGN_SEC, int(round(float(expires_hours) * 3600.0))))
    verified_seen: set[str] = set()
    baidu_dir = (baidu_dir or "").strip()
    baidu_norm = ""
    if baidu_dir:
        from baidu_pan_uploader import _normalize_remote_dir, check_login, upload_shot_trio
        baidu_norm = _normalize_remote_dir(baidu_dir)
        bst = check_login()
        if not bst.get("logged_in"):
            print("[baidu-direct] WARN: 百度网盘尚未登录！请先双击「一键登录百度网盘(BaiduPCS-Go).bat」（当前先照常拉回本机）。", flush=True)

    print(f"=== R2 逐条实时监听接收已启动 (每 {interval_sec:.0f}s 扫描一次，按 Ctrl+C 停止) ===", flush=True)
    print(f"  云端来源: {r2_root}", flush=True)
    print(f"  本机接收: {out_dir}", flush=True)
    if baidu_dir:
        print(f"  百度直传: {baidu_norm} (不走代理 | 并发={baidu_parallel} | 单条分享={'开' if baidu_share else '关'} | 传完删本地={'开' if baidu_delete_local else '关'})", flush=True)
    pulled_total = 0
    try:
        while True:
            trios = list_r2_completed_trios(r2_root, RCLONE_CONF)
            changed = False
            for g in trios:
                sid = g["shot_id"]
                zn = g["zip_name"]
                if sid in verified_seen:
                    continue
                v1 = out_dir / "data" / sid / "v1"
                v1.mkdir(parents=True, exist_ok=True)
                receipt = v1 / ".baidu_uploaded.json"
                already_baidu = False
                if baidu_dir and receipt.is_file():
                    try:
                        rd = json.loads(receipt.read_text(encoding="utf-8"))
                        already_baidu = bool(rd.get("ok") and rd.get("remote_root") == baidu_norm)
                    except Exception:
                        already_baidu = False
                # If already uploaded to Baidu and local file was intentionally purged, do NOT re-download!
                if already_baidu and baidu_delete_local:
                    verified_seen.add(sid)
                    continue
                have_local = _is_trio_ok(v1, zn)
                if not have_local:
                    print(f"[watch] 发现新成品 '{sid}' ({g['zip_bytes']/1e6:.1f} MB) -> 立即拉回并校验 SHA-256...", flush=True)
                    src = f"{r2_root}/data/{sid}/v1"
                    ok = True
                    for fn in (zn, "comparison.mp4", f"{zn}.sha256"):
                        try:
                            run_rclone(["copyto", f"{src}/{fn}", str(v1 / fn), "--retries", "5", "--low-level-retries", "10"])
                        except Exception as exc:
                            print(f"[watch] WARN: 拉取 {sid}/{fn} 失败（下轮重试）: {exc}", flush=True)
                            ok = False
                            break
                    if ok and _is_trio_ok(v1, zn):
                        have_local = True
                        pulled_total += 1
                        changed = True
                        print(f"[watch] ✓ '{sid}' 已落盘且 SHA-256 通过 -> {v1}", flush=True)
                    elif ok:
                        print(f"[watch] WARN: '{sid}' SHA-256 校验未通过，下轮自动重拉。", flush=True)
                        continue
                    else:
                        continue

                if baidu_dir and (not already_baidu):
                    from baidu_pan_uploader import upload_shot_trio
                    bres = upload_shot_trio(
                        v1, sid, remote_root=baidu_dir, zip_name=zn,
                        parallel=baidu_parallel, create_share=baidu_share,
                        share_period_days=baidu_share_period, share_pwd=baidu_share_pwd,
                        delete_local_after=baidu_delete_local, out_dir_for_links=out_dir,
                    )
                    if bres.get("ok"):
                        changed = True
                        sh_s = f" | 分享: {bres['share_url']}" if bres.get("share_url") else ""
                        print(f"[baidu-direct] ✓ '{sid}' 已直连上传百度网盘 ({bres['elapsed_sec']}s){sh_s}", flush=True)
                        verified_seen.add(sid)
                    else:
                        print(f"[baidu-direct] WARN: '{sid}' 上传失败（下轮重试）: {bres.get('error')}", flush=True)
                else:
                    verified_seen.add(sid)

            if changed or (once and trios) or (trios and not (out_dir / "delivery_portal.html").is_file()):
                link_items = []
                for g in trios:
                    sid = g["shot_id"]
                    zn = g["zip_name"]
                    sha_hex = ""
                    sp = out_dir / "data" / sid / "v1" / f"{zn}.sha256"
                    if sp.is_file():
                        try:
                            sha_hex = sp.read_text(encoding="utf-8", errors="ignore").strip().split()[0]
                        except Exception:
                            pass
                    link_items.append(build_shot_links(
                        sid, r2_root, RCLONE_CONF, public_base_url, expires_sec=ttl,
                        zip_name=zn, zip_bytes=g["zip_bytes"], zip_sha256=sha_hex,
                        comparison_bytes=g["comparison_bytes"], finished_at=g["mod_ts"],
                    ))
                info = write_delivery_link_files(
                    out_dir, link_items, rclone_dest=r2_root,
                    publish_r2_index=publish_index, rclone_conf=RCLONE_CONF,
                    public_base_url=public_base_url, expires_sec=ttl,
                )
                print(f"[watch] 已更新下载链接与接收页 ({info['count']} 条) -> {info['html']}", flush=True)
            if once:
                break
            time.sleep(max(3.0, float(interval_sec)))
    except KeyboardInterrupt:
        print(f"\n[watch] 已停止监听（本次新接收 {pulled_total} 条）。", flush=True)
    return pulled_total


def main():
    ap = argparse.ArgumentParser(description="Pull & verify completed white-model deliveries from Cloudflare R2")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to cluster_config.json")
    ap.add_argument("--remote", default="", help="Optional explicit rclone remote root (default: cluster_config rclone_dest)")
    ap.add_argument("--out-dir", default=str(CLUSTER_ROOT / "batch_deliveries" / "r2_synced"), help="Local destination folder")
    ap.add_argument("--mode", choices=["full", "comparisons", "quarantine", "qa_meta"], default="full", help="What to pull from R2 (qa_meta = tiny JPG sheets + critic JSONs for 3,000+ clip HTML dashboard!)")
    ap.add_argument("--transfers", type=int, default=16, help="Parallel download streams (default 16)")
    ap.add_argument("--list", action="store_true", help="Only list finished & quarantined clips currently in R2")
    ap.add_argument("--watch", action="store_true", help="Continuously watch R2 & pull+verify EACH finished shot one by one as soon as it uploads!")
    ap.add_argument("--interval", type=float, default=15.0, help="Polling interval in seconds for --watch mode (default 15)")
    ap.add_argument("--publish-index", action="store_true", help="In --watch mode: also update single-link live_index/index.html on R2")
    ap.add_argument("--baidu-dir", default="", help="In --watch mode: auto-upload each verified trio DIRECT (0 proxy!) to this Baidu Netdisk folder")
    ap.add_argument("--baidu-share", action="store_true", help="In --watch mode: auto-generate Baidu share link for each shot")
    ap.add_argument("--baidu-share-period", type=int, default=7, help="Baidu share link validity days (0=permanent, 1/7/30)")
    ap.add_argument("--baidu-share-pwd", default="", help="Optional 4-char Baidu extraction code")
    ap.add_argument("--baidu-parallel", type=int, default=4, help="Upload threads per file for BaiduPCS-Go (default 4)")
    ap.add_argument("--baidu-delete-local", action="store_true", help="Delete local .zip & comparison.mp4 AFTER 3/3 remote Baidu byte-size check")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    r2_root = (args.remote or cfg.get("rclone_dest", "")).strip().rstrip("/")
    if not r2_root:
        raise SystemExit("ERROR: `rclone_dest` is empty in cluster_config.json and --remote was not passed.")

    if args.list:
        list_remote(r2_root)
        return

    out_dir = Path(args.out_dir).resolve()
    if args.watch:
        watch_and_pull_per_shot(
            r2_root, out_dir, interval_sec=args.interval,
            public_base_url=(cfg.get("r2_public_base_url") or "").strip().rstrip("/"),
            publish_index=bool(args.publish_index),
            baidu_dir=(args.baidu_dir or cfg.get("baidu_remote_dir") or "").strip(),
            baidu_share=bool(args.baidu_share or cfg.get("baidu_share", False)),
            baidu_share_period=args.baidu_share_period,
            baidu_share_pwd=(args.baidu_share_pwd or cfg.get("baidu_share_pwd") or "").strip(),
            baidu_parallel=args.baidu_parallel,
            baidu_delete_local=bool(args.baidu_delete_local or cfg.get("baidu_delete_local", False)),
        )
        return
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
