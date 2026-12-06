"""
upload_private_v12_models.py
Safely validates and uploads your personally downloaded gated SMPL / SMPL-X & GVHMR checkpoints
to your PRIVATE Cloudflare R2 bucket (`r2:wm-deliveries/private_models/gvhmr`).

Supports BOTH:
  - Already-structured folder (`body_models/smpl/`, `body_models/smplx/`, `gvhmr/`, `hmr2/`, `vitpose/`, `dpvo/`, `yolo/`)
  - Flat download folder (automatically routes recognized filenames into the exact canonical GVHMR tree!)

NEVER commits or bakes these files into Git or public Docker images!

Usage:
  python upload_private_v12_models.py --src "D:\\Downloads\\gvhmr_models" [--dry-run] [--strict]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

CLUSTER_ROOT = Path(__file__).resolve().parent.parent
RCLONE_EXE = CLUSTER_ROOT / "tools" / "rclone" / "rclone.exe"
RCLONE_CONF = CLUSTER_ROOT / "rclone.conf"
CFG_PATH = CLUSTER_ROOT / "cluster_config.json"

# Canonical relative destination path under private_models/gvhmr/
CANONICAL_FILES: dict[str, tuple[str, bool]] = {
    # filename -> (target_rel_dir, is_required)
    "SMPL_NEUTRAL.pkl": ("body_models/smpl", True),
    "SMPL_MALE.pkl": ("body_models/smpl", False),
    "SMPL_FEMALE.pkl": ("body_models/smpl", False),
    "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl": ("body_models/smpl/SMPL_NEUTRAL.pkl", False),
    "basicmodel_m_lbs_10_207_0_v1.1.0.pkl": ("body_models/smpl/SMPL_MALE.pkl", False),
    "basicmodel_f_lbs_10_207_0_v1.1.0.pkl": ("body_models/smpl/SMPL_FEMALE.pkl", False),
    "SMPLX_NEUTRAL.npz": ("body_models/smplx", True),
    "SMPLX_NEUTRAL.pkl": ("body_models/smplx", False),
    "SMPLX_MALE.npz": ("body_models/smplx", False),
    "SMPLX_FEMALE.npz": ("body_models/smplx", False),
    "gvhmr_siga24_release.ckpt": ("gvhmr", True),
    "epoch=10-step=25000.ckpt": ("hmr2", True),
    "vitpose-h-multi-coco.pth": ("vitpose", True),
    "dpvo.pth": ("dpvo", False),
    "yolov8x.pt": ("yolo", False),
}


def default_remote_prefix() -> str:
    bucket = "wm-deliveries"
    remote = "r2"
    if CFG_PATH.is_file():
        cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        remote = cfg.get("rclone_remote") or "r2"
        dest = str(cfg.get("rclone_dest") or "")
        if ":" in dest:
            after = dest.split(":", 1)[1].strip("/")
            if after:
                bucket = after.split("/", 1)[0]
    return f"{remote}:{bucket}/private_models/gvhmr"


def discover_files(src_dir: Path, extract_root: Path | None = None) -> list[tuple[Path, str]]:
    """Map discovered checkpoint files (and canonical files inside SMPL/SMPL-X .zip archives) in `src_dir`."""
    found: dict[str, Path] = {}

    def _register(local_path: Path, base_name: str):
        spec = CANONICAL_FILES.get(base_name)
        if spec is None:
            return
        rel_target, _ = spec
        if rel_target.endswith((".pkl", ".npz", ".ckpt", ".pth", ".pt")):
            dst_rel = rel_target
        else:
            dst_rel = f"{rel_target}/{base_name}"
        if dst_rel not in found or base_name.startswith(("SMPL_", "SMPLX_")):
            found[dst_rel] = local_path

    # 1. Direct files inside src_dir (recursive)
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        _register(p, p.name)

    # 2. Official SMPL / SMPL-X .zip archives (e.g. SMPL_python_v.1.1.0.zip, models_smplx_v1_1.zip)
    if extract_root is not None:
        for zp in sorted(src_dir.glob("*.zip")):
            zl = zp.name.lower()
            if "smpl" not in zl and "gvhmr" not in zl:
                continue
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir() or info.file_size == 0:
                            continue
                        bname = Path(info.filename).name
                        if bname not in CANONICAL_FILES:
                            continue
                        out_fp = extract_root / bname
                        if not out_fp.is_file():
                            out_fp.parent.mkdir(parents=True, exist_ok=True)
                            with zf.open(info, "r") as src_f, open(out_fp, "wb") as dst_f:
                                while True:
                                    chunk = src_f.read(4 * 1024 * 1024)
                                    if not chunk:
                                        break
                                    dst_f.write(chunk)
                        _register(out_fp, bname)
            except zipfile.BadZipFile:
                print(f"[upload_v12] WARN: Skipping incomplete/invalid zip: {zp.name}")

    return sorted(((v, k) for k, v in found.items()), key=lambda x: x[1])


def check_missing(mapped: list[tuple[Path, str]]) -> list[str]:
    rels = {dst for _, dst in mapped}
    missing = []
    if not any(r.startswith("body_models/smpl/SMPL_") and r.endswith(".pkl") for r in rels):
        missing.append("body_models/smpl/SMPL_NEUTRAL.pkl  (register free: https://smpl.is.tue.mpg.de/)")
    if not any(r.startswith("body_models/smplx/SMPLX_") for r in rels):
        missing.append("body_models/smplx/SMPLX_NEUTRAL.npz  (register free: https://smpl-x.is.tue.mpg.de/)")
    for req_rel in (
        "gvhmr/gvhmr_siga24_release.ckpt",
        "hmr2/epoch=10-step=25000.ckpt",
        "vitpose/vitpose-h-multi-coco.pth",
    ):
        if req_rel not in rels:
            missing.append(f"{req_rel}  (GVHMR Google Drive / HuggingFace checkpoints)")
    return missing


def rclone_bin() -> str:
    return str(RCLONE_EXE) if RCLONE_EXE.is_file() else "rclone"


def main():
    ap = argparse.ArgumentParser(description="Upload private SMPL/SMPL-X + GVHMR weights to private Cloudflare R2")
    ap.add_argument("--src", required=True, help="Local directory containing downloaded SMPL/SMPL-X & GVHMR checkpoints")
    ap.add_argument("--remote", default="", help="Override R2 remote prefix (default: r2:<bucket>/private_models/gvhmr)")
    ap.add_argument("--dry-run", action="store_true", help="Inspect & validate files without uploading")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any required checkpoint is missing")
    ap.add_argument("--neutral-only", action="store_true", help="Only upload NEUTRAL SMPL/SMPL-X body models (GVHMR default; saves bandwidth)")
    args = ap.parse_args()

    src_dir = Path(args.src).expanduser().resolve()
    if not src_dir.is_dir():
        print(f"ERROR: Source directory does not exist: {src_dir}", file=sys.stderr)
        sys.exit(2)
    if not args.dry_run and not RCLONE_CONF.is_file():
        print(f"ERROR: Missing rclone config at {RCLONE_CONF}", file=sys.stderr)
        sys.exit(2)

    remote = (args.remote or default_remote_prefix()).rstrip("/")
    with tempfile.TemporaryDirectory(prefix="wm_v12_zip_") as tmp_extract:
        mapped = discover_files(src_dir, extract_root=Path(tmp_extract))
        if args.neutral_only:
            mapped = [(p, r) for p, r in mapped if not any(g in r for g in ("_MALE.", "_FEMALE."))]
        missing = check_missing(mapped)

        total_mb = sum(p.stat().st_size for p, _ in mapped) / (1024 * 1024)
        print(f"[upload_v12] Source: {src_dir}")
        print(f"[upload_v12] Target (PRIVATE R2): {remote}")
        print(f"[upload_v12] Discovered {len(mapped)} canonical file(s) ({total_mb:.1f} MB):")
        for lp, rel in mapped:
            mb = lp.stat().st_size / (1024 * 1024)
            print(f"  + {rel:<46} ({mb:7.1f} MB)  <- {lp.name}")

        if missing:
            print("\n[upload_v12] MISSING REQUIRED CHECKPOINTS (if only uploading SMPL/SMPL-X because GVHMR is already on R2, omit --strict):")
            for m in missing:
                print(f"  - {m}")
            if args.strict:
                sys.exit(1)

        if not mapped:
            print("ERROR: No recognized SMPL/SMPL-X/GVHMR files (or .zip archives) found in source folder.", file=sys.stderr)
            sys.exit(1)

        if args.dry_run:
            print("\nDRY_RUN_OK (no files uploaded).")
            return

        rc_bin = rclone_bin()
        for lp, rel in mapped:
            dst = f"{remote}/{rel}"
            print(f"[upload_v12] Uploading -> {dst} ...", flush=True)
            cmd = [rc_bin, "--config", str(RCLONE_CONF), "copyto", str(lp), dst, "--progress"]
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0:
                print(f"ERROR: rclone copyto failed for {rel} (exit {res.returncode})", file=sys.stderr)
                sys.exit(res.returncode)

        print("\n[upload_v12] Verifying private R2 listing:")
        ver = subprocess.run([rc_bin, "--config", str(RCLONE_CONF), "ls", remote], capture_output=True, text=True, check=False)
        r2_out = ver.stdout.strip()
        print(r2_out)
        # Check completeness against LIVE R2 bucket (not only local folder!)
        r2_paths = {ln.split(None, 1)[1].strip() for ln in r2_out.splitlines() if len(ln.split(None, 1)) == 2}
        r2_missing = check_missing([(Path(p), p) for p in r2_paths])
        if r2_missing:
            print("UPLOAD_PARTIAL_OK | Still missing on private R2:")
            for rm in r2_missing:
                print(f"  - {rm}")
        else:
            print("UPLOAD_PRIVATE_V12_MODELS_OK (all required SMPL/SMPL-X + GVHMR checkpoints verified on private R2!).")


if __name__ == "__main__":
    main()
