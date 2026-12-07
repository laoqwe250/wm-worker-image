#!/usr/bin/env bash
# ==============================================================================
# pull_private_v12_models.sh — Pull private gated SMPL/SMPL-X + GVHMR weights
# from the user's PRIVATE Cloudflare R2 bucket onto a live RTX 4090 pod.
# Never bakes gated weights into public Docker images!
#
# Usage:
#   bash /opt/wm_cluster/cloud_scripts/pull_private_v12_models.sh \
#       [--remote r2:wm-deliveries/private_models/gvhmr] \
#       [--dest /workspace/wm_cluster/private_models/gvhmr] \
#       [--strict]
# ==============================================================================
set -euo pipefail

# Never route multi-GB private R2 / HuggingFace datacenter model pulls through metered Static ISP proxies!
if [[ "${WM_KEEP_PROXY:-0}" != "1" ]]; then
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
fi

REMOTE="${WM_R2_GVHMR_PREFIX:-r2:wm-deliveries/private_models/gvhmr}"
# Auto-prefer fast local container NVMe (/data/models_nvme, >=18GB free) over slow RunPod MooseFS network /workspace!
# Even when Dockerfile ENV sets default WM_GVHMR_MODELS=/workspace/..., upgrade to NVMe unless WM_FORCE_WORKSPACE_MODELS=1.
DATA_AVAIL_KB="$(df -Pk /data 2>/dev/null | awk 'NR==2{print $4}' || echo 0)"
if [[ -n "${WM_GVHMR_MODELS:-}" && ( "${WM_FORCE_WORKSPACE_MODELS:-0}" == "1" || "${WM_GVHMR_MODELS}" != "/workspace/wm_cluster/private_models/gvhmr" ) ]]; then
  DEST="$WM_GVHMR_MODELS"
elif [[ -d /data && "${DATA_AVAIL_KB:-0}" -ge 18874368 ]]; then
  DEST="/data/models_nvme/gvhmr"
else
  DEST="${WM_GVHMR_MODELS:-/workspace/wm_cluster/private_models/gvhmr}"
fi
VGGT_REMOTE="${WM_R2_VGGT_PREFIX:-r2:wm-deliveries/private_models/vggt}"
VGGT_DEST="${WM_VGGT_MODELS:-$(dirname "$DEST")/vggt}"
GVHMR_DIR="${WM_GVHMR_DIR:-/opt/GVHMR}"
RCLONE_CONF="${RCLONE_CONFIG:-/root/.config/rclone/rclone.conf}"
STRICT=0
SKIP_VGGT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remote) REMOTE="$2"; shift 2 ;;
    --dest) DEST="$2"; VGGT_DEST="$(dirname "$2")/vggt"; shift 2 ;;
    --gvhmr-dir) GVHMR_DIR="$2"; shift 2 ;;
    --strict) STRICT=1; shift ;;
    --skip-vggt) SKIP_VGGT=1; shift ;;
    *) echo "[v12_models] Unknown argument: $1" >&2; exit 2 ;;
  esac
done

fail_or_skip() {
  local msg="$1"
  echo "[v12_models] $msg"
  if [[ "$STRICT" -eq 1 ]]; then
    exit 1
  fi
  echo "V12_PRIVATE_MODELS_PENDING (falling back cleanly to RTMW3D-X + MoGe-2 + Re-ID in --mocap-backend auto)"
  exit 0
}

if ! command -v rclone >/dev/null 2>&1; then
  fail_or_skip "rclone not installed yet."
fi
if [[ ! -s "$RCLONE_CONF" ]]; then
  fail_or_skip "Missing $RCLONE_CONF — cannot access private R2 bucket."
fi

# V12.15 Fast Network Volume Cache:
# If a RunPod Network Volume is mounted at /workspace and already caches verified checkpoints,
# seed fast local NVMe (/data/models_nvme) locally instead of re-downloading GBs from R2 on every boot!
VOL_GVHMR="/workspace/wm_cluster/private_models/gvhmr"
VOL_VGGT="/workspace/wm_cluster/private_models/vggt"
CACHE_TO_VOL="${WM_CACHE_MODELS_TO_VOLUME:-0}"
if [[ "$DEST" != "$VOL_GVHMR" && -s "$VOL_GVHMR/gvhmr/gvhmr_siga24_release.ckpt" && -s "$VOL_GVHMR/hmr2/epoch=10-step=25000.ckpt" && -s "$VOL_GVHMR/vitpose/vitpose-h-multi-coco.pth" ]] && compgen -G "$VOL_GVHMR/body_models/smpl/SMPL_*.pkl" >/dev/null 2>&1; then
  mkdir -p "$DEST"
  echo "[v12_models] Network Volume cache HIT at $VOL_GVHMR -> seeding fast NVMe $DEST..."
  cp -au "$VOL_GVHMR/." "$DEST/" 2>/dev/null || rsync -a "$VOL_GVHMR/" "$DEST/"
  if [[ "$SKIP_VGGT" -eq 0 && -d "$VOL_VGGT" && -n "$(ls -A "$VOL_VGGT" 2>/dev/null)" && "$VGGT_DEST" != "$VOL_VGGT" ]]; then
    mkdir -p "$VGGT_DEST"
    echo "[v12_models] Seeding VGGT cache from $VOL_VGGT -> $VGGT_DEST..."
    cp -au "$VOL_VGGT/." "$VGGT_DEST/" 2>/dev/null || true
  fi
  if [[ -d "$GVHMR_DIR" ]]; then
    mkdir -p "$GVHMR_DIR/inputs"
    ln -sfn "$DEST" "$GVHMR_DIR/inputs/checkpoints"
  fi
  echo "V12_PRIVATE_MODELS_READY | dest=$DEST | source=network_volume_cache"
  exit 0
fi

# Check whether private prefix has any uploaded files (gated SMPL/SMPL-X MUST come from private R2)
FILE_CNT="$(rclone --config "$RCLONE_CONF" ls "$REMOTE" 2>/dev/null | wc -l | tr -d '[:space:]' || echo 0)"
if [[ "${FILE_CNT:-0}" -eq 0 ]]; then
  fail_or_skip "Private R2 prefix '$REMOTE' is empty. Upload SMPL/SMPL-X (+ optional GVHMR checkpoints) from your local PC using upload_private_v12_models.py."
fi

mkdir -p "$DEST"
echo "[v12_models] Syncing ${FILE_CNT} private file(s) from $REMOTE -> $DEST (direct datacenter link, 0 proxy traffic)..."
rclone --config "$RCLONE_CONF" copy "$REMOTE" "$DEST" \
  --transfers 8 --checkers 16 --fast-list --retries 5 --low-level-retries 10 --stats-one-line --stats 10s

# Optional non-commercial VGGT-1B mirror in private R2 (avoids HuggingFace HTTP 429 when 50-120 pods boot at once!)
if [[ "$SKIP_VGGT" -eq 0 && "${WM_LICENSE_MODE:-noncommercial}" != "commercial" ]]; then
  VGGT_CNT="$(rclone --config "$RCLONE_CONF" ls "$VGGT_REMOTE" 2>/dev/null | wc -l | tr -d '[:space:]' || echo 0)"
  if [[ "${VGGT_CNT:-0}" -gt 0 ]]; then
    mkdir -p "$VGGT_DEST"
    echo "[v12_models] Syncing VGGT-1B from private R2 mirror ($VGGT_REMOTE -> $VGGT_DEST)..."
    rclone --config "$RCLONE_CONF" copy "$VGGT_REMOTE" "$VGGT_DEST" \
      --transfers 4 --checkers 8 --retries 5 --low-level-retries 10 --stats-one-line --stats 10s || \
      echo "[v12_models] WARN: VGGT R2 sync failed; camera_solver_v12 will pull from HuggingFace on demand."
  fi
fi

# Public (non-gated) GVHMR pretrained checkpoints: fetch from HuggingFace inside the datacenter when missing,
# verify SHA-256, then mirror back into private R2 so later pods pull everything in one rclone pass.
HF_BASE="${WM_GVHMR_HF_BASE:-https://huggingface.co/camenduru/GVHMR/resolve/main}"
while read -r rel sha; do
  [[ -z "$rel" ]] && continue
  if [[ -s "$DEST/$rel" ]]; then
    continue
  fi
  echo "[v12_models] Fetching public checkpoint $rel from HuggingFace (datacenter)..."
  mkdir -p "$(dirname "$DEST/$rel")"
  curl -fL --retry 5 --retry-delay 3 -o "$DEST/$rel.part" "$HF_BASE/$rel"
  got="$(sha256sum "$DEST/$rel.part" | awk '{print $1}')"
  if [[ "$got" != "$sha" ]]; then
    rm -f "$DEST/$rel.part"
    echo "[v12_models] SHA-256 mismatch for $rel (got $got)" >&2
    exit 1
  fi
  mv -f "$DEST/$rel.part" "$DEST/$rel"
  rclone --config "$RCLONE_CONF" copyto "$DEST/$rel" "$REMOTE/$rel" --s3-upload-concurrency 8 || \
    echo "[v12_models] WARN: could not mirror $rel back to R2 (pod still has it locally)."
done <<'SHA_EOF'
gvhmr/gvhmr_siga24_release.ckpt 4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91
hmr2/epoch=10-step=25000.ckpt 2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e
vitpose/vitpose-h-multi-coco.pth 50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc
yolo/yolov8x.pt c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b
dpvo/dpvo.pth 30d02dc2b88a321cf99aad8e4ea1152a44d791b5b65bf95ad036922819c0ff12
SHA_EOF

# Symlink into /opt/GVHMR/inputs/checkpoints if repo is present
if [[ -d "$GVHMR_DIR" ]]; then
  mkdir -p "$GVHMR_DIR/inputs"
  ln -sfn "$DEST" "$GVHMR_DIR/inputs/checkpoints"
  echo "[v12_models] Symlinked $GVHMR_DIR/inputs/checkpoints -> $DEST"
fi

# Verify minimum required checkpoint set
MISSING=()
if ! compgen -G "$DEST/body_models/smpl/SMPL_*.pkl" >/dev/null 2>&1; then
  MISSING+=("body_models/smpl/SMPL_NEUTRAL.pkl")
fi
if ! compgen -G "$DEST/body_models/smplx/SMPLX_*.npz" >/dev/null 2>&1 && ! compgen -G "$DEST/body_models/smplx/SMPLX_*.pkl" >/dev/null 2>&1; then
  MISSING+=("body_models/smplx/SMPLX_NEUTRAL.npz")
fi
for req in \
  "gvhmr/gvhmr_siga24_release.ckpt" \
  "hmr2/epoch=10-step=25000.ckpt" \
  "vitpose/vitpose-h-multi-coco.pth"
do
  if [[ ! -s "$DEST/$req" ]]; then
    MISSING+=("$req")
  fi
done

if [[ "${#MISSING[@]}" -gt 0 ]]; then
  fail_or_skip "Synced $DEST, but still missing required files: ${MISSING[*]}"
fi

# Optional one-time write-back to persistent RunPod Network Volume so future cold boots skip R2 download!
if [[ "$CACHE_TO_VOL" == "1" && "$DEST" != "$VOL_GVHMR" && -d /workspace ]]; then
  VOL_FREE_KB="$(df -Pk /workspace 2>/dev/null | awk 'NR==2{print $4}' || echo 0)"
  if [[ "${VOL_FREE_KB:-0}" -ge 18874368 ]]; then
    echo "[v12_models] Mirroring checkpoints to persistent Network Volume ($VOL_GVHMR) for future fast boots..."
    mkdir -p "$VOL_GVHMR"
    cp -au "$DEST/." "$VOL_GVHMR/" 2>/dev/null || true
    if [[ "$SKIP_VGGT" -eq 0 && -d "$VGGT_DEST" && -n "$(ls -A "$VGGT_DEST" 2>/dev/null)" ]]; then
      mkdir -p "$VOL_VGGT"
      cp -au "$VGGT_DEST/." "$VOL_VGGT/" 2>/dev/null || true
    fi
  else
    echo "[v12_models] INFO: Skipping Network Volume write-back (<18GB free on /workspace)."
  fi
fi

echo "V12_PRIVATE_MODELS_READY | dest=$DEST"
