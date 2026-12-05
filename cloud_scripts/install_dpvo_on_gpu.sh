#!/usr/bin/env bash
# ==============================================================================
# install_dpvo_on_gpu.sh — Optional one-shot CUDA build for GVHMR DPVO visual
# odometry on a live RTX 4090 / Blackwell node (not compiled in CPU-only CI).
# Without DPVO, pass `--static-cam` to `mocap_extract.py` on static/slow shots.
# ==============================================================================
set -euo pipefail

GVHMR_DIR="${WM_GVHMR_DIR:-/opt/GVHMR}"
if python3 -c "import dpvo; print('DPVO_ALREADY_INSTALLED')" 2>/dev/null; then
  exit 0
fi

if [[ ! -d "$GVHMR_DIR/third-party/DPVO" ]]; then
  echo "[install_dpvo] Cloning DPVO helper into /opt/DPVO..."
  git clone --recursive --depth 1 https://github.com/princeton-vl/DPVO.git /opt/DPVO
  DPVO_SRC="/opt/DPVO"
else
  DPVO_SRC="$GVHMR_DIR/third-party/DPVO"
fi

echo "[install_dpvo] Building DPVO CUDA extensions on live GPU (sm_89 / native)..."
export MAX_JOBS="${MAX_JOBS:-8}"
python3 -m pip install --no-cache-dir --break-system-packages \
  einops pypose kornia numba tqdm
python3 -m pip install --no-cache-dir --no-build-isolation --break-system-packages \
  torch-scatter || echo "[install_dpvo] WARN: torch-scatter wheel unavailable for this CUDA/Torch combo"
python3 -m pip install --no-cache-dir --no-build-isolation --break-system-packages "$DPVO_SRC"
python3 -c "import dpvo; print('DPVO_INSTALL_OK')"
