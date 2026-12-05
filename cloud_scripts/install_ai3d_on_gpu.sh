#!/usr/bin/env bash
# ==============================================================================
# install_ai3d_on_gpu.sh — On-demand install of single-image AI 3D prop generators on a live 4090.
#   Default: Tencent Hunyuan3D-2 (shape-only hy3dgen, uses tencent/Hunyuan3D-2mini weights at first run)
#   --trellis: Microsoft TRELLIS (heavier CUDA deps)
# NOT baked into the public image (big weights + separate licenses). Run only when a shot needs a rare prop.
# ==============================================================================
set -euo pipefail

WITH_TRELLIS=0
for a in "$@"; do
  case "$a" in
    --trellis) WITH_TRELLIS=1 ;;
    *) echo "[ai3d] Unknown arg: $a" >&2; exit 2 ;;
  esac
done

if ! python3 -c "import hy3dgen" 2>/dev/null; then
  echo "[ai3d] Installing Hunyuan3D-2 (shape generation only)..."
  rm -rf /opt/Hunyuan3D-2
  git clone --depth 1 https://github.com/Tencent/Hunyuan3D-2.git /opt/Hunyuan3D-2
  python3 -m pip install --no-cache-dir --break-system-packages \
    diffusers transformers accelerate trimesh pymeshlab rembg onnxruntime-gpu einops omegaconf
  python3 -m pip install --no-cache-dir --no-build-isolation --no-deps --break-system-packages -e /opt/Hunyuan3D-2
fi
python3 -c "from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; print('HY3DGEN_IMPORT_OK')"

if [[ "$WITH_TRELLIS" -eq 1 ]]; then
  if ! python3 -c "import trellis" 2>/dev/null; then
    echo "[ai3d] Installing TRELLIS..."
    rm -rf /opt/TRELLIS
    git clone --recursive --depth 1 https://github.com/microsoft/TRELLIS.git /opt/TRELLIS
    (cd /opt/TRELLIS && bash setup.sh --basic --xformers --flash-attn --spconv --mipgaussian --nvdiffrast) \
      || echo "[ai3d] WARN: TRELLIS setup.sh reported errors; verify with the import check below."
    python3 -m pip install --no-cache-dir --break-system-packages -e /opt/TRELLIS || true
  fi
  python3 -c "from trellis.pipelines import TrellisImageTo3DPipeline; print('TRELLIS_IMPORT_OK')"
fi
echo "AI3D_INSTALL_OK"
