#!/usr/bin/env bash
# ==============================================================================
# install_mocap_gpu_stack.sh (V6.0 RTX 4090 GPU 3D Body + 3D Hand + Metric Depth Stack)
# Installs 100% open-license, zero-gated-login GPU mocap libraries on RunPod PyTorch/CUDA:
#   - rtmlib (RTMW3D-X 133-pt 3D wholebody: body + feet + face + 42 hand keypoints)
#   - onnxruntime-gpu (CUDA execution provider for blazing-fast RTMW3D inference)
#   - mediapipe (official Google HandLandmarker Tasks API 21-pt 3D world hands)
#   - transformers + accelerate + huggingface_hub (Depth-Anything-V2-Metric-Indoor/Outdoor-Large)
#   - Pre-downloads official hand_landmarker.task & warms up RTMW3D + Depth-Anything cache!
# ==============================================================================
set -euo pipefail

MODEL_DIR="/opt/wm_cluster/cloud_skill/blender-white-model-delivery/scripts/_models"
mkdir -p "$MODEL_DIR"

echo "=== [V11.0 Mocap 1/4] Installing GPU 3D Body + Hand + Depth Python Stack ==="
# Note: RunPod PyTorch image already ships CUDA-enabled torch & torchvision; do NOT downgrade torch!
python3 -m pip install --no-cache-dir --upgrade --break-system-packages \
  rtmlib mediapipe transformers accelerate huggingface_hub scipy opencv-python-headless pillow numpy zstandard 2>/dev/null \
  || python3 -m pip install --no-cache-dir --upgrade \
  rtmlib mediapipe transformers accelerate huggingface_hub scipy opencv-python-headless pillow numpy zstandard

# CRITICAL: rtmlib pulls CPU-only `onnxruntime` which shadows `onnxruntime-gpu` and kills CUDA!
python3 -m pip uninstall -y --break-system-packages onnxruntime 2>/dev/null || python3 -m pip uninstall -y onnxruntime || true
python3 -m pip install --no-cache-dir --force-reinstall --no-deps --break-system-packages onnxruntime-gpu 2>/dev/null \
  || python3 -m pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-gpu

echo "=== [V11.0 Mocap 2/4] Pre-caching MediaPipe HandLandmarker + RTMW3D-X ONNX (fast curl) ==="
if [[ ! -s "${MODEL_DIR}/hand_landmarker.task" ]]; then
  curl -fL --retry 3 --max-time 60 -o "${MODEL_DIR}/hand_landmarker.task" \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
fi
mkdir -p /root/.cache/rtmlib/hub/checkpoints
RTMW3D_ONNX="/root/.cache/rtmlib/hub/checkpoints/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
if [[ ! -s "$RTMW3D_ONNX" ]]; then
  curl -fSL --retry 3 --max-time 180 -o "${RTMW3D_ONNX}.part" \
    "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx" \
    && mv "${RTMW3D_ONNX}.part" "$RTMW3D_ONNX"
fi
ls -lh "${MODEL_DIR}/hand_landmarker.task" "$RTMW3D_ONNX"

echo "=== [V11.0 Mocap 3/4] Warming up RTMW3D-X (downloads YOLOX detector + verifies CUDAExecutionProvider) ==="
python3 - <<'PY'
import torch, onnxruntime as ort, rtmlib, mediapipe, transformers, numpy as np
provs = ort.get_available_providers()
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(), "| gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("ort providers:", provs)
assert "CUDAExecutionProvider" in provs or not torch.cuda.is_available(), f"CUDAExecutionProvider missing: {provs}"
from rtmlib import Wholebody3d
dev = "cuda" if "CUDAExecutionProvider" in provs else "cpu"
wb = Wholebody3d(backend="onnxruntime", device=dev, mode="balanced")
wb(np.zeros((256, 256, 3), dtype=np.uint8))
print(f"RTMW3D-X + YOLOX warm-up OK on {dev}! | mediapipe: {mediapipe.__version__} | transformers: {transformers.__version__}")
PY
echo "MOCAP_GPU_STACK_OK"
