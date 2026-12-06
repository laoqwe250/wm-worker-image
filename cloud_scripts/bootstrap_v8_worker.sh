#!/usr/bin/env bash
# ==============================================================================
# bootstrap_v8_worker.sh — Account-Agnostic, Zero-Assumption V8.0 GPU Worker Setup
# Works identically on ANY fresh RunPod / AutoDL / Ubuntu CUDA 12 GPU machine
# (RTX 4090 / RTX PRO 4500 / RTX A6000 / A40 / L40 / L40S) under ANY account!
#
# Zero hardcoded user paths, zero OAuth/keyring coupling, idempotent (<5s if warm).
# ==============================================================================
set -euo pipefail

BLENDER_VERSION="${BLENDER_VERSION:-5.3.0}"
BLENDER_MAJOR_MINOR="$(echo "$BLENDER_VERSION" | awk -F. '{print $1"."$2}')"
SCRIPT_ROOT="${WM_SCRIPT_ROOT:-/opt/wm_cluster/cloud_skill/blender-white-model-delivery/scripts}"

echo "=== [V8.0 Worker 1/4] System EGL / FFmpeg / CJK Fonts ==="
if ! command -v ffmpeg >/dev/null 2>&1 || ! ldconfig -p | grep -q libEGL.so.1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y
  apt-get install -y --no-install-recommends \
    ca-certificates curl wget xz-utils unzip zip jq psmisc \
    ffmpeg fonts-noto-cjk \
    libegl1 libgl1 libopengl0 libglx0 libgbm1 libdrm2 \
    libx11-6 libxext6 libxi6 libxrender1 libxxf86vm1 libxfixes3 libxkbcommon0 libsm6 libice6 \
    python3 python3-pip python3-venv
fi

echo "=== [V8.0 Worker 2/4] Official Headless Blender ${BLENDER_VERSION} ==="
if [[ ! -x /usr/local/bin/blender ]] || ! /usr/local/bin/blender --version 2>/dev/null | grep -q "Blender ${BLENDER_VERSION}"; then
  TARBALL="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
  mkdir -p /tmp/blender_dl /opt/blender
  cd /tmp/blender_dl
  if [[ ! -s "$TARBALL" ]]; then
    for BASE_URL in \
      "https://download.blender.org/release/Blender${BLENDER_MAJOR_MINOR}" \
      "https://mirrors.aliyun.com/blender/release/Blender${BLENDER_MAJOR_MINOR}" \
      "https://mirrors.tuna.tsinghua.edu.cn/blender/release/Blender${BLENDER_MAJOR_MINOR}"; do
      echo "Fetching ${BASE_URL}/${TARBALL} ..."
      if curl -fL --retry 2 --connect-timeout 15 --max-time 240 -o "$TARBALL" "${BASE_URL}/${TARBALL}"; then
        break
      fi
      rm -f "$TARBALL"
    done
  fi
  if [[ ! -s "$TARBALL" ]]; then
    echo "ERROR: Failed to download ${TARBALL}" >&2
    exit 1
  fi
  rm -rf /opt/blender/*
  tar -xJf "$TARBALL" -C /opt/blender --strip-components=1
  ln -sf /opt/blender/blender /usr/local/bin/blender
  rm -rf /tmp/blender_dl
  cd /root
fi
/usr/local/bin/blender --version | head -n 2

echo "=== [V8.0 Worker 3/4] Lean GPU RTMW3D-X Mocap & QA Python Stack ==="
NEED_PIP=0
python3 -c "import rtmlib, onnxruntime as ort, cv2, PIL, numpy as np, scipy.sparse, zstandard; assert int(np.__version__.split('.')[0]) < 2 and 'CUDAExecutionProvider' in ort.get_available_providers()" 2>/dev/null || NEED_PIP=1
if [[ "$NEED_PIP" -eq 1 ]]; then
  python3 -m pip install --no-cache-dir --upgrade --break-system-packages \
    rtmlib opencv-python-headless pillow "numpy==1.26.4" "scipy==1.14.1" zstandard 2>/dev/null \
    || python3 -m pip install --no-cache-dir --upgrade \
    rtmlib opencv-python-headless pillow "numpy==1.26.4" "scipy==1.14.1" zstandard
  # CRITICAL: rtmlib installs CPU-only `onnxruntime` which shadows `onnxruntime-gpu`!
  # Always uninstall CPU onnxruntime and force-install onnxruntime-gpu so CUDAExecutionProvider is guaranteed!
  python3 -m pip uninstall -y --break-system-packages onnxruntime 2>/dev/null || python3 -m pip uninstall -y onnxruntime || true
  python3 -m pip install --no-cache-dir --force-reinstall --no-deps --break-system-packages onnxruntime-gpu 2>/dev/null \
    || python3 -m pip install --no-cache-dir --force-reinstall --no-deps onnxruntime-gpu
  python3 -m pip install --no-cache-dir --force-reinstall --no-deps --break-system-packages "numpy==1.26.4" "scipy==1.14.1" 2>/dev/null || true
fi

echo "=== [V8.0 Worker 4/4] GPU CUDA + Fast ONNX Prefetch + Headless Blender EGL Smoke Verification ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
mkdir -p /root/.cache/rtmlib/hub/checkpoints
RTMW3D_ONNX="/root/.cache/rtmlib/hub/checkpoints/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx"
if [ ! -s "$RTMW3D_ONNX" ]; then
  echo "Pre-fetching RTMW3D-X ONNX via fast curl..."
  curl -fSL --retry 3 -o "${RTMW3D_ONNX}.part" \
    "https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx" \
    && mv "${RTMW3D_ONNX}.part" "$RTMW3D_ONNX"
fi
python3 - <<'PY'
import onnxruntime as ort, rtmlib, cv2, scipy, numpy as np, PIL
provs = ort.get_available_providers()
print("ORT providers:", provs)
from rtmlib import Wholebody3d
dev = "cuda" if "CUDAExecutionProvider" in provs else "cpu"
wb = Wholebody3d(backend="onnxruntime", device=dev, mode="balanced")
dummy = np.zeros((256, 256, 3), dtype=np.uint8)
wb(dummy)
print(f"RTMW3D-X warm-up OK on {dev}!")
PY

__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia EGL_PLATFORM=surfaceless \
  /usr/local/bin/blender -b --factory-startup --python-exit-code 1 \
  --python-expr "import bpy; s=bpy.context.scene; s.render.engine='BLENDER_EEVEE'; s.render.resolution_x=64; s.render.resolution_y=64; s.render.filepath='/tmp/egl_smoke.png'; bpy.ops.render.render(write_still=True); print('BLENDER_EGL_OK')"

# Pre-cache YOLO11n-Pose & MediaPipe HandLandmarker so every fresh 4090 has 0 cold model waits
POSE_MODEL_DIR="${SCRIPT_ROOT}/_models"
mkdir -p "$POSE_MODEL_DIR"
if [[ ! -s "${POSE_MODEL_DIR}/yolo11n-pose.onnx" ]]; then
  curl -fL --retry 3 --max-time 60 -o "${POSE_MODEL_DIR}/yolo11n-pose.onnx" \
    "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11n-pose.onnx" || true
fi
if [[ ! -s "${POSE_MODEL_DIR}/hand_landmarker.task" ]]; then
  curl -fL --retry 3 --max-time 60 -o "${POSE_MODEL_DIR}/hand_landmarker.task" \
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" || true
fi

# Mirror ALL 7 lean V11 white-model + anti-downgrade skills into agy/claude/codex global skill paths
if [[ -d /opt/wm_cluster/cloud_skill ]]; then
  mkdir -p /root/.gemini/config/skills /root/.claude /root/.codex
  for sk in /opt/wm_cluster/cloud_skill/*; do
    if [[ -d "$sk" ]]; then
      sk_name="$(basename "$sk")"
      rm -rf "/root/.gemini/config/skills/${sk_name}"
      cp -r "$sk" "/root/.gemini/config/skills/${sk_name}"
    fi
  done
  rm -rf /root/.claude/skills /root/.codex/skills
  ln -sfn /root/.gemini/config/skills /root/.claude/skills
  ln -sfn /root/.gemini/config/skills /root/.codex/skills
fi

mkdir -p /data/workspaces "$SCRIPT_ROOT"
echo "V8_WORKER_READY_OK"
