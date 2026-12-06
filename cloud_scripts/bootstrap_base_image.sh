#!/usr/bin/env bash
# ==============================================================================
# bootstrap_base_image.sh (V2.7 Tri-Engine: agy + Claude Code + OpenAI Codex)
# Cloud Ubuntu 22.04 / 24.04 LTS Base Image ("母盘") One-Click Provisioner
# Compatible with Overseas RunPod (US) & Domestic AutoDL (China) RTX 4090 / 4500 / 5080
#
# Installs:
#   - Headless NVIDIA EGL, FFmpeg, Noto CJK fonts, D-Bus + gnome-keyring
#   - Python CV/QA stack: pproxy, zstandard, opencv-python-headless, pillow, numpy
#   - rclone, Official Linux Blender 5.3.0
#   - Node.js 22 LTS + ALL 3 Agent CLIs:
#       1) Google Antigravity CLI (`agy`)
#       2) Anthropic Claude Code CLI (`claude`)
#       3) OpenAI Codex CLI (`codex`)
#
# Usage:
#   bash bootstrap_base_image.sh [--proxy http://...] [--blender-version 5.3.0]
#   bash bootstrap_base_image.sh --seal-image   # Run right before saving cloud image!
# ==============================================================================
set -euo pipefail

BLENDER_VERSION="5.3.0"
BLENDER_MAJOR_MINOR="5.3"
INSTALL_PROXY=""
SEAL_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --proxy)
      INSTALL_PROXY="$2"
      shift 2
      ;;
    --blender-version)
      BLENDER_VERSION="$2"
      BLENDER_MAJOR_MINOR="$(echo "$2" | awk -F. '{print $1"."$2}')"
      shift 2
      ;;
    --seal-image)
      SEAL_ONLY=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$SEAL_ONLY" -eq 1 ]]; then
  echo "[seal-image] Purging personal auth tokens & keyrings (agy + claude + codex) before saving template image..."
  rm -rf /root/.gemini /root/.claude /root/.claude.json /root/.codex /root/.local/share/keyrings \
         /tmp/white_model_gpu_locks /tmp/pproxy_*.pid
  history -c || true
  echo "[seal-image] Clean! Safe to click 'Save Image / 保存镜像' in RunPod or AutoDL console."
  exit 0
fi

run_net() {
  if [[ -n "$INSTALL_PROXY" ]]; then
    HTTPS_PROXY="$INSTALL_PROXY" HTTP_PROXY="$INSTALL_PROXY" NO_PROXY="localhost,127.0.0.1" "$@"
  else
    "$@"
  fi
}

echo "=== [1/6] Installing Ubuntu Headless EGL, FFmpeg, Keyring & Python QA Stack ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
  ca-certificates curl wget gnupg xz-utils unzip zip jq git rsync psmisc \
  ffmpeg fonts-noto-cjk \
  libegl1 libgl1 libopengl0 libglx0 libgbm1 libdrm2 \
  libx11-6 libxext6 libxi6 libxrender1 libxxf86vm1 libxfixes3 libxkbcommon0 libsm6 libice6 \
  dbus-x11 gnome-keyring libsecret-1-0 libsecret-tools python3 python3-pip python3-venv

# Python runtime libs required by pproxy, V1.1 .blend zstd check, prep_shot CLAHE, V11.0 GPU Mocap & qa_compare_motion
# Note: Do NOT install CPU `onnxruntime` here when an NVIDIA GPU is present; install_mocap_gpu_stack.sh installs `onnxruntime-gpu` cleanly!
python3 -m pip install --no-cache-dir --upgrade --break-system-packages \
  pproxy zstandard opencv-python-headless pillow numpy scipy 2>/dev/null \
  || python3 -m pip install --no-cache-dir --upgrade pproxy zstandard opencv-python-headless pillow numpy scipy

# Pre-cache YOLO11n-Pose ONNX (~11.8 MB) for CV Ground-Truth & Top-vs-Bottom Alignment Gate
POSE_MODEL_DIR="/opt/wm_cluster/cloud_skill/blender-white-model-delivery/scripts/_models"
mkdir -p "$POSE_MODEL_DIR"
if [[ ! -s "${POSE_MODEL_DIR}/yolo11n-pose.onnx" ]]; then
  run_net curl -fL --retry 3 --max-time 60 -o "${POSE_MODEL_DIR}/yolo11n-pose.onnx" \
    "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11n-pose.onnx" \
    || run_net curl -fL --retry 3 --max-time 60 -o "${POSE_MODEL_DIR}/yolo11n-pose.onnx" \
    "https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx" \
    || true
fi

# V11.0 GPU 3D Body (RTMW3D-X + YOLOX) + MediaPipe + Metric Depth Mocap Stack (CUDAExecutionProvider guaranteed!)
if command -v nvidia-smi >/dev/null 2>&1 && [[ -f /opt/wm_cluster/cloud_scripts/install_mocap_gpu_stack.sh ]]; then
  echo "=== [1b/6] Installing V11.0 GPU Mocap Stack (RTMW3D-X CUDA + MediaPipe + Depth-Anything-V2) ==="
  bash /opt/wm_cluster/cloud_scripts/install_mocap_gpu_stack.sh
else
  python3 -m pip install --no-cache-dir --upgrade --break-system-packages onnxruntime 2>/dev/null || python3 -m pip install --no-cache-dir --upgrade onnxruntime
fi

echo "=== [2/6] Installing rclone (for 0-proxy-traffic R2 / S3 / WebDAV transfers) ==="
if ! command -v rclone >/dev/null 2>&1; then
  run_net bash -c 'curl -fsSL https://rclone.org/install.sh | bash' || apt-get install -y rclone
fi

echo "=== [3/6] Installing Official Linux Blender ${BLENDER_VERSION} (matching local Windows 5.3.0) ==="
TARBALL="blender-${BLENDER_VERSION}-linux-x64.tar.xz"
if [[ ! -x /opt/blender/blender ]] || ! /opt/blender/blender --version | grep -q "Blender ${BLENDER_VERSION}"; then
  mkdir -p /tmp/blender_dl /opt/blender
  cd /tmp/blender_dl
  if [[ ! -f "$TARBALL" ]]; then
    if [[ -n "$INSTALL_PROXY" ]]; then
      BLENDER_URLS=(
        "https://mirrors.aliyun.com/blender/release/Blender${BLENDER_MAJOR_MINOR}"
        "https://mirrors.tuna.tsinghua.edu.cn/blender/release/Blender${BLENDER_MAJOR_MINOR}"
        "https://download.blender.org/release/Blender${BLENDER_MAJOR_MINOR}"
      )
    else
      BLENDER_URLS=(
        "https://download.blender.org/release/Blender${BLENDER_MAJOR_MINOR}"
        "https://mirrors.aliyun.com/blender/release/Blender${BLENDER_MAJOR_MINOR}"
        "https://mirrors.tuna.tsinghua.edu.cn/blender/release/Blender${BLENDER_MAJOR_MINOR}"
      )
    fi
    for BASE_URL in "${BLENDER_URLS[@]}"; do
      echo "Trying ${BASE_URL}/${TARBALL} ..."
      if wget -q --show-progress --timeout=20 -O "$TARBALL" "${BASE_URL}/${TARBALL}"; then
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
  cd /root
  rm -rf /tmp/blender_dl
fi
/usr/local/bin/blender --version | head -n 3

echo "=== [4/6] Installing Node.js 22 LTS (for Claude Code & OpenAI Codex CLIs) ==="
NEED_NODE=1
if command -v node >/dev/null 2>&1; then
  NODE_MAJ="$(node -v | sed -E 's/^v([0-9]+).*/\1/')"
  if [[ "${NODE_MAJ:-0}" -ge 20 ]]; then
    NEED_NODE=0
  fi
fi
if [[ "$NEED_NODE" -eq 1 ]]; then
  run_net bash -c 'curl -fsSL https://deb.nodesource.com/setup_22.x | bash -'
  apt-get install -y --no-install-recommends nodejs
fi
node -v && npm -v

echo "=== [5/6] Installing ALL 3 Agent CLIs: Antigravity (agy) + Claude Code (claude) + OpenAI Codex (codex) ==="
# 5a. Google Antigravity CLI (`agy`)
if ! command -v agy >/dev/null 2>&1 && [[ ! -x /root/.local/bin/agy ]]; then
  run_net bash -c 'curl -fsSL https://antigravity.google/cli/install.sh | bash'
fi
export PATH="/root/.local/bin:/usr/local/bin:$PATH"
[[ -x /root/.local/bin/agy ]] && ln -sf /root/.local/bin/agy /usr/local/bin/agy
/usr/local/bin/agy --version || true

# 5b. Anthropic Claude Code CLI (`claude`) — native installer first, npm fallback
if ! command -v claude >/dev/null 2>&1 && [[ ! -x /root/.local/bin/claude ]]; then
  run_net bash -c 'curl -fsSL https://claude.ai/install.sh | bash' \
    || run_net npm install -g @anthropic-ai/claude-code
fi
if [[ -x /root/.local/bin/claude ]]; then
  ln -sf /root/.local/bin/claude /usr/local/bin/claude
elif command -v claude >/dev/null 2>&1; then
  ln -sf "$(command -v claude)" /usr/local/bin/claude
fi
/usr/local/bin/claude --version || true

# 5c. OpenAI Codex CLI (`codex`)
if ! command -v codex >/dev/null 2>&1; then
  run_net npm install -g @openai/codex
fi
if command -v codex >/dev/null 2>&1; then
  ln -sf "$(command -v codex)" /usr/local/bin/codex
fi
/usr/local/bin/codex --version || true

echo "=== [6/6] Running Headless NVIDIA GPU & EEVEE/Workbench EGL Smoke Test ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia EGL_PLATFORM=surfaceless \
    /usr/local/bin/blender -b -y --factory-startup --python-exit-code 1 --python-expr "
import bpy, gpu
s = bpy.context.scene
s.render.engine = 'BLENDER_EEVEE'
s.render.resolution_x = 128
s.render.resolution_y = 128
s.render.filepath = '/tmp/egl_smoke_test.png'
bpy.ops.render.render(write_still=True)
print('GPU_BACKEND:', gpu.platform.renderer_get(), '|', gpu.platform.vendor_get(), '| EEVEE_EGL_OK')
"
  rm -f /tmp/egl_smoke_test.png
else
  echo "NOTE: No GPU attached right now. Skipping EGL render check."
fi

echo "BOOTSTRAP_BASE_IMAGE_OK (V11.0 agy + claude + codex + blender ${BLENDER_VERSION} + cuda-mocap)"
