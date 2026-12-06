#!/usr/bin/env bash
# ==============================================================================
# init_worker_slot.sh
# Per-Machine Anti-Ban Isolation, Static ISP Proxy & Persistent Auth Slot Mounter
#
# Enforces the strict 4-way binding from Turns 17-20:
#   1 Cloud Machine == 1 Slot (slot_01 / slot_02) == 1 Dedicated US Static ISP IP == 1 Account
#
# Key guarantees:
#   - Locks hostname (`wm-slot-01`) so CLI token encryption salt never changes after Terminate.
#   - Symlinks BOTH `/root/.gemini` and `/root/.local/share/keyrings` to persistent volume
#     (`/workspace` on RunPod or `/root/autodl-fs` on AutoDL) so daily restarts need ZERO re-login.
#   - Injects proxy ONLY into `/usr/local/bin/agy-worker` (never globally!), keeping video/R2
#     uploads & downloads on 0-MB direct gigabit bandwidth.
#   - Supports direct Static ISP Proxy (RunPod US) AND Chain Proxy (AutoDL China -> Transit -> Static ISP).
# ==============================================================================
set -euo pipefail

SLOT=""
PERSIST_ROOT=""
STATIC_PROXY=""
TRANSIT_PROXY=""
GEMINI_KEY=""
ANTHROPIC_KEY=""
ANTHROPIC_BASE_URL=""
OPENAI_KEY=""
OPENAI_BASE_URL=""
SKILL_SRC="/opt/wm_cluster/cloud_skill/blender-white-model-delivery"
RESET_AUTH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --slot)               SLOT="$2"; shift 2 ;;
    --persist-root)       PERSIST_ROOT="$2"; shift 2 ;;
    --static-proxy)       STATIC_PROXY="$2"; shift 2 ;;
    --transit-proxy)      TRANSIT_PROXY="$2"; shift 2 ;;
    --api-key)            GEMINI_KEY="$2"; shift 2 ;;
    --anthropic-api-key)  ANTHROPIC_KEY="$2"; shift 2 ;;
    --anthropic-base-url) ANTHROPIC_BASE_URL="$2"; shift 2 ;;
    --openai-api-key)     OPENAI_KEY="$2"; shift 2 ;;
    --openai-base-url)    OPENAI_BASE_URL="$2"; shift 2 ;;
    --skill-src)          SKILL_SRC="$2"; shift 2 ;;
    --reset-auth)         RESET_AUTH=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$SLOT" ]]; then
  echo "ERROR: --slot (e.g. slot_01 or slot_02) is required." >&2
  exit 1
fi

# Auto-detect persistent volume if not explicitly passed
if [[ -z "$PERSIST_ROOT" ]]; then
  if [[ -d "/workspace" ]]; then
    PERSIST_ROOT="/workspace/wm_cluster"
  elif [[ -d "/root/autodl-fs" ]]; then
    PERSIST_ROOT="/root/autodl-fs/wm_cluster"
  else
    PERSIST_ROOT="/data/wm_cluster"
  fi
fi

FIXED_HOSTNAME="wm-${SLOT//_/-}"
echo "=== [1/5] Locking deterministic hostname -> ${FIXED_HOSTNAME} ==="
hostname "$FIXED_HOSTNAME" 2>/dev/null || echo "WARN: Container lacks CAP_SYS_ADMIN for hostname; exporting HOSTNAME=${FIXED_HOSTNAME}"
export HOSTNAME="$FIXED_HOSTNAME"

SLOT_DIR="${PERSIST_ROOT}/slots/${SLOT}"
if [[ "$RESET_AUTH" -eq 1 ]]; then
  echo "=== [1b/5] --reset-auth requested: purging cached OAuth tokens & keyring for ${SLOT} (preserving skills) ==="
  pkill -x gnome-keyring-d 2>/dev/null || true
  rm -rf "${SLOT_DIR}/keyrings" "${SLOT_DIR}/dot_gemini/antigravity-cli" \
         "${SLOT_DIR}/dot_config_antigravity" \
         "${SLOT_DIR}/dot_claude/.credentials.json" "${SLOT_DIR}/dot_codex/auth.json" \
         "/tmp/wm_dbus_${SLOT}.env"
fi
mkdir -p "${SLOT_DIR}/dot_gemini/antigravity-cli" \
         "${SLOT_DIR}/dot_gemini/config/skills" \
         "${SLOT_DIR}/dot_config_antigravity" \
         "${SLOT_DIR}/dot_claude" \
         "${SLOT_DIR}/dot_codex" \
         "${SLOT_DIR}/keyrings" \
         "/root/.config" \
         "/root/.local/share" \
         "/data/workspaces"

echo "=== [2/5] Mounting persistent auth & keyring directories (agy + claude + codex) -> ${SLOT_DIR} ==="
if [[ -e /root/.gemini && ! -L /root/.gemini ]]; then
  cp -rn /root/.gemini/* "${SLOT_DIR}/dot_gemini/" 2>/dev/null || true
  rm -rf /root/.gemini
fi
ln -sfn "${SLOT_DIR}/dot_gemini" /root/.gemini

if [[ -e /root/.claude && ! -L /root/.claude ]]; then
  cp -rn /root/.claude/* "${SLOT_DIR}/dot_claude/" 2>/dev/null || true
  rm -rf /root/.claude
fi
ln -sfn "${SLOT_DIR}/dot_claude" /root/.claude
if [[ -e /root/.claude.json && ! -L /root/.claude.json ]]; then
  cp -n /root/.claude.json "${SLOT_DIR}/dot_claude/claude.json" 2>/dev/null || true
  rm -f /root/.claude.json
fi
[[ -f "${SLOT_DIR}/dot_claude/claude.json" ]] || printf '{}\n' > "${SLOT_DIR}/dot_claude/claude.json"
ln -sfn "${SLOT_DIR}/dot_claude/claude.json" /root/.claude.json

if [[ -e /root/.codex && ! -L /root/.codex ]]; then
  cp -rn /root/.codex/* "${SLOT_DIR}/dot_codex/" 2>/dev/null || true
  rm -rf /root/.codex
fi
ln -sfn "${SLOT_DIR}/dot_codex" /root/.codex

if [[ -e /root/.local/share/keyrings && ! -L /root/.local/share/keyrings ]]; then
  cp -rn /root/.local/share/keyrings/* "${SLOT_DIR}/keyrings/" 2>/dev/null || true
  rm -rf /root/.local/share/keyrings
fi
ln -sfn "${SLOT_DIR}/keyrings" /root/.local/share/keyrings

# agy >=1.5 stores credential-user-scope & file-based plugin secrets under /root/.config/antigravity
if [[ -e /root/.config/antigravity && ! -L /root/.config/antigravity ]]; then
  cp -rn /root/.config/antigravity/* "${SLOT_DIR}/dot_config_antigravity/" 2>/dev/null || true
  rm -rf /root/.config/antigravity
fi
ln -sfn "${SLOT_DIR}/dot_config_antigravity" /root/.config/antigravity

echo "=== [3/5] Installing V5.3 4-Tier Fast Skills & Shared Global Rules for agy + Claude Code + OpenAI Codex ==="
SKILL_PARENT_SRC="$(dirname "$SKILL_SRC")"
if [[ -d "$SKILL_PARENT_SRC" ]]; then
  for sk in "$SKILL_PARENT_SRC"/*; do
    if [[ -d "$sk" ]]; then
      sk_name="$(basename "$sk")"
      rm -rf "/root/.gemini/config/skills/${sk_name}"
      cp -r "$sk" "/root/.gemini/config/skills/${sk_name}"
    fi
  done
fi
# Single-source-of-truth skills symlink into BOTH Claude Code (~/.claude/skills) and OpenAI Codex (~/.codex/skills)!
rm -rf /root/.claude/skills /root/.codex/skills
ln -sfn /root/.gemini/config/skills /root/.claude/skills
ln -sfn /root/.gemini/config/skills /root/.codex/skills

cat > /root/.gemini/config/GEMINI.md <<'RULES_EOF'
# 云端 RTX 4090 全自动 Blender 影视级视频白模与防降智永久铁律（V12.10：极简速查卡 + 0-Token 预跑首图 + 0-Token 渲染封包解耦 + Guard G–L 零妥协）

1. **防降智、低 Token 与证据优先铁律（零无关膨胀）**：
   - **默认必读极简速查卡（~5.8 KB，完整保留全部红线与 V12.9 API，省 ~3.5 万 Token/条！）**：`/root/.gemini/config/skills/blender-white-model-delivery/SKILL_CLOUD_CHEATSHEET.md`；
   - **按需查阅完整文档（常规镜头无需全读，遇对应特例再读）**：`blender-white-model-delivery/SKILL.md`（18 根因/动捕细则）、`blender-previs-craft/SKILL.md`（有机地形/弯曲 VFX/特技）、`blender-hand-animation/SKILL.md`（仅客户指定五指手）、`systematic-debugging/SKILL.md`（2 次失败根因排查）；
   - **0-Token 解耦交接 & 脚本精简硬纪律**：调度器默认 `--scaffold-prerun`（跳过重求解 `~8s` 出 `_scratch/scaffold_preview/preview_*.jpg`）与 `--auto-pack`（0 错 `.blend` + 匹配 SHA `audit_report.json` 保存后**立即退出**，Python 自动渲染封包送裁判）；**`build_scene.py` 严格控制在 `≤35 KB`（~800 行以内，用预设与紧凑字典表，严禁手写 `100 KB` 巨型脚本拖慢 20 分钟！）**，最多 1 次 `pre_audit` 即调 `finalize_and_solve_scene()`（躯干/腿重叠先拉开 `10–25 cm` XY 站距！）；
   - **严禁未经刚跑通的命令行实证 + `read_file` 目视检查对比图与 3× 特写就宣称“已完成/已修复”！**
   - **同一几何/动作缺陷连续 2 次参数微调无效必须立即熔断**，退回根因重构几何/轨迹；严禁 `except: pass` 静默吞错；一镜一干净进程，开局定档不中途硬切。

2. **V12.0 最新视觉与动作铁律（以后所有视频严格按此标准生产！）**：
   - **默认 V12 曲面哑光球手人偶（`silhouette="volumetric_v12", hand_style="ball"`）**：全员默认调用 `bk.create_blockman(..., silhouette="volumetric_v12", with_hands=True, hand_style="ball", use_arm_ik=True)`（26 骨骼超椭圆收腰躯干/骨盆 + 肌肉饱满胶囊四肢 + 贴合曲面纯白胸贴 + 衣服体块 + 头发胶囊头 + 干净球手 + 全关节衔接球；`volumetric_v6` 保留向后兼容；仅客户明确指定时才切 `hand_style="five_finger"`）。
   - **多部件载具/家具/手持道具库（严禁裸方盒）**：调用 `previs_props.py` V12 纯 `bmesh` 套件（`add_motorcycle_prop`/`add_car_prop`/`add_chair_prop`/`add_table_prop`/`add_handheld_cup_prop`/`add_smartphone_prop`/`add_handheld_footwear_prop`/`add_handheld_bag_prop`/`add_layered_tree_prop`），0 显存占用且 `<0.1mm` `scene.json` 重建兼容。
   - **彩色精细 3D 环境布景（1 行预设库优先，严禁黑白灰盒/平板背景）**：优先调用 `import previs_sets as ps; ps.build_preset_set("<预设名>", zone_tag="S1")`（内置 8 套影视级彩色 3D 场景预设，省 40% Token 与时间！）再补充特异前景道具；渲染默认 `bk.setup_soft_ao_scene(..., samples=8)`（EEVEE 8 采样极速柔光 AO 色卡标定），精准对齐宽银幕上下黑边（如 `132px`）。
   - **V12.5 一键感知预处理（先看再做，严禁重复跑重模型）**：调度器已在开工前跑完 `v125_prepass.py`（GVHMR/RTMW3D 动捕 + VGGT/Blender 三档相机 `camera_track_v12.json` + MoGe-2 平面/地形/色板/光照/YOLO-World 自动摆场 `scene_bundle_v12.json` + 体型发型 `body_params.json`）；建片直接复用：`mr.apply_camera_track_to_scene(...)`（切镜硬切）、`previs_autoset.build_auto_set(bundle, shot_key=...)`、`create_blockman(**create_blockman_kwargs)`、走路一律 `mr.apply_pinned_walk_from_mocap_track(arm, track, f_lo, f_hi, mocap_doc=mocap, shot_f0=...)`（GVHMR→镜头世界 + 腿长重定向 + 脚跟着地钉死，0 太空步、0 蹲着走，`max_drop_capped_frames == 0`）、多人走位 `path_solver_v12.solve_multi_actor_paths_qp`、出画 `fill_track_gaps_spline`；`v125_prepass.json` 的 `summary.warnings`（相机未实测 / 场景几何为假设 / 无 GVHMR）必须先处理再动工。
   - **V12 黄金动捕 + 零镜头抽搐 + 零单帧跳变**：预处理失败时才手动跑 `mocap_extract.py --device cuda --mocap-backend auto --depth-backend auto --reid auto`（`BoT-SORT+OSNet`/96D 跨出画 Re-ID + 私有 R2 `GVHMR` 非商单世界坐标融合 `RTMW3D-X` + `MoGe-2` 真实焦段与地平面；**商业单改传 `--mocap-backend rtmw3d`**），配合 `load_scene_camera_prior()`、`extract_gvhmr_track_priors()`、`fit_shot_camera_and_heroes_v7()` 与 V11.7d `retarget_true_3d_mocap_arms()` 底边手腕迟滞门控；**固定/缓推镜严禁注入原始光流抖动（`camera_sign_flips == 0`）**；角色头/根节点做解缠绕 Savitzky-Golay 平滑（`max_head_world <= 2.5°/f`，`0` 跳变）。
   - **真实解剖卧姿/坐姿**：严禁把直立人偶侧歪 `50°` 假装躺卧；趴卧/侧卧须骨盆与双腿水平平贴真实床面 + 脊柱反弓 + 低弯膝防脚露进画角，并用 `--orbit-3d` 核验。
   - **道具 `0.000mm` 单曲线连续轨迹**：严禁 `if f < F_GRASP ... else ...` 切换道具位置导致瞬移跳变！必须预计算单条 C² 连续 3D 轨迹反推球手腕位（计入球手半径偏置 `hand_radius_w + 0.056m`），严格还原原片器型（如无把中式茶碗 vs 马克杯），禁止对持物臂盲跑 `auto_resolve_arm_clips()`。
   - **双人挽臂 V6 高位交叉臂钩**：必须做外拱臂弯 + 内臂从腋下穿入并把前臂与球手清晰抬至对方肘窝正前方高位（`Z≈1.15–1.25m`），0 悬空、0 穿模；客户已认可的动作版本只增量保留、严禁推倒退化。

3. **六大审核红线与 V1.1 交付底线（全帧 `step=1 --strict` 零妥协）**：
   - 0. `audit_alignment_2d.py --strict`（头 `<=3% W`、肩 `<=4%`、腕 `<=5%`、高低零颠倒）；
   - 1. `audit_blend_redlines.py --step 1 --strict`（全员含群演、动态 `hide_render` 父级载具/滑轮、道具陷地与单网格自穿 Guard H 均为 `0 CLIP, 0 FLOOR PEN, 0 TWITCH`）；
   - 2. 11 项必需肢体网格完整非隐藏 + 完整关节球 + 纯旋转 IK，0 脱节、0 空集合；
   - 3. `>=1080p`、`W×2H` (`vstack_2h`) 原片在上白模在下对比视频、无损原音频拷贝、精准黑边；
   - 4. 站位/朝向/遮挡/动静分离与原片逐拍一致；
   - 5. **色卡与渲染后必检重做铁律**：**全部角色胸贴（`胸口面片`）与眼睛（`眼睛面片`）纯白 `ROLE_MARKER_WHITE`，身前交互道具明黄 `PROP_FRONT_YELLOW`，全部人物（含群演）用红/蓝/绿/黄/紫五色**；包内含 `<0.1mm` 实测 `meta/reconstruction_report.json`，输出 `PACK_AND_CHECK_OK` 与 `QA_COMPARE_OK`；**每一条视频（全组别 G1–G4 零豁免！）渲染完必须由独立零上下文视觉裁判 `visual_critic_judge.py` 逐张核验 `final_verify_*.jpg` 与 `3×` 特写，发现任何问题自动打回重做直至 `VISUAL_CRITIC_PASS`（最多 2 轮视觉返工，超限自动进 `quarantine`）！**
RULES_EOF
cp -f /root/.gemini/config/GEMINI.md /data/workspaces/AGENTS.md
cp -f /root/.gemini/config/GEMINI.md /data/workspaces/CLAUDE.md
cp -f /root/.gemini/config/GEMINI.md /root/.claude/CLAUDE.md
cp -f /root/.gemini/config/GEMINI.md /root/.codex/AGENTS.md

SETTINGS_FILE="/root/.gemini/antigravity-cli/settings.json"
python3 - "$SETTINGS_FILE" "$GEMINI_KEY" <<'PY'
import json, os, sys
settings_path, api_key = sys.argv[1], sys.argv[2]
cfg = {}
if os.path.isfile(settings_path):
    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        cfg = {}

cfg.update({
    "agentMode": "auto",
    "toolPermission": "always-proceed",
    "artifactReviewPolicy": "always-proceed",
    "allowNonWorkspaceAccess": True,
    "useG1Credits": True,
    "notifications": False,
    "showTips": False,
    "showFeedbackSurvey": False,
})
if api_key:
    cfg["modelProvider"] = "gemini"
else:
    cfg.pop("modelProvider", None)

os.makedirs(os.path.dirname(settings_path), exist_ok=True)
with open(settings_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PY

echo "=== [4/5] Configuring Isolated Per-Command Static ISP Proxy ==="
EFFECTIVE_PROXY="$STATIC_PROXY"

# If running in mainland China (e.g. AutoDL) with both transit_proxy and static_proxy:
# spin up a local pure-Python chain relay 127.0.0.1:18080 -> transit_proxy -> static_proxy!
if [[ -n "$TRANSIT_PROXY" && -n "$STATIC_PROXY" ]]; then
  pkill -f "pproxy.*18080" 2>/dev/null || true
  nohup python3 -m pproxy -l "http://127.0.0.1:18080" -r "${TRANSIT_PROXY}__${STATIC_PROXY}" \
    >/tmp/pproxy_${SLOT}.log 2>&1 &
  sleep 1.5
  EFFECTIVE_PROXY="http://127.0.0.1:18080"
  echo "Started local chain-proxy 127.0.0.1:18080 -> Transit -> Dedicated Static ISP"
fi

ENV_FILE="${SLOT_DIR}/worker_env.sh"
cat > "$ENV_FILE" <<EOF
export HOSTNAME="${FIXED_HOSTNAME}"
export PATH="/usr/local/bin:/root/.local/bin:\$PATH"
export NO_PROXY="localhost,127.0.0.1,::1"
export no_proxy="localhost,127.0.0.1,::1"
EOF

if [[ -n "$EFFECTIVE_PROXY" ]]; then
  cat >> "$ENV_FILE" <<EOF
export HTTPS_PROXY="${EFFECTIVE_PROXY}"
export HTTP_PROXY="${EFFECTIVE_PROXY}"
export https_proxy="${EFFECTIVE_PROXY}"
export http_proxy="${EFFECTIVE_PROXY}"
EOF
fi

if [[ -n "$GEMINI_KEY" ]]; then
  cat >> "$ENV_FILE" <<EOF
export GEMINI_API_KEY="${GEMINI_KEY}"
EOF
fi
if [[ -n "$ANTHROPIC_KEY" ]]; then
  cat >> "$ENV_FILE" <<EOF
export ANTHROPIC_API_KEY="${ANTHROPIC_KEY}"
EOF
fi
if [[ -n "$ANTHROPIC_BASE_URL" ]]; then
  cat >> "$ENV_FILE" <<EOF
export ANTHROPIC_BASE_URL="${ANTHROPIC_BASE_URL}"
EOF
fi
if [[ -n "$OPENAI_KEY" ]]; then
  cat >> "$ENV_FILE" <<EOF
export OPENAI_API_KEY="${OPENAI_KEY}"
export CODEX_API_KEY="${OPENAI_KEY}"
EOF
fi
if [[ -n "$OPENAI_BASE_URL" ]]; then
  cat >> "$ENV_FILE" <<EOF
export OPENAI_BASE_URL="${OPENAI_BASE_URL}"
EOF
fi
chmod 600 "$ENV_FILE"

cat > /usr/local/bin/wm-keyring-up <<EOF
# Ensure headless D-Bus + unlocked gnome-keyring-daemon are alive so OAuth tokens
# persist via standard Freedesktop Secret Service across container ID changes.
# V11.4: Serialized with flock + atomic env-file write so 6 concurrent agy-worker
# processes launching simultaneously NEVER race or corrupt /tmp/wm_dbus_${SLOT}.env!
KEYRING_DIR="\${HOME:-/root}/.local/share/keyrings"
mkdir -p "\$KEYRING_DIR"
chmod 700 "\$KEYRING_DIR"
DBUS_ENV_FILE="/tmp/wm_dbus_${SLOT}.env"
LOCK_FILE="/tmp/wm_keyring_${SLOT}.lock"
(
  flock -w 15 200 || true
  if [[ ! -f "\$KEYRING_DIR/default" ]]; then
    printf 'login' > "\$KEYRING_DIR/default"
  fi
  if [[ ! -f "\$KEYRING_DIR/login.keyring" ]]; then
    cat > "\$KEYRING_DIR/login.keyring" <<'KR'
[keyring]
display-name=login
ctime=1700000000
mtime=0
lock-on-idle=false
lock-after=false
KR
    chmod 600 "\$KEYRING_DIR/login.keyring" || true
  fi
  if [[ -f "\$DBUS_ENV_FILE" ]]; then
    source "\$DBUS_ENV_FILE" || true
  fi
  if [[ -z "\${DBUS_SESSION_BUS_ADDRESS:-}" ]] || ! kill -0 "\${DBUS_SESSION_BUS_PID:-0}" 2>/dev/null; then
    if command -v dbus-launch >/dev/null 2>&1; then
      TMP_ENV="\${DBUS_ENV_FILE}.tmp.\$\$"
      dbus-launch --sh-syntax > "\$TMP_ENV"
      mv -f "\$TMP_ENV" "\$DBUS_ENV_FILE"
      source "\$DBUS_ENV_FILE"
    fi
  fi
  if command -v gnome-keyring-daemon >/dev/null 2>&1 && ! pgrep -x gnome-keyring-d >/dev/null 2>&1; then
    eval "\$(printf '' | gnome-keyring-daemon --unlock --components=secrets 2>/dev/null || true)"
  fi
) 200>"\$LOCK_FILE"
if [[ -f "\$DBUS_ENV_FILE" ]]; then
  source "\$DBUS_ENV_FILE" || true
fi
EOF
chmod +x /usr/local/bin/wm-keyring-up
# Pre-warm D-Bus + gnome-keyring once before parallel worker pool starts!
source /usr/local/bin/wm-keyring-up || true

cat > /usr/local/bin/agy-worker <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "${ENV_FILE}"
source /usr/local/bin/wm-keyring-up

exec /usr/local/bin/agy "\$@"
EOF
chmod +x /usr/local/bin/agy-worker

cat > /usr/local/bin/claude-worker <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "${ENV_FILE}"
source /usr/local/bin/wm-keyring-up
export IS_SANDBOX=1
export DISABLE_AUTOUPDATER=1
export CLAUDE_CODE_EFFORT_LEVEL=high
export CLAUDE_CONFIG_DIR="${SLOT_DIR}/dot_claude"

exec /usr/local/bin/claude "\$@"
EOF
chmod +x /usr/local/bin/claude-worker

cat > /usr/local/bin/codex-worker <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "${ENV_FILE}"
export CODEX_HOME="${SLOT_DIR}/dot_codex"

exec /usr/local/bin/codex "\$@"
EOF
chmod +x /usr/local/bin/codex-worker

echo "=== [5/5] Verifying Dedicated Static Egress IP ==="
if [[ -n "$EFFECTIVE_PROXY" ]]; then
  IP_JSON="$(curl -fsSL --max-time 15 -x "$EFFECTIVE_PROXY" https://ipinfo.io/json || true)"
  if [[ -z "$IP_JSON" ]]; then
    echo "ERROR: Static proxy connectivity check failed via ${EFFECTIVE_PROXY}" >&2
    exit 2
  fi
  echo "Static Proxy Egress Verified: $IP_JSON"
else
  IP_JSON="$(curl -fsSL --max-time 10 https://ipinfo.io/json || true)"
  echo "Direct Egress Info (No Static Proxy configured): $IP_JSON"
fi

# Auto-heal NumPy 1.x + SciPy >=1.16 ABI mismatch & missing GVHMR demo.py runtime packages (`wis3d`/`cherrypy`/`chumpy`)
if command -v python3 >/dev/null 2>&1; then
  if ! python3 -c "import cv2, numpy as np, scipy.sparse; assert int(np.__version__.split('.')[0]) < 2" >/dev/null 2>&1; then
    echo "=== [3b] Auto-healing NumPy/SciPy/OpenCV ABI mismatch (pinning numpy==1.26.4 scipy==1.14.1 opencv-headless==4.11.0.86) ==="
    python3 -m pip uninstall -y --break-system-packages opencv-python >/dev/null 2>&1 || true
    python3 -m pip install -q --no-cache-dir --break-system-packages --no-deps --force-reinstall "numpy==1.26.4" "scipy==1.14.1" "opencv-python-headless==4.11.0.86" || true
  fi
  if [[ -f /opt/GVHMR/hmr4d/utils/body_model/body_model.py ]]; then
    sed -i '/^from turtle import forward$/d' /opt/GVHMR/hmr4d/utils/body_model/body_model.py || true
  fi
  if [[ -f /opt/GVHMR/hmr4d/utils/preproc/relpose/solver_two_view.py ]]; then
    python3 - <<'PYGV' || true
p = "/opt/GVHMR/hmr4d/utils/preproc/relpose/solver_two_view.py"
t = open(p, "r", encoding="utf-8").read()
old = "        Rt = answer.cam2_from_cam1.matrix().astype(np.float32)"
if "getattr(answer" not in t and old in t:
    new = '        if answer is None or getattr(answer, "cam2_from_cam1", None) is None:\n            return np.eye(4)\n' + old
    open(p, "w", encoding="utf-8").write(t.replace(old, new, 1))
PYGV
  fi
  if [[ -d /opt/GVHMR ]] && ! python3 -c "import wis3d, chumpy, cherrypy, pycolmap" >/dev/null 2>&1; then
    echo "=== [3c] Auto-installing missing GVHMR demo.py helpers (wis3d, cherrypy, chumpy, pycolmap) ==="
    python3 -m pip install -q --no-cache-dir --break-system-packages cherrypy tensorboardX "matplotlib<3.10" pycolmap transforms3d six || true
    python3 -m pip install -q --no-cache-dir --break-system-packages --no-deps --no-build-isolation wis3d chumpy || true
    python3 -m pip install -q --no-cache-dir --break-system-packages --no-deps --force-reinstall "numpy==1.26.4" "scipy==1.14.1" "opencv-python-headless==4.11.0.86" || true
  fi
  # Patch legacy chumpy (Python 3.11+ inspect.getargspec & NumPy >=1.24 scalar aliases) across ANY site/dist-packages path
  python3 - <<'PYCH' || true
import importlib.util, pathlib
spec = importlib.util.find_spec("chumpy")
if spec and spec.submodule_search_locations:
    ch_dir = pathlib.Path(list(spec.submodule_search_locations)[0])
    ch_py = ch_dir / "ch.py"
    if ch_py.is_file():
        txt = ch_py.read_text(encoding="utf-8", errors="replace")
        if "inspect.getargspec" in txt:
            ch_py.write_text(txt.replace("inspect.getargspec", "inspect.getfullargspec"), encoding="utf-8")
    init_py = ch_dir / "__init__.py"
    if init_py.is_file():
        old = "from numpy import bool, int, float, complex, object, unicode, str, nan, inf"
        new = "import builtins as _b; bool, int, float, complex, object, str, unicode = _b.bool, _b.int, _b.float, _b.complex, _b.object, _b.str, _b.str; from numpy import nan, inf"
        itxt = init_py.read_text(encoding="utf-8", errors="replace")
        if old in itxt:
            init_py.write_text(itxt.replace(old, new), encoding="utf-8")
PYCH
fi

# Install cgroup-aware /usr/local/bin/blender wrapper (Blender uses Intel TBB and IGNORES OMP_NUM_THREADS,
# spawning 120+ OS threads per process on EPYC hosts and triggering 58%+ Linux CFS throttling!).
if [[ -L /usr/local/bin/blender ]]; then
  _REAL_BL="$(readlink -f /usr/local/bin/blender)"
  if [[ -x "${_REAL_BL}" && "${_REAL_BL}" != "/usr/local/bin/blender" ]]; then
    cat > /usr/local/bin/blender.wrapper.tmp <<WRAP
#!/usr/bin/env bash
has_t=0
for arg in "\$@"; do
  case "\$arg" in
    -t|--threads|-t[0-9]*|--threads=*) has_t=1; break ;;
    --) break ;;
  esac
done
if [[ "\$has_t" -eq 0 ]]; then
  tcap="\${WM_BLENDER_THREADS:-}"
  if [[ -z "\$tcap" ]]; then
    cg_cpus="\$(nproc 2>/dev/null || echo 4)"
    if [[ -r /sys/fs/cgroup/cpu.max ]]; then
      read -r q p _ < /sys/fs/cgroup/cpu.max
      if [[ "\$q" != "max" ]] && [[ "\${p:-0}" -gt 0 ]] 2>/dev/null; then
        cg_cpus=\$(( (q + p/2) / p ))
      fi
    elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
      q="\$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)"
      p="\$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
      if [[ "\${q:-0}" -gt 0 && "\${p:-0}" -gt 0 ]] 2>/dev/null; then
        cg_cpus=\$(( (q + p/2) / p ))
      fi
    fi
    tcap=\$(( cg_cpus / 3 ))
    [[ "\$tcap" -lt 2 ]] && tcap=2
    [[ "\$tcap" -gt 4 ]] && tcap=4
  fi
  exec "${_REAL_BL}" -t "\$tcap" "\$@"
fi
exec "${_REAL_BL}" "\$@"
WRAP
    chmod +x /usr/local/bin/blender.wrapper.tmp
    mv -f /usr/local/bin/blender.wrapper.tmp /usr/local/bin/blender
    echo "[blender-wrapper] Installed cgroup-aware -t wrapper -> ${_REAL_BL}"
  fi
fi

echo "INIT_WORKER_SLOT_OK slot=${SLOT}"
