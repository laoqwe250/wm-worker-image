---
name: agy-anti-downgrade
description: >-
  Antigravity (AGY) 2026 anti-downgrade, anti-context-bloat, and silent-degradation guard skill.
  Prevents LLM reasoning collapse, prompt-cache wipes, silent fallbacks, symptom-patching loops,
  and unverified "done" claims across local Windows AGY and cloud RTX 4090 multi-machine workers.
  Triggers automatically on multi-step debugging, video production pipelines, repeated failures,
  or whenever strict verification discipline is required.
---

# Antigravity (AGY) 2026 防降智与抗退化工程守卫 (`agy-anti-downgrade`)

本 Skill 与官方开源 [`verification-before-completion`](../verification-before-completion/SKILL.md)、[`systematic-debugging`](../systematic-debugging/SKILL.md) 及 [`pua`](../pua/SKILL.md) 协同生效，专门消灭 Antigravity / Claude / Codex 在长程 3D/代码生产任务中四大真实“降智”根因。

---

## 一、四大真实降智根因与硬性防护铁律

### 1. 防止“中途切档/换模型触发缓存清零假降智”
- **根因**：在同一条长对话中途手动切换思考档位（如 `High ⇄ Medium/XHigh`）或切换模型，会导致服务端 Prompt Cache 归零，诱发空思考签名与逻辑断崖式下跌。
- **铁律**：
  - **开局定档不中途硬切**：开工即选定模型与思考档位（日常高频跑量默认 **Gemini 4 Neon @ High/XHigh**；极端疑难空间/物理卡死再用 **Gemini 4 Carbon @ High**）。
  - **一镜一新会话（Context Isolation）**：云端 4090 每条视频用独立 `agy-worker -p` 进程跑完即销毁上下文；本机多条片子或大返工前开新对话，仅带入极简事实摘要（文件路径 + 失败指标），绝不把 20 万 token 失败历史拖进下一条片。

### 2. 防止“静默降级 / Fail-Open 假通过”（Silent Degradation Guard）
- **铁律**：
  - **严禁 `except: pass`** 或吞掉审计/渲染异常返回退出码 `0`。
  - **严禁伪造“已修好”**：任何“已修复/已对齐/无穿模/无抽搐/已完成”声明之前，必须刚跑完真实命令并读取完整输出（遵循 `verification-before-completion` 铁律）；对视频/画面改动，**必须用 `read_file` 亲眼核对刚渲染的对比拼图与 3× 局部特写**，绝不凭脚本退出码 `0` 交片！
  - **严禁盲改环境默认低推理档**：云端 Claude 回退路径强制注入 `CLAUDE_CODE_EFFORT_LEVEL=high`；所有账号严格绑定固定静态住宅 IP，杜绝跳 IP 触发上游隐式风控降级。

### 3. 防止“死磕局部补丁不改根因”（3 次熔断法则）
- **铁律**：同一视觉/几何问题如果 **2 次微调参数仍未根治**，立刻停止打补丁，强制切入根因重构（`systematic-debugging`）：
  - 例如：用 `rot_y=+50°` 侧歪站立骨架假装卧姿 → 再怎么调角度都是“死尸木板”，必须立刻推倒重构为真实趴卧骨盆水平 + 脊柱反弓；
  - 例如：用 `if f < F_GRASP ... else ...` 分段摆茶杯 → 必然跳变，必须改成单条 C² 连续轨迹曲线；
  - 例如：用新写的低位贴边臂绕代替用户指定的第一版挽臂 → 必须直接复原第一版高位交叉臂钩几何。

### 4. 防止“Skill / 上下文膨胀稀释注意力”
- **云端 4090 极简白名单原则**：4090 生产节点**仅预装白模生产与防降智 6 个核心精简 Skill**（`blender-white-model-delivery`、`blender-previs-craft`、`blender-hand-animation`、`agy-anti-downgrade`、`verification-before-completion`、`pua`），绝不往生产 4090 塞入无关的生信/前端/杂项上百个 Skill 污染系统提示词！

---

## 二、开工 & 交片 10 秒防降智自检清单

1. **动工前**：是否看过提亮原片与动捕量化真值？有没有凭印象盲猜站位/姿势/道具形状/相机运动？
2. **报错或翻车后**：是否读完真实报错与视觉对比图定位了**唯一根因**？是否已连续 2 次微调无效需推倒换结构？
3. **交片前**：是否**在本轮刚刚跑完** `audit_alignment_2d --strict`、`audit_blend_redlines --step 1 --strict`、`build_and_check_package`、`qa_compare_motion` 并**亲眼 `read_file` 看过最终对比图 + 3× 特写**确认零穿模、零抽搐、零跳变、动作与背景完全对得上？
