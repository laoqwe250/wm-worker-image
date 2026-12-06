"""
visual_critic_judge.py (V3.0 Zero-Context Adversarial Visual Critic Gate)
Eliminates author confirmation bias by running an INDEPENDENT, ZERO-CONTEXT Hostile Client Reviewer
on the CLAHE-brightened comparison sheets, 3x action close-up crops, and quantitative QA/audit JSONs.

Usage (Cloud 4090 / Local CLI):
  python visual_critic_judge.py --qa-dir <post_export_qa> --audit-json <audit.json> \
      --engine claude|agy|codex [--model ...] --out-json <critic_verdict.json>

  Or --print-prompt-only to print the exact Hostile Client Critic Prompt for Antigravity `invoke_subagent`.

Pass Criteria (STRICT — zero mercy):
  - verdict == "PASS"
  - ALL 6 rubric dimensions >= 85 / 100
  - len(critical_defects) == 0
  Otherwise exits non-zero / returns REJECT with exact frame numbers & actionable repair instructions
  for the autonomous self-repair loop!
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


RUBRIC_KEYS = (
    "scene_density",
    "depth_order_no_occlusion",
    "action_kinematics_non_treadmill",
    "hand_contact_and_gestures",
    "camera_framing_and_cuts",
    "redlines_and_polish",
)


def build_hostile_critic_prompt(
    sheets: list[str],
    closeups_3x: str,
    qa_report_path: str,
    audit_report_path: str = "",
    min_score: int = 85,
) -> str:
    sheet_lines = "\n".join(f"  - `{p}`" for p in sheets)
    cu_line = f"  - `{closeups_3x}`（3倍局部动作/手部/腿部放大对比图）\n" if closeups_3x else ""
    aud_line = f"  - `{audit_report_path}`（三维碰撞红线与分镜量化报告）\n" if audit_report_path else ""
    return (
        "你现在是一位极其挑剔的影视后期制片人兼白模终审质检官（Hostile Client Visual QA Critic）。\n"
        "你**完全不知道**这个白模脚本是怎么写的，你的唯一职责是站在严苛客户视角**找茬打回不合格品**，绝不允许半成品流出！\n\n"
        "请用 `read_file` 逐张仔细检查以下全部图片与量化报告（上半幅暗景原片已自动 LAB-CLAHE 提亮，下半幅为三维白模）：\n"
        f"{sheet_lines}\n"
        f"{cu_line}"
        f"  - `{qa_report_path}`（像素与 CV 追踪对齐量化报告）\n"
        f"{aud_line}\n"
        f"请严格按以下 **6 大维度（V11.8 终审口径，每项 0–100 分；任一项 <{int(min_score)} 分或出现任一严重缺陷必须判 REJECT 并打回重做！）** 逐帧严审：\n"
        "1. `scene_density`（彩色精细 3D 场景、载具/家具造型与柔光体积感）：背景是否为**彩色、多层次、有建筑/地貌细节的 3D 场景**？若出现黑白色、死灰空壳、光秃平墙、粗糙单方盒充数（如光秃方盒代替摩托/家具/树木）、背景与原片风格严重不符或明显穿帮，必须判 REJECT！角色默认采用**平滑哑光球手人偶（`hand_style='ball'`）**，球手是 V11 正规标准绝非缺陷（严禁因没有五指而误判扣分！）。\n"
        "2. `depth_order_no_occlusion`（前后景绝对深度顺序、肢体完整性与人体解剖体态）：\n"
        "   - 角色是否被前景家具/墙体误挡或同伴错位遮挡？\n"
        "   - **严查姿势怪异与假斜躺**：严禁直立人偶整体侧歪 50° 假装躺床（僵尸木板感）；若原片人物在床榻上**斜躺/贵妃卧**，必须**沿床面长度斜向/横向卧姿**、肩线自然倾斜且有支撑臂/抱枕，**严禁垂直床沿像跳水板正趴或脖子笔直像坐在柜台后（违者直接 REJECT！）**；严禁膝肘反向弯折/头颈扭断/不自然僵硬劈叉/双腿悬空穿床！\n"
        "   - **严查肢体缺失与多余杂块**：逐人核对头、颈、躯干、双臂（上臂/前臂/球手）、双腿、双脚、纯白胸贴与眼睛面片是否**完整无缺、无隐身、无脱节浮空、无多余幽灵块**！\n"
        "3. `action_kinematics_non_treadmill`（动作还原、朝向准确、零抽搐零跳变零闪现）：检查 `qa_report.json` 与全片拼图——动作节奏、抬手高度、转头方向、走跑幅度是否同步原片？**一票否决**：\n"
        "   - 躯干/头部正背朝向是否写反（例如 180° 背对变面对）？\n"
        "   - **离镜手部是否胡乱抽搐**：原片手已落出画框底边时，白模手臂必须安静垂于画外，严禁在底边乱抖弹出或出现侧身重影假双臂！\n"
        "   - 镜头是否存在肉眼可见抽搐/来回抖动？角色头部、手臂或身体是否跳来跳去/前后景深泵动？**严查 `[CUT]` 切镜帧及其前后 1–2 帧**（严禁切镜后首帧突然抽搐/瞬移一下，或非切镜帧头部单帧瞬转 >18°！）\n"
        "   - **背景群演走位方向、密度与场景匹配（一票否决！）**：逐帧对照原片前几秒及全片背景建筑与群演运动轴向——若原片群演是**沿画面两侧前后纵深走过（由远及近/由近及远）**，白模绝不能做成**左右横穿传送带**；若原片是密集宴会/散场人流不断掠肩而过，**仅放 2–3 个远景慢速僵硬路人敷衍直接 REJECT（需 ≥8–10 人错峰穿行）**；若开场/同镜人物出现**前后深度手风琴式来回晃动（Guard J3）**直接 ≤55 分 REJECT！\n"
        "   - **长镜头人物出画/入画是否自然顺滑**（严禁人物在画框边缘突然出现、突然消失、或高速横移弹射进出）？任意入画角色是否僵死不动或原地踩跑步机？\n"
        "4. `hand_contact_and_gestures`（道具真实抓握零浮空、器型与连续轨迹、载具/穿戴物贴合与双人挽臂 —— 重点盯 3× 特写！）：\n"
        "   - **手持道具零浮空/零意念漂移（最高优先级一票否决，违反直接 ≤55 分 REJECT！）**：严查茶碗/咖啡杯/脆饼/食物/手机/水杯在**伸手去拿 → 抓起 → 端持 → 举口饮用 → 放回桌面**的每一个阶段！\n"
        "     - 道具**离开桌面/开始移动前**，球手必须已经贴实道具表面（**严禁手还没到、杯子/茶碗自己从空气中飘过来或放下时自己飘走！**）；\n"
        "     - 全程运动 **及静止举持** 中球手与道具/杯把之间**绝不允许出现肉眼可见的背景空气缝（V12.8 Guard K1+K2 硬红线：必须 ≤6.0mm 紧贴随动！严禁静止悬空！）**；\n"
        "     - **饮用高度与伸手过渡**：喝茶/喝咖啡时杯沿必须**真正举到嘴边高度**（**停在胸口/肚子假喝直接 REJECT！**）；伸手去拿道具的过渡段必须自然低弧滑入（**严禁前臂突然上弹到喉咙“劈掌”！**）；多人场景中持明黄杯/碗的主角若也用黄色导致手杯糊成一团难以辨认握持，应扣分提示换对比色（如蓝/红/绿/紫）；\n"
        "     - 若原片是从柜台/桌面**拿取新物品**（或双手交互取食），白模必须还原真实伸手拿取过程，严禁凭空浮在手边！\n"
        "     - 器型是否与原片一致（如无把中式宽口茶碗 vs 有把咖啡杯）？\n"
        "   - **载具骑行与脚部穿戴物（摩托/单车/轮滑鞋/座椅等）**：骑手骨盆与双腿是否自然跨坐于车座/车身/车轮**外侧**（严禁腿直穿车身车轮）？轮滑鞋/滑板是否紧贴脚底且轮底高于路面（严禁陷地、脱节丢在原地或左右互穿）？\n"
        "   - **双人挽臂/搭肩/抓腕/扇脸等近身接触**：若原片为挽臂，必须呈现清晰扣紧的**高位交叉臂钩**（A 臂外拱留臂弯、B 前臂与球手清晰抬在 A 肘窝正前方高位；**底边贴靠假挽或隔空分离直接 ≤55 分 REJECT！**）；所有接触表面间距贴实且 0 穿模。\n"
        "5. `camera_framing_and_cuts`（机位景别、构图留白、全员入画、宽银幕黑边与全切镜同步）：每镜景别、主角头顶留白（严禁切头顶）、左右站位、正背/侧脸朝向、宽银幕上下黑边（如 `132px`）及全部切镜帧号是否与原片严丝合缝？**一票否决（防丢人！）**：若原片中某主角/对手清晰在画内（例如双人/三人近景右侧人物），白模却把该人整个人丢出画外、只剩空气或半截孤立手臂伸入画边，**必须判 CRITICAL REJECT（≤55 分）**！\n"
        "6. `redlines_and_polish`（六大红线与色卡铁律）：全员胸贴（`胸口面片`）与眼睛（`眼睛面片`）纯白、身前交互道具明黄、全部人物（含群演）用红/蓝/绿/黄/紫五色、零穿模（含中途显隐载具与父级/约束动态物体）/零陷地/零胳膊分离/零抽搐、零空集合且 `audit_blend_redlines.py` 全绿。\n\n"
        "请**只输出一个严格合法的 JSON 对象**（不要输出多余解释文字）：\n"
        "```json\n"
        "{\n"
        '  "verdict": "PASS" | "REJECT",\n'
        '  "scores": {\n'
        '    "scene_density": 0,\n'
        '    "depth_order_no_occlusion": 0,\n'
        '    "action_kinematics_non_treadmill": 0,\n'
        '    "hand_contact_and_gestures": 0,\n'
        '    "camera_framing_and_cuts": 0,\n'
        '    "redlines_and_polish": 0\n'
        "  },\n"
        '  "critical_defects": [\n'
        '    {"frames": "F013-F019", "severity": "CRITICAL", "issue": "具体视觉问题", "exact_fix": "明确三维修改指令"}\n'
        "  ],\n"
        '  "summary": "一句话客观终审结论"\n'
        "}\n"
        "```\n"
    )


def extract_json_verdict(raw_text: str) -> dict:
    """Robustly parse strict JSON verdict from CLI stdout (handles JSONL streams from agy/claude/codex)."""
    # First try unwrapping outer CLI JSON wrapper (e.g. Claude `--output-format json` puts model text in `result`)
    candidates = [raw_text]
    for line in raw_text.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    if "verdict" in obj and "scores" in obj:
                        return obj
                    for key in ("result", "response", "text", "content", "message"):
                        v = obj.get(key)
                        if isinstance(v, str):
                            candidates.append(v)
                        elif isinstance(v, dict) and isinstance(v.get("content"), str):
                            candidates.append(v["content"])
            except Exception:
                pass

    for txt in reversed(candidates):
        # Extract fenced ```json ... ``` or outermost {...} containing "verdict"
        for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.S):
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and "verdict" in obj:
                    return obj
            except Exception:
                pass
        idx = txt.rfind('"verdict"')
        if idx != -1:
            start = txt.rfind("{", 0, idx)
            end = txt.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(txt[start : end + 1])
                    if isinstance(obj, dict) and "verdict" in obj:
                        return obj
                except Exception:
                    pass

    return {
        "verdict": "REJECT",
        "scores": {k: 0 for k in RUBRIC_KEYS},
        "critical_defects": [{"frames": "ALL", "severity": "CRITICAL", "issue": "Critic output could not be parsed as JSON", "exact_fix": "Re-run critic and inspect sheets manually"}],
        "summary": "Unparseable critic response",
    }


def evaluate_verdict(v: dict, min_score: int = 85) -> tuple[bool, list[str]]:
    reasons = []
    scores = v.get("scores") or {}
    for k in RUBRIC_KEYS:
        sc = int(scores.get(k, 0) or 0)
        if sc < min_score:
            reasons.append(f"{k}={sc}<{min_score}")
    defects = v.get("critical_defects") or []
    crit = [d for d in defects if str(d.get("severity", "CRITICAL")).upper() == "CRITICAL"]
    if crit:
        reasons.append(f"{len(crit)} critical_defect(s)")
    passed = (str(v.get("verdict", "")).upper() == "PASS") and (len(reasons) == 0)
    return passed, reasons


def run_cli_critic(
    engine: str,
    prompt: str,
    cwd: Path,
    model_override: str = "",
    agy_bin: str = "/usr/local/bin/agy-worker",
    claude_bin: str = "/usr/local/bin/claude-worker",
    codex_bin: str = "/usr/local/bin/codex-worker",
) -> dict:
    eng = engine.strip().lower()
    if eng == "claude":
        cmd = [claude_bin, "-p", prompt, "--dangerously-skip-permissions", "--output-format", "json"]
        if model_override:
            cmd += ["--model", model_override]
    elif eng == "codex":
        cmd = [codex_bin, "exec", "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", "--json", "-C", str(cwd)]
        if model_override:
            cmd += ["-m", model_override]
        cmd.append(prompt)
    else:
        cmd = [agy_bin, "-p", prompt, "--dangerously-skip-permissions", "--output-format", "json"]
        if model_override:
            cmd += ["--model", model_override]

    _default_inner = "660" if "xhigh" in str(model_override or "").lower() else "240"
    _inner_tmo = max(120, int(os.environ.get("WM_CRITIC_INNER_TIMEOUT", _default_inner)))
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=_inner_tmo)
    verdict = extract_json_verdict(proc.stdout + "\n" + proc.stderr)
    verdict["_critic_engine"] = eng
    verdict["_exit_code"] = proc.returncode
    return verdict


def main():
    ap = argparse.ArgumentParser(description="Independent Zero-Context Adversarial Visual Critic for White-Model QA (Supports Final 1080p QA & Fast 640p Pre-Render Gate 1.5!)")
    ap.add_argument("--qa-dir", default="", help="Directory generated by qa_compare_motion.py (final 1080p gate)")
    ap.add_argument("--preview-dir", default="", help="Directory generated by fast_preview.py (V5.0 fast 640p pre-render gate for G4 Extreme Combat!)")
    ap.add_argument("--audit-json", default="", help="Optional path to audit_blend_redlines JSON")
    ap.add_argument("--prev-verdict-json", default="", help="Optional previous round verdict JSON (anti-ping-pong: focus on verifying previous critical defects were fixed!)")
    ap.add_argument("--engine", choices=["agy", "claude", "codex"], default="agy", help="CLI engine to run as zero-context critic")
    ap.add_argument("--model", default="", help="Optional critic model override")
    ap.add_argument("--min-score", type=int, default=85, help="Minimum required score per rubric dimension (default 85)")
    ap.add_argument("--out-json", default="", help="Optional path to write critic_verdict.json")
    ap.add_argument("--print-prompt-only", action="store_true", help="Only print the Hostile Critic prompt (e.g. for local subagent)")
    args = ap.parse_args()

    if args.preview_dir:
        prev_dir = Path(args.preview_dir).resolve()
        man_p = prev_dir / "preview_manifest.json"
        if not man_p.is_file():
            raise SystemExit(f"ERROR: preview_manifest.json not found in {prev_dir}")
        rep = json.loads(man_p.read_text(encoding="utf-8"))
        sheets = rep.get("sheets") or sorted(str(p) for p in prev_dir.glob("preview_[0-9]*.jpg"))
        cu = rep.get("closeups_3x_sheet") or (str(prev_dir / "preview_closeups_3x.jpg") if (prev_dir / "preview_closeups_3x.jpg").is_file() else "")
        work_dir = prev_dir
        meta_rep = str(man_p)
    else:
        if not args.qa_dir:
            raise SystemExit("Provide either --qa-dir or --preview-dir.")
        qa_dir = Path(args.qa_dir).resolve()
        qa_rep = qa_dir / "qa_report.json"
        if not qa_rep.is_file():
            raise SystemExit(f"ERROR: qa_report.json not found in {qa_dir}")
        rep = json.loads(qa_rep.read_text(encoding="utf-8"))
        sheets = rep.get("sheets") or sorted(str(p) for p in qa_dir.glob("final_verify_[0-9]*.jpg"))
        cu = rep.get("closeups_3x_sheet") or (str(qa_dir / "final_verify_closeups_3x.jpg") if (qa_dir / "final_verify_closeups_3x.jpg").is_file() else "")
        work_dir = qa_dir
        meta_rep = str(qa_rep)

    prompt = build_hostile_critic_prompt(sheets, cu, meta_rep, args.audit_json, min_score=args.min_score)
    if args.prev_verdict_json and Path(args.prev_verdict_json).is_file():
        prev_txt = Path(args.prev_verdict_json).read_text(encoding="utf-8")[:1600]
        prompt = (
            "【V11.3 返工复检模式（反无休止吹毛求疵守则）】\n"
            "这是返工后的复检！请优先核实上一轮打回的具体 `critical_defects` 是否已彻底修好，且未引入新的严重穿帮（穿模/抽搐/瞬移/黑白背景/僵尸躺/没挽上）。"
            "如果所有严重缺陷均已修好、整体达到交付水准，必须果断判 `PASS`，**禁止为了无关紧要的毫米级细节或主观挑刺反复打回制造死循环！**\n"
            f"上一轮驳回记录：\n```json\n{prev_txt}\n```\n\n"
            + prompt
        )
    if args.preview_dir:
        prompt = (
            "【V5.0 Gate 1.5 640p 渲染前极速预审模式】当前为全片 1080p 渲染前的 640p 关键帧预审拼图，请重点抓出所有构图、景别、站位、朝向、遮挡、背景空洞与手部悬空/姿势错误，以便作者 2 分钟内直接单镜热修，严防浪费 1080p 全片渲染时间！\n\n"
            + prompt
        )
    if args.print_prompt_only:
        print(prompt)
        return

    verdict = run_cli_critic(args.engine, prompt, work_dir, model_override=args.model)
    passed, reasons = evaluate_verdict(verdict, min_score=args.min_score)
    verdict["gate_passed"] = passed
    verdict["gate_fail_reasons"] = reasons
    verdict["mode"] = "pre_render_640p" if args.preview_dir else "final_1080p"

    out_p = Path(args.out_json) if args.out_json else (work_dir / "critic_verdict.json")
    out_p.write_text(json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print("VISUAL_CRITIC_PASS" if passed else "VISUAL_CRITIC_REJECT")
    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
