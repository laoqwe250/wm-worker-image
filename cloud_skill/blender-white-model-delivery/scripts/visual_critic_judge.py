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
        "请严格按以下 **6 大维度（每项 0–100 分，任一项 <85 分或出现任一严重缺陷必须判 REJECT！）** 逐帧严审：\n"
        "1. `scene_density`（场景完整度与实心平光质感）：任意镜头（包括特写/过肩镜头）是否有大片空洞深灰背景、缺失厨房/室内布景、或细棍关节球机器人感/塑料高光/粗黑描边？角色是否具备实心人偶体积与独立脚部？\n"
        "2. `depth_order_no_occlusion`（前后景绝对深度顺序与露出关系）：角色有没有被误摆在前景的家具/墙体挡死，或被同伴错误完全遮挡（例如特写中原本应露在旁边的脸被挡没了），或镜头穿墙？\n"
        "3. `action_kinematics_non_treadmill`（全身动态、弯腰起坐与零僵死）：起坐/弯腰/低姿是否用多段脊柱真实做出？任意入画角色是否存在整段 20+ 帧完全静止僵住不动（原片都在动）或原地跑步机假象？\n"
        "4. `hand_contact_and_gestures`（五指手势与严苛物理贴合 —— 重点严查悬空！）：检查 3× 放大图与全镜表——锁喉、搭肩、抓腕、捂嘴、捏下巴、三次快速扇耳光是否真实贴合目标表面（严禁手悬在半空 5–30cm 隔空假装碰触、严禁两手搅缠、严禁捂嘴变成双臂前平伸、严禁捏下巴盖住眼睛面罩）？\n"
        "5. `camera_framing_and_cuts`（机位构图、景别特写与全切镜同步）：每镜景别（特写不能拍成远景小人！）、左右屏站位、正背/侧脸朝向、推拉与**所有细微切镜（含同房间切角度）**是否与原片严丝合缝？\n"
        "6. `redlines_and_polish`（五大红线、交付 1080p 与工程洁净度）：胸贴/眼片纯白、身前道具亮黄、零穿模/陷地/脱节/抽搐、零空集合、且 `audit_blend_redlines.py` 的接触距离审计全绿。\n\n"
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

    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=420)
    verdict = extract_json_verdict(proc.stdout + "\n" + proc.stderr)
    verdict["_critic_engine"] = eng
    verdict["_exit_code"] = proc.returncode
    return verdict


def main():
    ap = argparse.ArgumentParser(description="Independent Zero-Context Adversarial Visual Critic for White-Model QA (Supports Final 1080p QA & Fast 640p Pre-Render Gate 1.5!)")
    ap.add_argument("--qa-dir", default="", help="Directory generated by qa_compare_motion.py (final 1080p gate)")
    ap.add_argument("--preview-dir", default="", help="Directory generated by fast_preview.py (V5.0 fast 640p pre-render gate for G4 Extreme Combat!)")
    ap.add_argument("--audit-json", default="", help="Optional path to audit_blend_redlines JSON")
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

    prompt = build_hostile_critic_prompt(sheets, cu, meta_rep, args.audit_json)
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
