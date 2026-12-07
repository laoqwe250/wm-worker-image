#!/usr/bin/env python3
"""
baidu_pan_uploader.py (V12.19 Direct No-Proxy Baidu Netdisk Per-Shot Stream Uploader)

Wraps `tools/baidupcs/BaiduPCS-Go.exe` (v4.0.2+) to stream EACH completed V1.1 white-model
delivery trio (`{shot_id}.zip`, `comparison.mp4`, `{shot_id}.zip.sha256`) directly to
Baidu Netdisk **WITHOUT going through any proxy**:
  - Strips `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY` (upper & lower case) on every call.
  - Enforces `--proxy ""` and `--proxy_hostnames ""` inside isolated `baidupcs_config/pcs_config.json`
    (`BAIDUPCS_GO_CONFIG_DIR`) so system/Clash env vars & IPRoyal static ISP proxies are NEVER touched.
  - Verifies local SHA-256 BEFORE upload, uploads in exact V1.1 order, and checks remote `meta`
    byte sizes (3/3 exact match) AFTER upload.
  - Optional per-shot or root-folder Baidu share link generation (`https://pan.baidu.com/s/...` + 提取码).
  - Optional `--delete-local` deletes heavy local `.zip` & `comparison.mp4` ONLY AFTER remote
    3/3 byte-size verification succeeds, leaving a tiny `.baidu_uploaded.json` receipt + `.sha256`
    marker so repeated runs never waste bandwidth re-downloading completed shots!
  - Atomically maintains `baidu_links.json`, `baidu_links.csv`, and `baidu_links.txt` inside `<out-dir>/`.

SECURITY: Never prints `BDUSS`, `STOKEN`, `PToken`, or raw Cookie strings anywhere!
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

CLUSTER_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = CLUSTER_ROOT / "tools" / "baidupcs" / "BaiduPCS-Go.exe"
DEFAULT_CONFIG_DIR = CLUSTER_ROOT / "baidupcs_config"

_PROXY_ENV_KEYS = (
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SOCKS_PROXY", "FTP_PROXY",
    "http_proxy", "https_proxy", "all_proxy", "no_proxy", "socks_proxy", "ftp_proxy",
)
_FILE_LOCK = threading.Lock()
_DIRECT_LOCK = threading.Lock()
_DIRECT_CONFIGURED_DIRS: set[str] = set()


def find_baidupcs_exe() -> str:
    if DEFAULT_EXE.is_file():
        return str(DEFAULT_EXE)
    for name in ("BaiduPCS-Go", "BaiduPCS-Go.exe"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def direct_pcs_env(config_dir: Path = DEFAULT_CONFIG_DIR) -> dict:
    """Return environment dict with ALL proxy variables stripped and isolated config dir pinned."""
    env = os.environ.copy()
    for k in _PROXY_ENV_KEYS:
        env.pop(k, None)
    cfg_d = Path(config_dir).resolve()
    cfg_d.mkdir(parents=True, exist_ok=True)
    env["BAIDUPCS_GO_CONFIG_DIR"] = str(cfg_d)
    # Force pure UTF-8 output on Windows consoles
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _normalize_remote_dir(remote_path: str) -> str:
    p = "/" + (remote_path or "").replace("\\", "/").strip().strip("/")
    return p if p != "" else "/"


def _run_pcs(
    args: list[str],
    config_dir: Path = DEFAULT_CONFIG_DIR,
    timeout_sec: int = 900,
    exe_path: str = "",
) -> subprocess.CompletedProcess:
    exe = exe_path or find_baidupcs_exe()
    if not exe:
        raise FileNotFoundError(
            f"BaiduPCS-Go.exe not found at {DEFAULT_EXE}. Run installer or place it in tools/baidupcs/."
        )
    return subprocess.run(
        [exe] + args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=direct_pcs_env(config_dir),
        timeout=timeout_sec,
    )


def ensure_direct_config(config_dir: Path = DEFAULT_CONFIG_DIR, exe_path: str = "") -> None:
    """Guarantee BaiduPCS-Go's own `pcs_config.json` has proxy cleared (100% direct upload!)."""
    key = str(Path(config_dir).resolve())
    with _DIRECT_LOCK:
        if key in _DIRECT_CONFIGURED_DIRS:
            return
        _run_pcs(["config", "set", "--proxy", "", "--proxy_hostnames", "", "--enable_https=true"], config_dir=config_dir, timeout_sec=30, exe_path=exe_path)
        # Double-check persisted JSON directly in case CLI omits empty string
        cfg_json = Path(config_dir).resolve() / "pcs_config.json"
        if cfg_json.is_file():
            try:
                doc = json.loads(cfg_json.read_text(encoding="utf-8"))
                if doc.get("proxy") or doc.get("proxy_hostnames"):
                    doc["proxy"] = ""
                    doc["proxy_hostnames"] = ""
                    doc["enable_https"] = True
                    tmp = cfg_json.with_name(f"pcs_config.json.tmp.{os.getpid()}")
                    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(tmp, cfg_json)
            except Exception:
                pass
        _DIRECT_CONFIGURED_DIRS.add(key)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_local_trio(v1_dir: Path, zip_name: str) -> tuple[bool, str, dict]:
    zp = v1_dir / zip_name
    cp = v1_dir / "comparison.mp4"
    sp = v1_dir / f"{zip_name}.sha256"
    for fp in (zp, cp, sp):
        if not fp.is_file():
            return False, f"Missing local file: {fp.name}", {}
    raw = sp.read_text(encoding="utf-8", errors="replace").strip()
    if "  " not in raw:
        return False, f"Invalid two-space sha256 file: {sp.name}", {}
    exp_sha, exp_fn = raw.split("  ", 1)
    if exp_fn.strip() != zip_name:
        return False, f"sha256 filename mismatch: {exp_fn!r} vs {zip_name!r}", {}
    actual = _sha256_file(zp)
    if actual != exp_sha.strip().lower():
        return False, f"Local SHA-256 mismatch: got {actual[:12]}, expected {exp_sha[:12]}", {}
    return True, "ok", {
        "zip_bytes": zp.stat().st_size,
        "comparison_bytes": cp.stat().st_size,
        "sha_bytes": sp.stat().st_size,
        "zip_sha256": actual,
    }


def parse_meta_size(meta_stdout: str) -> int | None:
    """Parse exact byte size from `BaiduPCS-Go meta <path>` output (e.g. `文件大小  12849504, 12.25MB`)."""
    txt = str(meta_stdout or "")
    if any(tok in txt for tok in ("文件不存在", "获取元信息失败", "路径不存在", "error", "errno")):
        # Some normal meta lines don't contain 'error'; check explicitly if 文件大小 exists first
        pass
    m = re.search(r"文件大小\s*[:：]?\s*(\d+)\b", txt)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\bsize\s*[:=]\s*(\d+)\b", txt, re.IGNORECASE)
    if m2:
        return int(m2.group(1))
    return None


def parse_share_output(stdout_text: str) -> tuple[str, str]:
    """Parse `(share_url, extract_pwd)` from `BaiduPCS-Go share set -f ...` output."""
    txt = str(stdout_text or "")
    m_url = re.search(r"(https?://pan\.baidu\.com/s/[A-Za-z0-9_\-]+(?:\?pwd=[A-Za-z0-9]+)?)", txt)
    url = m_url.group(1) if m_url else ""
    pwd = ""
    if "?pwd=" in url:
        pwd = url.split("?pwd=", 1)[1].split("&", 1)[0]
    if not pwd:
        m_pwd = re.search(r"提取码\s*[:：]?\s*([A-Za-z0-9]{4})", txt)
        if m_pwd:
            pwd = m_pwd.group(1)
    if not pwd:
        m_pwd2 = re.search(r"\bpwd\s*[:=]\s*([A-Za-z0-9]{4})", txt, re.IGNORECASE)
        if m_pwd2:
            pwd = m_pwd2.group(1)
    return url, pwd


def check_login(config_dir: Path = DEFAULT_CONFIG_DIR, exe_path: str = "") -> dict:
    """Check whether BaiduPCS-Go is logged in without ever printing BDUSS/STOKEN/cookies."""
    exe = exe_path or find_baidupcs_exe()
    if not exe:
        return {"installed": False, "logged_in": False, "user": "", "direct_proxy": ""}
    ensure_direct_config(config_dir, exe_path=exe)
    pr = _run_pcs(["who"], config_dir=config_dir, timeout_sec=20, exe_path=exe)
    out = (pr.stdout or "") + "\n" + (pr.stderr or "")
    # Example logged-in output: `当前帐号 uid: 123456, 用户名: xxx`
    # Example logged-out output: `当前帐号 uid: 0, 用户名: `
    m_uid = re.search(r"uid\s*[:：]\s*(\d+)", out, re.IGNORECASE)
    m_usr = re.search(r"用户名\s*[:：]\s*([^\r\n,，]*)", out)
    uid = int(m_uid.group(1)) if m_uid else 0
    usr = (m_usr.group(1) or "").strip() if m_usr else ""
    logged_in = uid > 0 and ("未登录" not in out)
    masked = (usr[:2] + "***" + usr[-1:]) if len(usr) >= 4 else ("***" if usr else "")
    return {
        "installed": True,
        "exe": exe,
        "config_dir": str(Path(config_dir).resolve()),
        "logged_in": logged_in,
        "uid_set": uid > 0,
        "user_masked": masked,
        "proxy_mode": "DIRECT (0 proxy)",
    }


def login_with_bduss(
    bduss: str,
    stoken: str = "",
    cookies: str = "",
    config_dir: Path = DEFAULT_CONFIG_DIR,
    exe_path: str = "",
) -> dict:
    """Sign into BaiduPCS-Go using BDUSS (+ optional STOKEN) or full Cookies string (direct, no proxy)."""
    ensure_direct_config(config_dir, exe_path=exe_path)
    cmd = ["login"]
    if cookies.strip():
        cmd += [f"-cookies={cookies.strip()}"]
    else:
        if not bduss.strip():
            raise ValueError("BDUSS cannot be empty")
        cmd += [f"-bduss={bduss.strip()}"]
        if stoken.strip():
            cmd += [f"-stoken={stoken.strip()}"]
    pr = _run_pcs(cmd, config_dir=config_dir, timeout_sec=40, exe_path=exe_path)
    st = check_login(config_dir=config_dir, exe_path=exe_path)
    if not st["logged_in"]:
        # Sanitize output so raw BDUSS is never echoed back on error
        err_line = ((pr.stdout or "") + " " + (pr.stderr or "")).strip()
        if bduss.strip():
            err_line = err_line.replace(bduss.strip(), "<REDACTED>")
        if stoken.strip():
            err_line = err_line.replace(stoken.strip(), "<REDACTED>")
        raise RuntimeError(f"BaiduPCS-Go login failed (rc={pr.returncode}): {err_line[:240]}")
    return st


def create_share_link(
    remote_path: str,
    period_days: int = 7,
    pwd: str = "",
    config_dir: Path = DEFAULT_CONFIG_DIR,
    exe_path: str = "",
) -> tuple[str, str]:
    """Create a Baidu Netdisk share link (`period_days=0` means permanent)."""
    ensure_direct_config(config_dir, exe_path=exe_path)
    rp = _normalize_remote_dir(remote_path)
    cmd = ["share", "set", "--period", str(max(0, int(period_days))), "-f"]
    clean_pwd = re.sub(r"[^A-Za-z0-9]", "", (pwd or "").strip())[:4]
    if len(clean_pwd) == 4:
        cmd += ["-p", clean_pwd]
    cmd.append(rp)
    pr = _run_pcs(cmd, config_dir=config_dir, timeout_sec=45, exe_path=exe_path)
    out = (pr.stdout or "") + "\n" + (pr.stderr or "")
    url, parsed_pwd = parse_share_output(out)
    return url, (parsed_pwd or clean_pwd)


def upload_shot_trio(
    local_v1_dir: Path,
    shot_id: str,
    remote_root: str = "/白模成品交付/wm_v11",
    zip_name: str = "",
    parallel: int = 4,
    retry: int = 3,
    policy: str = "overwrite",
    create_share: bool = False,
    share_period_days: int = 7,
    share_pwd: str = "",
    delete_local_after: bool = False,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    exe_path: str = "",
    out_dir_for_links: Path | None = None,
    critic_score: float | None = None,
    video_duration_sec: float = 0.0,
) -> dict:
    """Verify local V1.1 trio, upload 3 files DIRECT (no proxy!) to Baidu Netdisk in V1.1 order,
    verify remote byte sizes (3/3), optionally create share link, and optionally free local disk."""
    v1 = Path(local_v1_dir).resolve()
    zn = zip_name or f"{shot_id}.zip"
    receipt_path = v1 / ".baidu_uploaded.json"
    if receipt_path.is_file():
        try:
            old = json.loads(receipt_path.read_text(encoding="utf-8"))
            if old.get("ok") and old.get("remote_root") == _normalize_remote_dir(remote_root):
                if out_dir_for_links is not None:
                    upsert_baidu_link_files(Path(out_dir_for_links), old)
                return old
        except Exception:
            pass

    ok_loc, why, sizes = verify_local_trio(v1, zn)
    if not ok_loc:
        return {"ok": False, "shot_id": shot_id, "error": why}

    exe = exe_path or find_baidupcs_exe()
    if not exe:
        return {"ok": False, "shot_id": shot_id, "error": "BaiduPCS-Go.exe not installed"}
    ensure_direct_config(config_dir, exe_path=exe)

    r_root = _normalize_remote_dir(remote_root)
    r_dir = f"{r_root}/data/{shot_id}/v1"
    t0 = time.time()

    # Ensure remote directory hierarchy exists
    _run_pcs(["mkdir", r_dir], config_dir=config_dir, timeout_sec=30, exe_path=exe)

    # Upload strictly in V1.1 order: .zip -> comparison.mp4 -> .zip.sha256 (atomic marker last!)
    files_spec = [
        (v1 / zn, sizes["zip_bytes"]),
        (v1 / "comparison.mp4", sizes["comparison_bytes"]),
        (v1 / f"{zn}.sha256", sizes["sha_bytes"]),
    ]
    par = max(1, min(16, int(parallel)))
    ret = max(1, min(10, int(retry)))
    pol = policy if policy in ("overwrite", "skip", "rsync") else "overwrite"

    for fp, expected_sz in files_spec:
        # BaiduPCS-Go recommends forward slashes on Windows (`C:/...`)
        loc_posix = fp.as_posix()
        cmd = ["upload", "-p", str(par), "--retry", str(ret), "--policy", pol, loc_posix, r_dir]
        pr = _run_pcs(cmd, config_dir=config_dir, timeout_sec=1800, exe_path=exe)
        combined = (pr.stdout or "") + "\n" + (pr.stderr or "")
        if pr.returncode != 0 or any(err_k in combined for err_k in ("未登录", "BDUSS 已过期", "bduss无效")):
            return {
                "ok": False,
                "shot_id": shot_id,
                "remote_dir": r_dir,
                "error": f"Upload failed for {fp.name} (rc={pr.returncode}): {combined[-300:].strip()}",
            }
        # Verify exact remote byte size via `BaiduPCS-Go meta`!
        rm_file = f"{r_dir}/{fp.name}"
        mpr = _run_pcs(["meta", rm_file], config_dir=config_dir, timeout_sec=30, exe_path=exe)
        rm_sz = parse_meta_size((mpr.stdout or "") + "\n" + (mpr.stderr or ""))
        if rm_sz is None or rm_sz != expected_sz:
            return {
                "ok": False,
                "shot_id": shot_id,
                "remote_dir": r_dir,
                "error": f"Remote size verification failed for {fp.name}: local={expected_sz}, remote={rm_sz}",
            }

    share_url, share_code = "", ""
    if create_share:
        try:
            share_url, share_code = create_share_link(
                r_dir, period_days=share_period_days, pwd=share_pwd, config_dir=config_dir, exe_path=exe
            )
        except Exception as exc:
            print(f"[baidu] WARN: Share link failed for '{shot_id}' (files ARE safely uploaded): {exc}", flush=True)

    deleted_local = False
    if delete_local_after:
        try:
            for heavy in (v1 / zn, v1 / "comparison.mp4"):
                if heavy.is_file():
                    heavy.unlink()
            deleted_local = True
        except Exception:
            deleted_local = False

    rec = {
        "ok": True,
        "shot_id": shot_id,
        "zip_name": zn,
        "zip_bytes": sizes["zip_bytes"],
        "comparison_bytes": sizes["comparison_bytes"],
        "zip_sha256": sizes["zip_sha256"],
        "critic_score": critic_score,
        "video_duration_sec": round(float(video_duration_sec or 0.0), 2),
        "remote_root": r_root,
        "remote_dir": r_dir,
        "share_url": share_url,
        "share_pwd": share_code,
        "share_period_days": int(share_period_days) if create_share else None,
        "deleted_local": deleted_local,
        "elapsed_sec": round(time.time() - t0, 1),
        "uploaded_at": time.time(),
        "proxy_mode": "DIRECT",
    }
    try:
        receipt_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass
    if out_dir_for_links is not None:
        upsert_baidu_link_files(Path(out_dir_for_links), rec)
    return rec


def upsert_baidu_link_files(out_dir: Path, entry: dict) -> dict:
    """Thread-safely record one uploaded shot and rewrite `baidu_links.{json,csv,txt}` atomically."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    jp = out / "baidu_links.json"
    cp = out / "baidu_links.csv"
    tp = out / "baidu_links.txt"

    def _aw(p: Path, text: str) -> None:
        tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        try:
            for attempt in range(5):
                try:
                    os.replace(tmp, p)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.04 * (attempt + 1))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    with _FILE_LOCK:
        by_id: dict[str, dict] = {}
        if jp.is_file():
            try:
                old = json.loads(jp.read_text(encoding="utf-8"))
                for it in old.get("items") or []:
                    if it.get("shot_id"):
                        by_id[str(it["shot_id"])] = it
            except Exception:
                pass
        by_id[str(entry["shot_id"])] = entry
        ordered = sorted(by_id.values(), key=lambda x: (-float(x.get("uploaded_at") or 0.0), str(x.get("shot_id") or "")))
        doc = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(ordered),
            "remote_root": entry.get("remote_root", ""),
            "items": ordered,
        }
        _aw(jp, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")

        sio = io.StringIO()
        cw = csv.writer(sio)
        cw.writerow(["shot_id", "zip_bytes", "zip_sha256", "remote_dir", "share_url", "share_pwd", "deleted_local", "elapsed_sec"])
        for it in ordered:
            cw.writerow([
                it.get("shot_id", ""), it.get("zip_bytes", 0), it.get("zip_sha256", ""),
                it.get("remote_dir", ""), it.get("share_url", ""), it.get("share_pwd", ""),
                "1" if it.get("deleted_local") else "0", it.get("elapsed_sec", 0.0),
            ])
        _aw(cp, "\ufeff" + sio.getvalue())

        lines = [
            f"# 百度网盘直连上传成品清单 ({doc['generated_at']})",
            f"# 共 {len(ordered)} 条 | 网盘根目录: {doc['remote_root']} | 模式: 不走代理直连",
            "",
        ]
        for it in ordered:
            mb = round(float(it.get("zip_bytes") or 0) / 1e6, 2)
            sh = it.get("share_url") or "(已上传到网盘目录，未开启单条分享)"
            pw = f"  提取码: {it['share_pwd']}" if it.get("share_pwd") else ""
            lines.append(f"[{it['shot_id']}] {mb} MB | 网盘路径: {it.get('remote_dir', '')}")
            lines.append(f"  链接: {sh}{pw}")
            lines.append("")
        _aw(tp, "\n".join(lines))
    return {"json": str(jp), "csv": str(cp), "txt": str(tp), "count": len(ordered)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Direct no-proxy Baidu Netdisk uploader via BaiduPCS-Go")
    ap.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    ap.add_argument("--status", action="store_true", help="Check BaiduPCS-Go installation & login status (secret-safe)")
    ap.add_argument("--login", action="store_true", help="Interactive login via BDUSS (+ optional STOKEN)")
    ap.add_argument("--bduss", default="", help="Optional non-interactive BDUSS (prefer --login prompt!)")
    ap.add_argument("--stoken", default="", help="Optional STOKEN (recommended for share links)")
    ap.add_argument("--upload-dir", default="", help="Upload a single local data/{shot_id}/v1 directory OR a whole batch root dir")
    ap.add_argument("--remote-root", default="/白模成品交付/wm_v11", help="Target directory inside Baidu Netdisk")
    ap.add_argument("--parallel", type=int, default=4, help="Upload threads per file (default 4)")
    ap.add_argument("--share", action="store_true", help="Generate Baidu share link for each uploaded shot")
    ap.add_argument("--share-root", action="store_true", help="Generate ONE share link for the entire --remote-root folder")
    ap.add_argument("--share-period", type=int, default=0, help="Share link valid days (0 = permanent, 1/7/30; default 0 for --share-root)")
    ap.add_argument("--share-pwd", default="", help="Optional 4-char extraction code")
    ap.add_argument("--delete-local", action="store_true", help="Delete local .zip & comparison.mp4 AFTER 3/3 remote byte-size verification")
    ap.add_argument("--out-dir", default=str(CLUSTER_ROOT / "batch_deliveries" / "r2_synced"), help="Directory to save baidu_links.* / BAIDU_ROOT_SHARE_URL.txt")
    args = ap.parse_args()

    cfg_dir = Path(args.config_dir).resolve()
    if args.login or args.bduss.strip():
        bd = args.bduss.strip()
        sk = args.stoken.strip()
        if not bd:
            print("=== 百度网盘直连登录 (BaiduPCS-Go，不走任何代理) ===")
            print("获取 BDUSS 方法：")
            print("  1. 浏览器打开 https://pan.baidu.com 并登录你的百度账号")
            print("  2. 按 F12 -> 点击顶部 Application(应用) -> 左侧 Cookies -> https://pan.baidu.com")
            print("  3. 找到 BDUSS，双击它的 Value 复制（如需自动生成分享链接，顺便复制 STOKEN）")
            print("  * 支持直接按 Ctrl+V 或鼠标右键粘贴；回车确认后会自动清屏防凭证残留！\n")
            bd = input("请粘贴 BDUSS（或整条 Cookie 字符串）后按回车: ").strip().strip('"').strip("'")
            if bd.lower().startswith("cookie:"):
                bd = bd.split(":", 1)[1].strip()
            if "BDUSS=" in bd and ";" in bd:
                if os.name == "nt":
                    os.system("cls")
                print("已读取 Cookie（已自动清屏），正在直连登录百度网盘（不走代理）...", flush=True)
                st = login_with_bduss("", cookies=bd, config_dir=cfg_dir)
                print("BAIDU_LOGIN_OK:", json.dumps(st, ensure_ascii=False, indent=2))
                return 0
            sk = input("请粘贴 STOKEN（可选，如需自动生成分享链接建议填，直接回车可跳过）: ").strip().strip('"').strip("'")
            if os.name == "nt":
                os.system("cls")
            print("已读取凭证（已自动清屏），正在直连登录百度网盘（不走代理）...", flush=True)
        st = login_with_bduss(bd, stoken=sk, config_dir=cfg_dir)
        print("BAIDU_LOGIN_OK:", json.dumps(st, ensure_ascii=False, indent=2))
        return 0

    if args.status:
        print(json.dumps(check_login(config_dir=cfg_dir), ensure_ascii=False, indent=2))
        return 0

    if args.share_root:
        st = check_login(config_dir=cfg_dir)
        if not st["logged_in"]:
            raise SystemExit("ERROR: 百度网盘尚未登录，请先运行「一键登录百度网盘(BaiduPCS-Go).bat」。")
        r_root = _normalize_remote_dir(args.remote_root)
        _run_pcs(["mkdir", r_root], config_dir=cfg_dir, timeout_sec=30)
        url, pwd = create_share_link(r_root, period_days=args.share_period, pwd=args.share_pwd, config_dir=cfg_dir)
        if not url:
            raise SystemExit(f"ERROR: 未能为 {r_root} 生成分享链接（请确认目录内至少有 1 个文件，且登录时填写了 STOKEN）。")
        out_p = Path(args.out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        fp = out_p / "BAIDU_ROOT_SHARE_URL.txt"
        p_txt = "永久" if args.share_period == 0 else f"{args.share_period} 天"
        fp.write_text(
            f"# 百度网盘总交付目录分享链接 ({time.strftime('%Y-%m-%d %H:%M:%S')}, 有效期: {p_txt})\n"
            f"目录: {r_root}\n链接: {url}\n提取码: {pwd or '(无)'}\n",
            encoding="utf-8",
        )
        print(f"BAIDU_ROOT_SHARE_OK -> {fp}")
        print(f"  链接: {url}" + (f"  提取码: {pwd}" if pwd else ""))
        return 0

    if args.upload_dir.strip():
        st = check_login(config_dir=cfg_dir)
        if not st["logged_in"]:
            raise SystemExit("ERROR: 百度网盘尚未登录，请先运行「一键登录百度网盘(BaiduPCS-Go).bat」。")
        up = Path(args.upload_dir).resolve()
        targets: list[tuple[Path, str]] = []
        if up.name == "v1" and up.parent.is_dir():
            targets.append((up, up.parent.name))
        elif (up / "data").is_dir():
            for sd in sorted((up / "data").iterdir()):
                if (sd / "v1").is_dir():
                    targets.append((sd / "v1", sd.name))
        else:
            for sp in sorted(up.rglob("*.zip.sha256")):
                targets.append((sp.parent, sp.name.replace(".zip.sha256", "")))
        if not targets:
            raise SystemExit(f"No V1.1 .zip.sha256 trios found under {up}")
        ok_cnt = 0
        for v1_d, sid in targets:
            res = upload_shot_trio(
                v1_d, sid, remote_root=args.remote_root, parallel=args.parallel,
                create_share=bool(args.share), share_period_days=args.share_period,
                share_pwd=args.share_pwd, delete_local_after=bool(args.delete_local),
                config_dir=cfg_dir, out_dir_for_links=Path(args.out_dir),
            )
            if res.get("ok"):
                ok_cnt += 1
                print(f"[baidu] ✓ {sid} -> {res['remote_dir']} ({res['elapsed_sec']}s)" + (f" | {res['share_url']}" if res.get("share_url") else ""))
            else:
                print(f"[baidu] ✗ {sid}: {res.get('error')}", file=sys.stderr)
        print(f"BAIDU_UPLOAD_DONE: {ok_cnt}/{len(targets)} succeeded.")
        return 0 if ok_cnt == len(targets) else 2

    print(json.dumps(check_login(config_dir=cfg_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
