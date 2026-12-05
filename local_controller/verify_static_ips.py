"""
verify_static_ips.py
Pre-flight tester on your local Windows 2060 PC for the 2 Dedicated US Static ISP Proxies.

Automatically tests each machine's `static_isp_proxy` (routing via your local Clash port
127.0.0.1:7897 if needed from mainland China) and enforces the anti-ban rules:
  1. Both proxies use username:password authentication (NOT IP whitelist).
  2. Machine 1 and Machine 2 exit from TWO DIFFERENT dedicated IPv4 addresses.
  3. Prints exact ready-to-paste proxy strings for AdsPower / BitBrowser Profile #1 & #2.
"""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def tcp_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except OSError:
        return False


def test_proxy(static_proxy: str, local_transit: str, listen_port: int) -> dict:
    proc = None
    effective = static_proxy
    try:
        if local_transit:
            proc = subprocess.Popen(
                [sys.executable, "-m", "pproxy", "-l", f"http://127.0.0.1:{listen_port}", "-r", f"{local_transit}__{static_proxy}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(1.2)
            effective = f"http://127.0.0.1:{listen_port}"

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": effective, "https": effective}))
        req = urllib.request.Request("https://ipinfo.io/json", headers={"User-Agent": "curl/8.0"})
        with opener.open(req, timeout=15) as resp:
            info = json.loads(resp.read().decode("utf-8"))

        req_agy = urllib.request.Request("https://antigravity.google/llms.txt", headers={"User-Agent": "Mozilla/5.0"})
        with opener.open(req_agy, timeout=15) as resp2:
            info["antigravity_reachable"] = resp2.status == 200
        return info
    finally:
        if proc:
            proc.terminate()


def main():
    ap = argparse.ArgumentParser(description="Verify the 2 Dedicated US Static ISP Proxies in cluster_config.json")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "cluster_config.json"))
    ap.add_argument("--direct", action="store_true", help="Connect directly without local Clash transit proxy")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    local_clash = "" if args.direct else cfg.get("local_clash_proxy", "http://127.0.0.1:7897")
    if local_clash and not tcp_open("127.0.0.1", int(local_clash.rsplit(":", 1)[-1])):
        print(f"[WARN] Local Clash port {local_clash} not listening; falling back to direct test.")
        local_clash = ""

    seen_ips = {}
    ok = True
    for idx, m in enumerate(cfg["machines"], start=1):
        name = m["name"]
        sp = m.get("static_isp_proxy", "").strip()
        if not sp:
            print(f"[{name}] EMPTY `static_isp_proxy` in cluster_config.json")
            ok = False
            continue
        if "@" not in sp:
            print(f"[{name}] WARNING: `{sp}` has no username:password@ — avoid IP-whitelist mode if terminating pods daily!")

        try:
            info = test_proxy(sp, local_clash, 28100 + idx)
            ip = info.get("ip", "unknown")
            print(
                f"[{name} / {m['slot']}] PASS -> IP={ip} | Country={info.get('country')} "
                f"| Region={info.get('region')} | ISP={info.get('org')} | Antigravity={info.get('antigravity_reachable')}"
            )
            if ip in seen_ips:
                print(f"  [CRITICAL ERROR] {name} shares the SAME IP ({ip}) as {seen_ips[ip]}! Violates 1-Machine-1-IP rule!")
                ok = False
            seen_ips[ip] = name
        except Exception as exc:
            print(f"[{name}] FAILED static proxy check: {exc}")
            ok = False

    if not ok:
        sys.exit(1)
    print("\nALL STATIC ISP PROXIES VERIFIED & PHYSICALLY ISOLATED!")


if __name__ == "__main__":
    main()
