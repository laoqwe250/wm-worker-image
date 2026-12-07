"""
manage_runpod_pods.py (V11 Elastic Multi-GPU Fleet Controller: 1..150 Pods)
Zero-Browser One-Command RunPod Cloud GPU Lifecycle Controller:
  - `--status`: Queries RunPod API for credit balance, spendLimit, current $/hr, and active pods.
  - `--quota-check`: Audits current RunPod spendLimit & balance, lists ALL >=24GB GPU stock across
                     Secure + Community Cloud, computes max concurrent pods, and writes a ready-to-send
                     RunPod Support GPU Quota Increase ticket (`runpod_quota_ticket.txt`)!
  - `--up N`: Parallel multi-GPU elastic launcher (1..150 pods). Automatically mixes in-stock >=24GB
              GPUs (`RTX PRO 4500 Blackwell`, `A40`, `RTX A6000`, `RTX 4090`, `RTX A5000`, `L40`,
              `L40S`, `RTX 6000 Ada`, `RTX PRO 4000 Blackwell`) so single-SKU shortages never block
              a 3-hour burst! Auto-assigns `slot_01..slot_NN`, updates `cluster_config.json`, and runs
              `deploy_two_machines.py` in parallel (auto-skips bootstrap when `prebaked_image: true`).
  - `--down`: Parallel encrypted OAuth slot backup + parallel pod termination to `$0.000/hr`!
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request


GPU_CANDIDATES_ORDERED = [
    "NVIDIA RTX PRO 4500 Blackwell",
    "NVIDIA GeForce RTX 4090",
    "NVIDIA A40",
    "NVIDIA RTX A6000",
    "NVIDIA RTX A5000",
    "NVIDIA L40",
    "NVIDIA L40S",
    "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA RTX PRO 4000 Blackwell",
    "NVIDIA RTX 4000 Ada Generation",
]


def gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    url = f"https://api.runpod.io/graphql?api_key={api_key}"
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "wm-cluster-controller/11.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


def get_myself(api_key: str) -> dict:
    q = """
    query {
      myself {
        id
        clientBalance
        spendLimit
        currentSpendPerHr
        pods {
          id
          name
          desiredStatus
          costPerHr
          vcpuCount
          memoryInGb
          networkVolumeId
          machine { gpuDisplayName location }
          runtime {
            uptimeInSeconds
            ports { ip isIpPublic privatePort publicPort type }
          }
        }
        networkVolumes {
          id
          name
          size
          dataCenterId
        }
      }
    }
    """
    return gql(api_key, q)["myself"]


def list_in_stock_gpus(
    api_key: str,
    cloud_type: str = "SECURE",
    max_price: float = 1.25,
    min_vcpu: int = 8,
    min_memory_gb: int = 24,
) -> list[tuple[str, float, str, str]]:
    """Returns ranked list of (gpu_id, price_hr, stock_status, cloud_type_used)."""
    q = f"""
    query {{
      gpuTypes {{
        id
        displayName
        memoryInGb
        secureCloud
        communityCloud
        securePrice
        communityPrice
        secLow: lowestPrice(input: {{ gpuCount: 1, secureCloud: true, minMemoryInGb: {int(min_memory_gb)}, minVcpuCount: {int(min_vcpu)} }}) {{
          stockStatus
          uninterruptablePrice
        }}
        commLow: lowestPrice(input: {{ gpuCount: 1, secureCloud: false, minMemoryInGb: {int(min_memory_gb)}, minVcpuCount: {int(min_vcpu)} }}) {{
          stockStatus
          uninterruptablePrice
        }}
      }}
    }}
    """
    gpus = gql(api_key, q)["gpuTypes"]
    available = []
    want_sec = cloud_type in ("SECURE", "ALL")
    want_comm = cloud_type in ("COMMUNITY", "ALL")

    for g in gpus:
        if (g.get("memoryInGb") or 0) < 20:
            continue
        if want_sec and g.get("secureCloud"):
            lp = g.get("secLow") or {}
            stock = (lp.get("stockStatus") or "").lower()
            price = float(lp.get("uninterruptablePrice") or g.get("securePrice") or 99.0)
            if stock in ("high", "medium", "low") and price <= max_price:
                available.append((g["id"], g["displayName"], price, stock, "SECURE"))
        if want_comm and g.get("communityCloud"):
            lp = g.get("commLow") or {}
            stock = (lp.get("stockStatus") or "").lower()
            price = float(lp.get("uninterruptablePrice") or g.get("communityPrice") or 99.0)
            if stock in ("high", "medium", "low") and price <= max_price:
                available.append((g["id"], g["displayName"], price, stock, "COMMUNITY"))

    if not available:
        raise RuntimeError(f"No {cloud_type} >=20GB GPUs <= ${max_price}/hr report stock via API.")

    stock_weight = {"high": 0, "medium": 1, "low": 2}

    def rank(item):
        gid, dname, price, stock, ctype = item
        pref_idx = 99
        for idx, pref in enumerate(GPU_CANDIDATES_ORDERED):
            if pref.lower() in gid.lower() or pref.lower() in dname.lower():
                pref_idx = idx
                break
        # Prefer High-stock preferred GPUs first, then Secure over Community, then price
        return (0 if pref_idx < 99 else 1, stock_weight.get(stock, 3), 0 if ctype == "SECURE" else 1, pref_idx, price)

    available.sort(key=rank)
    return [(gid, price, stock, ctype) for gid, _, price, stock, ctype in available]


def extract_direct_ssh(pod: dict) -> tuple[str, int] | None:
    rt = pod.get("runtime") or {}
    for p in rt.get("ports") or []:
        if p.get("isIpPublic") and p.get("privatePort") == 22 and p.get("type") == "tcp":
            return p["ip"], int(p["publicPort"])
    return None


def cmd_status(api_key: str) -> dict:
    me = get_myself(api_key)
    vols = me.get("networkVolumes") or []
    summary = {
        "account_id": me.get("id", ""),
        "balance_usd": round(float(me.get("clientBalance", 0.0)), 4),
        "spend_limit_per_hr_usd": float(me.get("spendLimit") or 0.0),
        "current_spend_per_hr_usd": round(float(me.get("currentSpendPerHr", 0.0)), 4),
        "pod_count": len(me.get("pods") or []),
        "pods": me.get("pods") or [],
        "network_volume_count": len(vols),
        "network_volumes": vols,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def cmd_list_volumes(api_key: str) -> list[dict]:
    me = get_myself(api_key)
    vols = me.get("networkVolumes") or []
    print(json.dumps({"network_volumes": vols}, ensure_ascii=False, indent=2))
    return vols


def cmd_create_volume(api_key: str, cfg_path: Path, name: str, size_gb: int, datacenter_id: str) -> dict:
    """Create a persistent RunPod Network Volume (~$0.07/GB/mo) for caching V12 model weights & OAuth slots.
    ONLY invoked when the user explicitly passes `--create-volume`."""
    mut = """
    mutation($input: CreateNetworkVolumeInput!) {
      createNetworkVolume(input: $input) {
        id
        name
        size
        dataCenterId
      }
    }
    """
    vol = gql(api_key, mut, {"input": {
        "name": name,
        "size": int(size_gb),
        "dataCenterId": datacenter_id,
    }})["createNetworkVolume"]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["runpod_network_volume_id"] = vol["id"]
    cfg["runpod_network_volume_dc"] = vol.get("dataCenterId", datacenter_id)
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"created_volume": vol, "est_monthly_usd": round(int(size_gb) * 0.07, 2)}, ensure_ascii=False, indent=2))
    return vol


def cmd_quota_check(api_key: str, cfg_path: Path, target_gpus: int = 120) -> None:
    me = get_myself(api_key)
    bal = float(me.get("clientBalance") or 0.0)
    slim = float(me.get("spendLimit") or 0.0)
    avail_sec = list_in_stock_gpus(api_key, "SECURE", max_price=1.35)
    avail_all = list_in_stock_gpus(api_key, "ALL", max_price=1.35)

    avg_price = 0.68
    max_pods_by_spend = int(slim // avg_price) if slim > 0 else 0
    needed_spend_limit = int(target_gpus * 0.95) + 20
    needed_balance_3h = round(target_gpus * avg_price * 3.5, 0)

    print("=== RUNPOD MULTI-GPU FLEET QUOTA & LIVE STOCK AUDIT ===")
    print(f"Account ID       : {me.get('id')}")
    print(f"Current Balance  : ${bal:.2f} (3-hr {target_gpus}-GPU burst needs ~${needed_balance_3h:.0f})")
    print(f"Hourly Spend Cap : ${slim:.0f}/hr (currently fits ~{max_pods_by_spend} mixed GPUs @ ~${avg_price}/hr; {target_gpus} GPUs need >= ${needed_spend_limit}/hr)")
    print(f"In-Stock Secure  : {len(avail_sec)} SKUs | All (Secure+Comm): {len(avail_all)} SKUs")
    for gid, pr, st, ct in avail_all[:12]:
        print(f"  [{ct:9s}] {gid:36s} | ${pr:.2f}/hr | stock={st}")

    ticket = (
        f"Subject: Request GPU Quota & Hourly Spend Limit Increase for Batch 3D Rendering ({target_gpus} GPUs)\n\n"
        f"Hi RunPod Support Team,\n\n"
        f"We are running headless Blender 5.3 EEVEE + CUDA 3D pose estimation batch pipelines "
        f"on Account ID `{me.get('id')}`.\n"
        f"We need to run short 3-hour high-parallel burst batches of ~{target_gpus} single-GPU pods "
        f"(mixing RTX 4090, RTX PRO 4500 Blackwell, A40, RTX A6000, and L40/L40S in Secure/Community Cloud).\n\n"
        f"Please increase our account limits to:\n"
        f"  - Hourly Spend Limit: ${needed_spend_limit}/hr (currently ${slim:.0f}/hr)\n"
        f"  - Max Concurrent Single-GPU Pods: {target_gpus + 20}\n\n"
        f"We will top up sufficient prepaid credits before launching the fleet. Thank you!\n"
    )
    ticket_path = cfg_path.parent / "runpod_quota_ticket.txt"
    ticket_path.write_text(ticket, encoding="utf-8")
    print(f"\nSaved ready-to-paste RunPod Support ticket -> {ticket_path}")
    print("Submit at: https://www.runpod.io/console/user/settings -> Support / Contact Us (usually approved in 1-4 hours).")


def _launch_one_pod(
    api_key: str,
    idx: int,
    tpl_id: str,
    candidates: list,
    mut: str,
    min_vcpu: int = 16,
    min_memory_gb: int = 32,
    network_volume_id: str = "",
) -> tuple[int, dict | None, str]:
    m_name = f"wm-worker-{idx + 1:03d}"
    # Rotate candidate preference slightly on high-stock SKUs to balance across datacenters/GPUs
    high_cnt = sum(1 for c in candidates if c[2] == "high")
    if high_cnt >= 2:
        offset = idx % high_cnt
        ordered = candidates[offset:high_cnt] + candidates[:offset] + candidates[high_cnt:]
    else:
        ordered = candidates

    # Prefer higher vCPU (faster Blender CPU collision solving!) with automatic fallback down to 8 vCPU
    vcpu_tiers = []
    for vc in (int(min_vcpu), 16, 12, 8):
        if vc <= int(min_vcpu) and vc >= 8 and vc not in vcpu_tiers:
            vcpu_tiers.append(vc)
    if not vcpu_tiers:
        vcpu_tiers = [max(4, int(min_vcpu))]

    last_err = ""
    for req_vcpu in vcpu_tiers:
        for gpu_id, price, st, ctype in ordered:
            inp = {
                "cloudType": ctype,
                "gpuCount": 1,
                "gpuTypeId": gpu_id,
                "name": m_name,
                "templateId": tpl_id,
                "containerDiskInGb": 50,
                "volumeMountPath": "/workspace",
                "ports": "22/tcp",
                "startSsh": True,
                "minMemoryInGb": int(min_memory_gb),
                "minVcpuCount": int(req_vcpu),
            }
            if network_volume_id:
                # RunPod binds datacenter & persistent /workspace storage from networkVolumeId (omit volumeInGb)
                inp["networkVolumeId"] = network_volume_id
            else:
                inp["volumeInGb"] = 60
            try:
                res = gql(api_key, mut, {"input": inp})["podFindAndDeployOnDemand"]
                vol_tag = f", netvol={network_volume_id}" if network_volume_id else ""
                print(
                    f"  [OK #{idx + 1:03d}] {res['name']} (id={res['id']}, {ctype} {gpu_id}, "
                    f"min_vcpu>={req_vcpu}, ${res['costPerHr']}/hr{vol_tag})",
                    flush=True,
                )
                return idx, res, ""
            except Exception as exc:
                last_err = f"{ctype} {gpu_id} (vcpu>={req_vcpu}): {exc}"
    return idx, None, last_err


def cmd_up(
    api_key: str,
    cfg_path: Path,
    count: int,
    gpu_id_override: str,
    skip_deploy: bool,
    cloud_type: str = "SECURE",
    max_price: float = 1.25,
    min_vcpu: int = 16,
    min_memory_gb: int = 32,
    network_volume_id: str = "",
) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tpl_id = cfg.get("runpod_template_id", "7mfwt2hpqn")
    eff_netvol = (network_volume_id or cfg.get("runpod_network_volume_id") or "").strip()
    if gpu_id_override:
        if cloud_type == "ALL":
            candidates = [
                (gpu_id_override, 0.0, "high", "SECURE"),
                (gpu_id_override, 0.0, "medium", "COMMUNITY"),
            ]
        else:
            candidates = [(gpu_id_override, 0.0, "high", "COMMUNITY" if cloud_type == "COMMUNITY" else "SECURE")]
    else:
        try:
            candidates = list_in_stock_gpus(
                api_key, cloud_type=cloud_type, max_price=max_price,
                min_vcpu=max(8, min(16, int(min_vcpu))), min_memory_gb=min(32, int(min_memory_gb)),
            )
        except RuntimeError:
            candidates = list_in_stock_gpus(api_key, cloud_type=cloud_type, max_price=max_price, min_vcpu=8, min_memory_gb=24)

    mut = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        costPerHr
      }
    }
    """

    print(
        f"Launching {count} pod(s) in parallel (cloud_type={cloud_type}, max_price=${max_price}/hr, "
        f"target_vcpu>={min_vcpu} fallback->8, netvol={eff_netvol or 'none'}, prebaked={bool(cfg.get('prebaked_image'))})..."
    )
    launched_pairs = []
    with ThreadPoolExecutor(max_workers=min(max(1, count), 12)) as pool:
        futs = [
            pool.submit(
                _launch_one_pod, api_key, i, tpl_id, candidates, mut,
                min_vcpu=min_vcpu, min_memory_gb=min_memory_gb, network_volume_id=eff_netvol,
            )
            for i in range(count)
        ]
        for fut in as_completed(futs):
            idx, res, err = fut.result()
            if res is not None:
                launched_pairs.append((idx, res["id"]))
            else:
                print(f"  [WARN #{idx + 1:03d}] Failed to launch pod: {err}", flush=True)

    launched_pairs.sort(key=lambda x: x[0])
    launched_ids = [pid for _, pid in launched_pairs]
    if not launched_ids:
        raise RuntimeError("Failed to launch ANY pod. Run `--quota-check` to inspect balance/spendLimit/stock.")

    print(f"Launched {len(launched_ids)}/{count} pod(s). Waiting for Direct TCP SSH (22/tcp) ports...")
    t0 = time.time()
    ssh_map = {}
    wait_sec = 300 if count >= 10 else 240
    while time.time() - t0 < wait_sec:
        me = get_myself(api_key)
        for p in me.get("pods") or []:
            if p["id"] in launched_ids:
                ep = extract_direct_ssh(p)
                if ep:
                    ssh_map[p["id"]] = (p["name"], ep[0], ep[1])
        if len(ssh_map) == len(launched_ids):
            break
        time.sleep(5.0)

    if len(ssh_map) < len(launched_ids):
        print(f"WARN: Only {len(ssh_map)}/{len(launched_ids)} pods exposed Direct TCP SSH within {wait_sec}s; proceeding with live pods.")

    base_key = cfg["machines"][0].get("ssh_key_path", str(Path.home() / ".ssh" / "runpod_ed25519"))
    while len(cfg["machines"]) < len(launched_ids):
        n_idx = len(cfg["machines"]) + 1
        slot_label = f"slot_{n_idx:02d}" if n_idx < 100 else f"slot_{n_idx:03d}"
        cfg["machines"].append({
            "name": f"machine_{n_idx:02d}" if n_idx < 100 else f"machine_{n_idx:03d}",
            "pod_id": "",
            "pod_name": "",
            "slot": slot_label,
            "ssh_host": "",
            "ssh_port": 22,
            "ssh_user": "root",
            "ssh_password": "",
            "ssh_key_path": base_key,
            "persist_root": "/workspace/wm_cluster",
            "static_isp_proxy": "",
            "static_isp_socks5": "",
            "transit_proxy": "",
            "engine": cfg.get("default_engine", "agy"),
        })

    live_count = 0
    for idx, pid in enumerate(launched_ids):
        if not cfg["machines"][idx].get("slot"):
            cfg["machines"][idx]["slot"] = f"slot_{idx + 1:02d}" if (idx + 1) < 100 else f"slot_{idx + 1:03d}"
        if pid in ssh_map:
            pname, ip, port = ssh_map[pid]
            cfg["machines"][idx]["pod_id"] = pid
            cfg["machines"][idx]["pod_name"] = pname
            cfg["machines"][idx]["ssh_host"] = ip
            cfg["machines"][idx]["ssh_port"] = port
            live_count += 1

    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {cfg_path} with {live_count} live SSH endpoint(s).")

    unproxied_agy = [
        f"{m['name']}({m['slot']})"
        for m in cfg["machines"][:len(launched_ids)]
        if m.get("ssh_host")
        and (m.get("engine") or cfg.get("default_engine") or "agy") == "agy"
        and not m.get("gemini_api_key", "").strip()
        and not m.get("static_isp_proxy", "").strip()
    ]
    if unproxied_agy:
        print(
            f"[ANTI-BAN WARN] {len(unproxied_agy)} live agy OAuth slot(s) have NO static_isp_proxy configured: "
            f"{', '.join(unproxied_agy[:8])}{'...' if len(unproxied_agy) > 8 else ''}. "
            "Import dedicated 1:1 Static Residential ISP proxies via fingerprint_browser/bulk_import_accounts.py before signing in Google AI Ultra accounts!",
            flush=True,
        )

    if not skip_deploy and live_count > 0:
        time.sleep(6.0)
        deployer = cfg_path.parent / "local_controller" / "deploy_two_machines.py"
        cmd = [sys.executable, str(deployer), "--config", str(cfg_path)]
        if cfg.get("prebaked_image"):
            cmd.append("--skip-bootstrap")
        subprocess.run(cmd, check=True)


def cmd_down(api_key: str, cfg_path: Path, skip_backup: bool) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not skip_backup and any(m.get("ssh_host") for m in cfg.get("machines", [])):
        print("Backing up encrypted OAuth slots locally in parallel before terminating pods...")
        deployer = cfg_path.parent / "local_controller" / "deploy_two_machines.py"
        subprocess.run([sys.executable, str(deployer), "--config", str(cfg_path), "--backup-slots"], check=False)

    me = get_myself(api_key)
    pods = me.get("pods") or []
    mut = """
    mutation($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """

    def _term(p):
        print(f"Terminating pod {p['name']} ({p['id']})...", flush=True)
        gql(api_key, mut, {"input": {"podId": p["id"]}})

    if pods:
        with ThreadPoolExecutor(max_workers=min(len(pods), 16)) as pool:
            list(pool.map(_term, pods))

    for m in cfg.get("machines", []):
        m["pod_id"] = ""
        m["pod_name"] = ""
        m["ssh_host"] = ""
        m["ssh_port"] = 22
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    time.sleep(3.0)
    cmd_status(api_key)


def main():
    ap = argparse.ArgumentParser(description="Manage RunPod 1..150 Multi-GPU elastic cluster via API")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "cluster_config.json"))
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--quota-check", action="store_true", help="Audit balance, spendLimit, live GPU stock & generate RunPod quota ticket")
    ap.add_argument("--target-gpus", type=int, default=120, help="Target GPU count for --quota-check calculation")
    ap.add_argument("--up", type=int, default=0, help="Spin up N pods in parallel (1..150) and auto-deploy")
    ap.add_argument("--gpu", default="", help="Optional explicit RunPod gpuTypeId")
    ap.add_argument("--cloud-type", choices=["SECURE", "COMMUNITY", "ALL"], default="SECURE", help="Use ALL for 100+ burst multi-cloud mixing")
    ap.add_argument("--max-price", type=float, default=1.25, help="Max $/hr per single-GPU pod")
    ap.add_argument("--min-vcpu", type=int, default=16, help="V12.15 preferred minimum vCPU count for fast CPU solving (auto-falls back 16->12->8 if unavailable)")
    ap.add_argument("--min-memory", type=int, default=32, help="Minimum host RAM in GB (default 32)")
    ap.add_argument("--network-volume-id", default="", help="Optional RunPod Network Volume ID mounted at /workspace to cache V12 weights & cut cold boot time (also reads runpod_network_volume_id in cluster_config.json)")
    ap.add_argument("--list-volumes", action="store_true", help="List existing RunPod Network Volumes (read-only, $0)")
    ap.add_argument("--create-volume", default="", help="Explicitly create a persistent RunPod Network Volume with this name (~$0.07/GB/mo) and save its ID to cluster_config.json")
    ap.add_argument("--volume-size-gb", type=int, default=50, help="Size in GB for --create-volume (default 50GB ~= $3.50/mo)")
    ap.add_argument("--volume-dc", default="US-TX-3", help="RunPod datacenterId for --create-volume (e.g. US-TX-3, US-KS-2, US-CA-2)")
    ap.add_argument("--skip-deploy", action="store_true")
    ap.add_argument("--down", action="store_true", help="Backup slots & Terminate all pods to $0.00/hr")
    ap.add_argument("--skip-backup", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    api_key = cfg.get("runpod_api_key", "").strip()
    if not api_key:
        raise SystemExit("`runpod_api_key` is missing in cluster_config.json")

    if args.list_volumes:
        cmd_list_volumes(api_key)
    elif args.create_volume.strip():
        cmd_create_volume(api_key, cfg_path, args.create_volume.strip(), args.volume_size_gb, args.volume_dc.strip())
    elif args.quota_check:
        cmd_quota_check(api_key, cfg_path, target_gpus=args.target_gpus)
    elif args.up > 0:
        cmd_up(
            api_key, cfg_path, args.up, args.gpu, args.skip_deploy,
            cloud_type=args.cloud_type, max_price=args.max_price,
            min_vcpu=args.min_vcpu, min_memory_gb=args.min_memory,
            network_volume_id=args.network_volume_id.strip(),
        )
    elif args.down:
        cmd_down(api_key, cfg_path, args.skip_backup)
    else:
        cmd_status(api_key)


if __name__ == "__main__":
    main()
