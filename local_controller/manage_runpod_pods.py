"""
manage_runpod_pods.py (V12.17 Elastic Multi-GPU Fleet & Standby Slot Rotation Controller: 1..150 Pods)
Zero-Browser One-Command RunPod Cloud GPU Lifecycle Controller:
  - `--status`: Queries RunPod API for credit balance, spendLimit, current $/hr, and active pods.
  - `--list-slots`: Local read-only ($0) inventory of all machine_XX / slot_XX entries (`LIVE`,
                    `STANDBY_READY`, `NEEDS_AUTH`), auth source, and secret-safe 8-char proxy hashes
                    for verifying 1:1 unique Static ISP proxy isolation before batch rotation.
  - `--quota-check`: Audits current RunPod spendLimit & balance, lists ALL >=24GB GPU stock across
                     Secure + Community Cloud, computes max concurrent pods, and writes a ready-to-send
                     RunPod Support GPU Quota Increase ticket (`runpod_quota_ticket.txt`)!
  - `--up N`: Parallel multi-GPU elastic launcher (1..150 pods). Automatically mixes in-stock >=24GB
              GPUs (`RTX PRO 4500 Blackwell`, `A40`, `RTX A6000`, `RTX 4090`, `RTX A5000`, `L40`,
              `L40S`, `RTX 6000 Ada`, `RTX PRO 4000 Blackwell`) so single-SKU shortages never block
              a 3-hour burst! Auto-assigns `slot_01..slot_NN`, updates `cluster_config.json`, and runs
              `deploy_two_machines.py` in parallel (auto-skips bootstrap when `prebaked_image: true`).
  - `--up-machine machine_XX`: Launch + deploy 1 dedicated RunPod pod (`wm-{slot}`) with orphan
                               auto-terminate on Direct TCP SSH or deploy failure.
  - `--down-machine machine_XX`: Backup OAuth slot + terminate ONLY 1 RunPod pod (siblings untouched).
  - `--swap-machine old:new`: Atomic single-pod failover — backs up & terminates `old` FIRST, then
                              launches & deploys fresh standby slot `new` (peak active pods unchanged!).
  - `--down`: Parallel encrypted OAuth slot backup + parallel pod termination to `$0.000/hr`!
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_CFG_FILE_LOCK = threading.Lock()


def _atomic_save_cfg(cfg_path: Path, cfg: dict) -> None:
    """Atomically write cluster_config.json via temp file + os.replace to avoid torn reads/writes."""
    tmp = cfg_path.with_name(f"{cfg_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    payload = json.dumps(cfg, ensure_ascii=False, indent=2) + "\n"
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, cfg_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _raw_proxy_value(m: dict) -> str:
    return (m.get("static_isp_proxy") or m.get("static_isp_socks5") or "").strip()


def _normalize_proxy_for_hash(raw: str) -> str:
    s = (raw or "").strip().rstrip("/")
    if not s:
        return ""
    if "://" in s:
        try:
            u = urllib.parse.urlsplit(s)
            scheme = (u.scheme or "").lower()
            host = (u.hostname or "").lower()
            if host:
                if ":" in host and not host.startswith("["):
                    host = f"[{host}]"
                auth = ""
                if u.username is not None:
                    auth = u.username + (f":{u.password}" if u.password is not None else "") + "@"
                port = f":{u.port}" if u.port is not None else ""
                path = (u.path or "").rstrip("/")
                return f"{scheme}://{auth}{host}{port}{path}"
        except Exception:
            pass
    return s


def proxy_key_sha256(m: dict) -> str:
    """Return full SHA-256 hex digest of a normalized proxy string (empty if none); never exposes credentials."""
    norm = _normalize_proxy_for_hash(_raw_proxy_value(m))
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def proxy_hash8(m: dict) -> str:
    h = proxy_key_sha256(m)
    return h[:8] if h else ""


def active_agy_proxy_hashes(cfg: dict, exclude_names: set[str] | None = None) -> set[str]:
    """Return full SHA-256 proxy digests currently used by live agy OAuth machines."""
    excl = exclude_names or set()
    def_eng = (cfg.get("default_engine") or "agy").strip().lower()
    out: set[str] = set()
    for m in cfg.get("machines") or []:
        name = str(m.get("name") or "")
        if name in excl:
            continue
        if not (m.get("ssh_host") or "").strip():
            continue
        eng = (m.get("engine") or def_eng or "agy").strip().lower()
        has_api = bool((m.get("gemini_api_key") or "").strip())
        if eng == "agy" and not has_api:
            ph = proxy_key_sha256(m)
            if ph:
                out.add(ph)
    return out


def inspect_slot_entry(m: dict, cfg: dict, project_root: Path) -> dict:
    """Inspect a single machine_XX / slot_XX entry without ever returning secrets or proxy URLs."""
    from deploy_two_machines import _tar_auth_score

    name = str(m.get("name") or "")
    slot = str(m.get("slot") or "")
    eng = (m.get("engine") or cfg.get("default_engine") or "agy").strip().lower()
    if eng == "claude":
        has_api = bool((m.get("anthropic_api_key") or "").strip())
    elif eng == "codex":
        has_api = bool((m.get("openai_api_key") or "").strip())
    else:
        has_api = bool((m.get("gemini_api_key") or "").strip())

    tar_path = Path(project_root) / "persisted_slots" / f"{slot}.tar.gz" if slot else Path("")
    kr_bytes, has_tar_creds = _tar_auth_score(tar_path, slot) if slot else (0, False)
    if has_tar_creds:
        auth_source = "slot_tar"
    elif has_api:
        auth_source = "api_key"
    else:
        auth_source = "none"

    is_live = bool((m.get("ssh_host") or "").strip())
    needs_proxy = (eng == "agy") and (not has_api)
    ph_full = proxy_key_sha256(m)
    status = "LIVE" if is_live else ("STANDBY_READY" if auth_source != "none" else "NEEDS_AUTH")
    return {
        "name": name,
        "slot": slot,
        "engine": eng,
        "status": status,
        "auth_source": auth_source,
        "keyring_bytes": int(kr_bytes),
        "has_proxy": bool(ph_full),
        "proxy_hash8": ph_full[:8] if ph_full else "",
        "needs_proxy": needs_proxy,
        "pod_id": str(m.get("pod_id") or ""),
        "pod_name": str(m.get("pod_name") or ""),
    }


def is_slot_standby_ready(
    m: dict,
    cfg: dict,
    active_proxy_set: set[str],
    project_root: Path,
    allow_unproxied: bool = False,
) -> tuple[bool, str]:
    """Check whether machine dict `m` can safely take over as a fresh isolated 1:1 standby slot.
    `active_proxy_set` accepts either full 64-char SHA-256 digests or 8-char proxy_hash8 strings."""
    if (m.get("ssh_host") or "").strip():
        return False, "already_live"
    info = inspect_slot_entry(m, cfg, project_root)
    if info["auth_source"] == "none":
        return False, "missing_auth"
    if info["needs_proxy"]:
        ph_full = proxy_key_sha256(m)
        ph8 = ph_full[:8] if ph_full else ""
        if not ph_full:
            if not allow_unproxied:
                return False, "missing_static_isp_proxy"
        elif ph_full in active_proxy_set or ph8 in active_proxy_set:
            return False, f"duplicate_proxy:{ph8}"
    return True, "ok"


def cmd_list_slots(cfg_path: Path) -> dict:
    """Read-only ($0) inventory of all machine_XX / slot_XX entries with zero secret leakage."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    project_root = cfg_path.parent
    machines = cfg.get("machines") or []
    active_hashes = active_agy_proxy_hashes(cfg)

    slots_out = []
    proxy_groups: dict[str, list[str]] = {}
    for m in machines:
        info = inspect_slot_entry(m, cfg, project_root)
        if info["status"] == "LIVE":
            info["rotatable"] = False
            info["rotate_reason"] = "already_live"
        else:
            ok, reason = is_slot_standby_ready(m, cfg, active_hashes, project_root, allow_unproxied=False)
            info["rotatable"] = ok
            info["rotate_reason"] = reason
        slots_out.append(info)
        ph8 = info["proxy_hash8"]
        if ph8 and info["needs_proxy"]:
            proxy_groups.setdefault(ph8, []).append(info["name"])

    dup_groups = {k: v for k, v in proxy_groups.items() if len(v) > 1}
    summary = {
        "total_slots": len(slots_out),
        "live_count": sum(1 for s in slots_out if s["status"] == "LIVE"),
        "standby_ready_count": sum(1 for s in slots_out if s["status"] == "STANDBY_READY"),
        "standby_rotatable_count": sum(1 for s in slots_out if s["rotatable"]),
        "needs_auth_count": sum(1 for s in slots_out if s["status"] == "NEEDS_AUTH"),
        "duplicate_proxy_groups": dup_groups,
        "slots": slots_out,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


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
    with _CFG_FILE_LOCK:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["runpod_network_volume_id"] = vol["id"]
        cfg["runpod_network_volume_dc"] = vol.get("dataCenterId", datacenter_id)
        _atomic_save_cfg(cfg_path, cfg)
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


def _resolve_gpu_candidates(
    api_key: str,
    gpu_id_override: str,
    cloud_type: str = "SECURE",
    max_price: float = 1.25,
    min_vcpu: int = 16,
    min_memory_gb: int = 32,
) -> list[tuple[str, float, str, str]]:
    if gpu_id_override:
        if cloud_type == "ALL":
            return [
                (gpu_id_override, 0.0, "high", "SECURE"),
                (gpu_id_override, 0.0, "medium", "COMMUNITY"),
            ]
        return [(gpu_id_override, 0.0, "high", "COMMUNITY" if cloud_type == "COMMUNITY" else "SECURE")]
    try:
        return list_in_stock_gpus(
            api_key,
            cloud_type=cloud_type,
            max_price=max_price,
            min_vcpu=max(8, min(16, int(min_vcpu))),
            min_memory_gb=min(32, int(min_memory_gb)),
        )
    except RuntimeError:
        return list_in_stock_gpus(
            api_key, cloud_type=cloud_type, max_price=max_price, min_vcpu=8, min_memory_gb=24
        )


def _terminate_pod_id(api_key: str, pod_id: str) -> None:
    if not pod_id:
        return
    mut = """
    mutation($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    gql(api_key, mut, {"input": {"podId": pod_id}})


def _run_deploy_streaming(cmd: list[str], timeout_sec: int = 600) -> tuple[int, str]:
    """Stream `deploy_two_machines.py` output live line-by-line while capturing text for summary parsing."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except Exception:
            pass

    timer = threading.Timer(float(timeout_sec), _on_timeout)
    timer.daemon = True
    timer.start()
    lines: list[str] = []
    try:
        assert proc.stdout is not None
        for ln in proc.stdout:
            lines.append(ln)
            print(ln, end="", flush=True)
        proc.wait(timeout=15)
    finally:
        timer.cancel()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
    if timed_out.is_set():
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout_sec)
    return int(proc.returncode or 0), "".join(lines)


def _parse_deploy_summary(stdout_text: str) -> list[dict]:
    marker = "=== DEPLOYMENT SUMMARY ==="
    idx = (stdout_text or "").rfind(marker)
    if idx < 0:
        return []
    tail = stdout_text[idx + len(marker):].lstrip()
    if not tail.startswith("["):
        return []
    dec = json.JSONDecoder()
    try:
        obj, _ = dec.raw_decode(tail)
        return obj if isinstance(obj, list) else []
    except Exception:
        return []


def _clear_machine_endpoint(cfg_path: Path, machine_name: str, expected_pod_id: str = "") -> None:
    with _CFG_FILE_LOCK:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for m in cfg.get("machines") or []:
            if m.get("name") == machine_name:
                if expected_pod_id and m.get("pod_id") not in ("", expected_pod_id):
                    break
                m["pod_id"] = ""
                m["pod_name"] = ""
                m["ssh_host"] = ""
                m["ssh_port"] = 22
                break
        _atomic_save_cfg(cfg_path, cfg)


def _launch_one_pod(
    api_key: str,
    idx: int,
    tpl_id: str,
    candidates: list,
    mut: str,
    min_vcpu: int = 16,
    min_memory_gb: int = 32,
    network_volume_id: str = "",
    pod_name_override: str = "",
) -> tuple[int, dict | None, str]:
    m_name = pod_name_override.strip() or f"wm-worker-{idx + 1:03d}"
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
    candidates = _resolve_gpu_candidates(
        api_key,
        gpu_id_override=gpu_id_override,
        cloud_type=cloud_type,
        max_price=max_price,
        min_vcpu=min_vcpu,
        min_memory_gb=min_memory_gb,
    )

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

    with _CFG_FILE_LOCK:
        _atomic_save_cfg(cfg_path, cfg)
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


def cmd_down_machine(
    api_key: str,
    cfg_path: Path,
    machine_name: str,
    skip_backup: bool = False,
) -> bool:
    """Backup OAuth slot & terminate ONLY one machine's RunPod pod (never touches sibling pods!)."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    target = next((m for m in (cfg.get("machines") or []) if m.get("name") == machine_name), None)
    if target is None:
        raise ValueError(f"Machine '{machine_name}' not found in {cfg_path}")

    pod_id = str(target.get("pod_id") or "").strip()
    ssh_host = str(target.get("ssh_host") or "").strip()
    slot = str(target.get("slot") or "")

    if not skip_backup and ssh_host:
        print(f"[{machine_name}] Backing up encrypted slot '{slot}' before termination...", flush=True)
        deployer = cfg_path.parent / "local_controller" / "deploy_two_machines.py"
        if deployer.is_file():
            try:
                subprocess.run(
                    [sys.executable, str(deployer), "--config", str(cfg_path), "--only", machine_name, "--backup-slots"],
                    check=False,
                    timeout=120,
                )
            except subprocess.TimeoutExpired:
                print(
                    f"[{machine_name}] WARN: Slot backup timed out after 120s; proceeding to terminate pod to avoid idle billing.",
                    flush=True,
                )

    if pod_id:
        print(f"[{machine_name}] Terminating single pod {pod_id} (slot={slot})...", flush=True)
        try:
            _terminate_pod_id(api_key, pod_id)
        except Exception as exc:
            # Verify whether the pod is already gone (e.g. preempted/terminated earlier) before clearing state
            try:
                me = get_myself(api_key)
                still_exists = any(p.get("id") == pod_id for p in (me.get("pods") or []))
            except Exception:
                still_exists = True
            if still_exists:
                raise RuntimeError(f"Failed to terminate pod {pod_id} for '{machine_name}': {exc}") from exc
            print(f"[{machine_name}] Pod {pod_id} already absent on RunPod; clearing stale endpoint.", flush=True)
    else:
        print(f"[{machine_name}] No pod_id recorded; clearing local endpoint fields.", flush=True)

    _clear_machine_endpoint(cfg_path, machine_name, expected_pod_id=pod_id)
    print(f"[{machine_name}] Single-pod shutdown complete (siblings untouched).", flush=True)
    return True


def cmd_up_machine(
    api_key: str,
    cfg_path: Path,
    machine_name: str,
    gpu_id_override: str = "",
    cloud_type: str = "SECURE",
    max_price: float = 1.25,
    min_vcpu: int = 16,
    min_memory_gb: int = 32,
    network_volume_id: str = "",
    skip_deploy: bool = False,
    wait_sec: int = 240,
    require_auth: bool = False,
    enforce_unique_proxy: bool = True,
) -> dict:
    """Launch + deploy 1 dedicated RunPod pod (`wm-{slot}`) for `machine_name`.
    Automatically terminates any orphan pod if Direct TCP SSH or deploy fails."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    machines = cfg.get("machines") or []
    m_idx = next((i for i, m in enumerate(machines) if m.get("name") == machine_name), -1)
    if m_idx < 0:
        raise ValueError(f"Machine '{machine_name}' not found in {cfg_path}")
    target = machines[m_idx]
    if (target.get("ssh_host") or "").strip():
        raise RuntimeError(f"Machine '{machine_name}' already has a live ssh_host configured.")

    slot = str(target.get("slot") or (f"slot_{m_idx + 1:02d}" if (m_idx + 1) < 100 else f"slot_{m_idx + 1:03d}"))
    info = inspect_slot_entry(target, cfg, cfg_path.parent)
    if require_auth and info["auth_source"] == "none":
        raise RuntimeError(f"Machine '{machine_name}' ({slot}) has no authenticated slot tar or API key.")
    if enforce_unique_proxy and info["needs_proxy"]:
        ph_full = proxy_key_sha256(target)
        if ph_full and ph_full in active_agy_proxy_hashes(cfg, exclude_names={machine_name}):
            raise RuntimeError(
                f"Anti-ban guard rejected '{machine_name}' ({slot}): proxy hash {ph_full[:8]} "
                "is already active on another live agy OAuth pod!"
            )

    tpl_id = cfg.get("runpod_template_id", "7mfwt2hpqn")
    eff_netvol = (network_volume_id or cfg.get("runpod_network_volume_id") or "").strip()
    candidates = _resolve_gpu_candidates(
        api_key,
        gpu_id_override=gpu_id_override,
        cloud_type=cloud_type,
        max_price=max_price,
        min_vcpu=min_vcpu,
        min_memory_gb=min_memory_gb,
    )
    mut = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        costPerHr
      }
    }
    """
    pod_label = f"wm-{slot}"
    print(
        f"[{machine_name}] Launching single pod '{pod_label}' "
        f"(cloud_type={cloud_type}, max_price=${max_price}/hr, min_vcpu>={min_vcpu}, netvol={eff_netvol or 'none'})...",
        flush=True,
    )
    _, res, err = _launch_one_pod(
        api_key,
        m_idx,
        tpl_id,
        candidates,
        mut,
        min_vcpu=min_vcpu,
        min_memory_gb=min_memory_gb,
        network_volume_id=eff_netvol,
        pod_name_override=pod_label,
    )
    if res is None:
        raise RuntimeError(f"Failed to launch pod for '{machine_name}' ({slot}): {err}")

    pod_id = str(res["id"])
    pod_name = str(res.get("name") or pod_label)
    cost_hr = float(res.get("costPerHr") or 0.0)

    # Wait for Direct TCP SSH (22/tcp); auto-terminate orphan on timeout!
    t0 = time.time()
    ssh_ep: tuple[str, int] | None = None
    while time.time() - t0 < max(10, int(wait_sec)):
        me = get_myself(api_key)
        for p in me.get("pods") or []:
            if p.get("id") == pod_id:
                pod_name = str(p.get("name") or pod_name)
                ssh_ep = extract_direct_ssh(p)
                break
        if ssh_ep is not None:
            break
        time.sleep(5.0)

    if ssh_ep is None:
        print(f"[{machine_name}] Direct TCP SSH timeout ({wait_sec}s) -> terminating orphan pod {pod_id}!", flush=True)
        try:
            _terminate_pod_id(api_key, pod_id)
        except Exception as texc:
            print(f"[{machine_name}] WARN: Orphan terminate error for {pod_id}: {texc}", flush=True)
        raise RuntimeError(f"Pod {pod_id} for '{machine_name}' did not expose Direct TCP SSH within {wait_sec}s (terminated).")

    ip, port = ssh_ep
    with _CFG_FILE_LOCK:
        fresh = json.loads(cfg_path.read_text(encoding="utf-8"))
        for m in fresh.get("machines") or []:
            if m.get("name") == machine_name:
                m["slot"] = m.get("slot") or slot
                m["pod_id"] = pod_id
                m["pod_name"] = pod_name
                m["ssh_host"] = ip
                m["ssh_port"] = int(port)
                break
        _atomic_save_cfg(cfg_path, fresh)

    if info["needs_proxy"] and not info["has_proxy"]:
        print(
            f"[ANTI-BAN WARN] Live agy OAuth slot '{machine_name}' ({slot}) has NO static_isp_proxy configured!",
            flush=True,
        )

    deploy_entry: dict | None = None
    if not skip_deploy:
        time.sleep(6.0)
        deployer = cfg_path.parent / "local_controller" / "deploy_two_machines.py"
        fail_reason = ""
        if not deployer.is_file():
            fail_reason = f"deployer script missing: {deployer}"
        else:
            cmd = [sys.executable, str(deployer), "--config", str(cfg_path), "--only", machine_name]
            if cfg.get("prebaked_image"):
                cmd.append("--skip-bootstrap")
            try:
                rc_dep, dep_out = _run_deploy_streaming(cmd, timeout_sec=600)
            except subprocess.TimeoutExpired:
                rc_dep, dep_out = -1, ""
                fail_reason = "deploy timed out after 600s"
            if not fail_reason:
                summary_rows = _parse_deploy_summary(dep_out)
                deploy_entry = next((r for r in summary_rows if r.get("name") == machine_name), None)
                if rc_dep != 0:
                    fail_reason = f"deploy rc={rc_dep}"
                elif deploy_entry is None:
                    fail_reason = "deploy summary missing machine entry"
                elif deploy_entry.get("status") in ("ERROR", "SKIPPED"):
                    fail_reason = f"deploy status={deploy_entry.get('status')}: {deploy_entry.get('error') or deploy_entry.get('reason') or ''}"
                elif require_auth and not bool(deploy_entry.get("auth_ready")):
                    fail_reason = f"deploy status={deploy_entry.get('status')} (auth_ready=false)"

        if fail_reason:
            print(
                f"[{machine_name}] Deploy failed ({fail_reason}) -> terminating orphan pod {pod_id} & clearing endpoint!",
                flush=True,
            )
            try:
                _terminate_pod_id(api_key, pod_id)
            except Exception as texc:
                print(f"[{machine_name}] WARN: Orphan terminate error for {pod_id}: {texc}", flush=True)
            _clear_machine_endpoint(cfg_path, machine_name, expected_pod_id=pod_id)
            raise RuntimeError(f"Single-pod deploy failed for '{machine_name}' ({slot}): {fail_reason}")

    out = {
        "name": machine_name,
        "slot": slot,
        "pod_id": pod_id,
        "pod_name": pod_name,
        "ssh_host": ip,
        "ssh_port": int(port),
        "cost_per_hr": cost_hr,
        "proxy_hash8": info["proxy_hash8"],
        "auth_ready": bool((deploy_entry or {}).get("auth_ready", False)),
    }
    print(json.dumps({"up_machine": out}, ensure_ascii=False, indent=2), flush=True)
    return out


def cmd_swap_machine(
    api_key: str,
    cfg_path: Path,
    old_name: str,
    new_name: str,
    gpu_id_override: str = "",
    cloud_type: str = "SECURE",
    max_price: float = 1.25,
    min_vcpu: int = 16,
    min_memory_gb: int = 32,
    network_volume_id: str = "",
    skip_backup: bool = False,
    skip_deploy: bool = False,
    wait_sec: int = 240,
    require_auth: bool = True,
    allow_unproxied: bool = False,
) -> dict:
    """Atomic single-pod failover: pre-validates standby `new_name`, backs up & terminates `old_name`
    FIRST (so peak active pod count NEVER increases!), then launches & deploys `new_name`."""
    if old_name == new_name:
        raise ValueError(f"Cannot swap a machine with itself ('{old_name}').")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    machines = cfg.get("machines") or []
    old_m = next((m for m in machines if m.get("name") == old_name), None)
    new_m = next((m for m in machines if m.get("name") == new_name), None)
    if old_m is None:
        raise ValueError(f"Old machine '{old_name}' not found in {cfg_path}")
    if new_m is None:
        raise ValueError(f"Standby machine '{new_name}' not found in {cfg_path}")

    # Include ALL currently active proxies (including old_m's own proxy!) so two accounts never reuse 1 IP.
    active_hashes = active_agy_proxy_hashes(cfg)
    old_ph = proxy_key_sha256(old_m)
    if old_ph:
        active_hashes.add(old_ph)
    ok, reason = is_slot_standby_ready(new_m, cfg, active_hashes, cfg_path.parent, allow_unproxied=allow_unproxied)
    if not ok:
        if not (not require_auth and reason == "missing_auth"):
            raise RuntimeError(f"Standby machine '{new_name}' rejected before swap: {reason}")

    print(
        f"[swap] Starting 1:1 isolated failover: {old_name} ({old_m.get('slot','')}) -> "
        f"{new_name} ({new_m.get('slot','')}) [terminate-first]",
        flush=True,
    )
    cmd_down_machine(api_key, cfg_path, old_name, skip_backup=skip_backup)
    launched = cmd_up_machine(
        api_key,
        cfg_path,
        new_name,
        gpu_id_override=gpu_id_override,
        cloud_type=cloud_type,
        max_price=max_price,
        min_vcpu=min_vcpu,
        min_memory_gb=min_memory_gb,
        network_volume_id=network_volume_id,
        skip_deploy=skip_deploy,
        wait_sec=wait_sec,
        require_auth=require_auth,
        enforce_unique_proxy=True,
    )
    res = {
        "swapped_out": {"name": old_name, "slot": str(old_m.get("slot") or "")},
        "swapped_in": launched,
    }
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return res


def cmd_down(api_key: str, cfg_path: Path, skip_backup: bool) -> None:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not skip_backup and any(m.get("ssh_host") for m in cfg.get("machines", [])):
        print("Backing up encrypted OAuth slots locally in parallel before terminating pods...")
        deployer = cfg_path.parent / "local_controller" / "deploy_two_machines.py"
        subprocess.run([sys.executable, str(deployer), "--config", str(cfg_path), "--backup-slots"], check=False)

    me = get_myself(api_key)
    pods = me.get("pods") or []

    def _term(p):
        print(f"Terminating pod {p['name']} ({p['id']})...", flush=True)
        _terminate_pod_id(api_key, p["id"])

    if pods:
        with ThreadPoolExecutor(max_workers=min(len(pods), 16)) as pool:
            list(pool.map(_term, pods))

    with _CFG_FILE_LOCK:
        fresh = json.loads(cfg_path.read_text(encoding="utf-8"))
        for m in fresh.get("machines", []):
            m["pod_id"] = ""
            m["pod_name"] = ""
            m["ssh_host"] = ""
            m["ssh_port"] = 22
        _atomic_save_cfg(cfg_path, fresh)

    time.sleep(3.0)
    cmd_status(api_key)


def main():
    ap = argparse.ArgumentParser(description="Manage RunPod 1..150 Multi-GPU elastic cluster & 1:1 standby slot rotation via API")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "cluster_config.json"))
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--list-slots", action="store_true", help="List all machine_XX/slot_XX auth status & secret-safe proxy hashes (local read-only, $0)")
    ap.add_argument("--quota-check", action="store_true", help="Audit balance, spendLimit, live GPU stock & generate RunPod quota ticket")
    ap.add_argument("--target-gpus", type=int, default=120, help="Target GPU count for --quota-check calculation")
    ap.add_argument("--up", type=int, default=0, help="Spin up N pods in parallel (1..150) and auto-deploy")
    ap.add_argument("--up-machine", default="", help="Launch + deploy 1 dedicated pod (`wm-{slot}`) for a specific machine_XX (auto-cleans orphans)")
    ap.add_argument("--down-machine", default="", help="Backup slot & terminate ONLY 1 specific machine_XX pod (sibling pods untouched)")
    ap.add_argument("--swap-machine", default="", help="Atomic 1:1 failover `old_machine:new_machine` (backup+terminate old FIRST, then launch+deploy new)")
    ap.add_argument("--require-auth", action="store_true", help="For --up-machine: terminate pod if auth_ready=false after deploy")
    ap.add_argument("--allow-unproxied", action="store_true", help="Allow --swap-machine to pick an agy OAuth slot without static_isp_proxy (NOT recommended)")
    ap.add_argument("--wait-sec", type=int, default=240, help="Direct TCP SSH wait timeout in seconds for --up-machine/--swap-machine")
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
    if args.list_slots:
        cmd_list_slots(cfg_path)
        return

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
    elif args.swap_machine.strip():
        pair = args.swap_machine.strip()
        if ":" not in pair:
            raise SystemExit("`--swap-machine` expects `old_machine:new_machine` (e.g. machine_01:machine_11)")
        old_n, new_n = [x.strip() for x in pair.split(":", 1)]
        cmd_swap_machine(
            api_key,
            cfg_path,
            old_n,
            new_n,
            gpu_id_override=args.gpu,
            cloud_type=args.cloud_type,
            max_price=args.max_price,
            min_vcpu=args.min_vcpu,
            min_memory_gb=args.min_memory,
            network_volume_id=args.network_volume_id.strip(),
            skip_backup=args.skip_backup,
            skip_deploy=args.skip_deploy,
            wait_sec=args.wait_sec,
            require_auth=True,
            allow_unproxied=args.allow_unproxied,
        )
    elif args.up_machine.strip():
        cmd_up_machine(
            api_key,
            cfg_path,
            args.up_machine.strip(),
            gpu_id_override=args.gpu,
            cloud_type=args.cloud_type,
            max_price=args.max_price,
            min_vcpu=args.min_vcpu,
            min_memory_gb=args.min_memory,
            network_volume_id=args.network_volume_id.strip(),
            skip_deploy=args.skip_deploy,
            wait_sec=args.wait_sec,
            require_auth=args.require_auth,
        )
    elif args.down_machine.strip():
        cmd_down_machine(api_key, cfg_path, args.down_machine.strip(), skip_backup=args.skip_backup)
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
