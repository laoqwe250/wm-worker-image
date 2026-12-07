"""
deploy_two_machines.py
One-Click Unattended Provisioner for Machine 1 & Machine 2 from your Windows 2060 PC.

What it does automatically over SSH (supports both AutoDL password SSH and RunPod SSH keys):
  1. Packs `cloud_skill/` + `cloud_scripts/` into an in-memory tar.gz with Unix LF (`\n`) line endings.
  2. Uploads to `/opt/wm_cluster` on both cloud RTX 4090 Ubuntu machines in parallel.
  3. Runs `bootstrap_base_image.sh` (installs Blender 5.3.0 Linux x64, FFmpeg, rclone, pproxy, `agy`,
     and verifies NVIDIA EGL hardware rendering).
  4. Runs `init_worker_slot.sh` (`slot_01` + Static ISP #1 on Machine 1; `slot_02` + Static ISP #2 on Machine 2),
     mounting persistent `/workspace` or `/root/autodl-fs` keyrings & `.gemini` config.
  5. Checks whether each machine's `agy-worker` is already authenticated or prints the exact command
     to complete the one-time Remote SSH OAuth sign-in.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import paramiko


TEXT_EXTS = {".sh", ".py", ".md", ".json", ".txt", ".yaml", ".yml"}


def build_lf_bundle(project_root: Path) -> bytes:
    """Create a clean tar.gz converting CRLF -> LF on text/script files so Ubuntu bash never fails."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for folder in ("cloud_skill", "cloud_scripts"):
            src_dir = project_root / folder
            for fp in sorted(src_dir.rglob("*")):
                if "__pycache__" in fp.parts or fp.suffix == ".pyc":
                    continue
                rel = fp.relative_to(project_root).as_posix()
                ti = tarfile.TarInfo(name=rel)
                if fp.is_dir():
                    ti.type = tarfile.DIRTYPE
                    ti.mode = 0o755
                    tf.addfile(ti)
                else:
                    raw = fp.read_bytes()
                    if fp.suffix.lower() in TEXT_EXTS:
                        raw = raw.replace(b"\r\n", b"\n")
                    ti.size = len(raw)
                    ti.mode = 0o755 if fp.suffix in (".sh", ".py") else 0o644
                    tf.addfile(ti, io.BytesIO(raw))
    return buf.getvalue()


def connect_ssh(m: dict) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = {
        "hostname": m["ssh_host"],
        "port": int(m.get("ssh_port", 22)),
        "username": m.get("ssh_user", "root"),
        "timeout": 20,
    }
    key_path = m.get("ssh_key_path", "").strip()
    pwd = m.get("ssh_password", "").strip()
    if key_path:
        kwargs["key_filename"] = str(Path(key_path).expanduser())
    if pwd:
        kwargs["password"] = pwd
    kwargs["banner_timeout"] = 30
    kwargs["auth_timeout"] = 25
    for attempt in range(1, 5):
        try:
            client.connect(**kwargs)
            tr = client.get_transport()
            if tr is not None:
                tr.set_keepalive(30)
            return client
        except Exception:
            if attempt == 4:
                raise
            import time
            time.sleep(2.0)
    return client


def _fast_transfer(client: paramiko.SSHClient, m: dict, direction: str, local_path: Path, remote_path: str) -> None:
    """10-25x faster high-RTT upload/download: uses native OpenSSH `scp` for key-auth hosts,
    falling back to pipelined Paramiko SFTP (256KB chunks) instead of Paramiko's default 32KB stall."""
    scp_bin = shutil.which("scp")
    key_path = (m.get("ssh_key_path") or "").strip()
    pwd = (m.get("ssh_password") or "").strip()
    if scp_bin and key_path and not pwd:
        kp = str(Path(key_path).expanduser())
        user = m.get("ssh_user", "root")
        host = m["ssh_host"]
        port = str(int(m.get("ssh_port", 22)))
        target = f"{user}@{host}:{remote_path}"
        cmd = [
            scp_bin, "-q", "-i", kp, "-P", port,
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=20",
        ]
        cmd += [str(local_path), target] if direction == "put" else [target, str(local_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode == 0:
            return
    # Fallback: pipelined Paramiko SFTP
    sftp = client.open_sftp()
    try:
        if direction == "put":
            with sftp.open(remote_path, "wb") as rf, local_path.open("rb") as lf:
                rf.set_pipelined(True)
                while True:
                    chunk = lf.read(262144)
                    if not chunk:
                        break
                    rf.write(chunk)
        else:
            with sftp.open(remote_path, "rb") as rf, local_path.open("wb") as lf:
                rf.prefetch(sftp.stat(remote_path).st_size)
                while True:
                    chunk = rf.read(262144)
                    if not chunk:
                        break
                    lf.write(chunk)
    finally:
        sftp.close()


def run_remote(client: paramiko.SSHClient, cmd: str, prefix: str) -> tuple[int, str]:
    stdin, stdout, stderr = client.exec_command(cmd, get_pty=False)
    stdin.close()
    out_lines = []
    for line in iter(stdout.readline, ""):
        s = line.rstrip("\r\n")
        print(f"[{prefix}] {s}", flush=True)
        out_lines.append(s)
    err = stderr.read().decode("utf-8", errors="replace").strip()
    if err:
        for el in err.splitlines():
            print(f"[{prefix}][stderr] {el}", flush=True)
        out_lines.append(err)
    rc = stdout.channel.recv_exit_status()
    return rc, "\n".join(out_lines)


def _tar_auth_score(tar_path: Path, slot: str) -> tuple[int, bool]:
    """Return (keyring_bytes, has_cli_creds) inside a slot_XX.tar.gz so --backup-slots never clobbers a signed-in slot with an empty one."""
    if not tar_path.is_file() or tar_path.stat().st_size == 0:
        return 0, False
    kr_len = 0
    has_creds = False
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                nm = m.name.lstrip("./")
                if nm == f"{slot}/keyrings/login.keyring":
                    kr_len = int(m.size)
                elif nm in (
                    f"{slot}/dot_gemini/antigravity-cli/antigravity-oauth-token",
                    f"{slot}/dot_claude/.credentials.json",
                    f"{slot}/dot_codex/auth.json",
                ) and m.size > 10:
                    has_creds = True
                elif nm == f"{slot}/dot_gemini/antigravity-cli/jetski_state.pbtxt" and m.size > 150:
                    has_creds = True
                elif nm == f"{slot}/dot_claude/.claude.json" and m.size > 400:
                    has_creds = True
    except Exception:
        return 0, False
    return kr_len, (kr_len > 180 or has_creds)


def _is_agy_auth_ready(out: str) -> bool:
    """Detect real agy-worker auth success without false-positiving on the echoed prompt word 'READY'."""
    compact = out.replace(" ", "")
    if '"status":"SUCCESS"' in compact:
        return True
    low = out.lower()
    bad_markers = (
        "select login", "authorization code", "accounts.google.com/o/oauth2",
        "please login", "not authenticated", "unauthenticated", "unauthorized",
        "invalid api key", "login required",
    )
    if any(b in low for b in bad_markers):
        return False
    return any(ln.strip() == "READY" for ln in out.splitlines())


def provision_one_machine(
    m: dict,
    bundle_bytes: bytes,
    project_root: Path,
    skip_bootstrap: bool,
    seal_image: bool,
    backup_slots_only: bool,
    force_backup: bool = False,
    reset_auth: bool = False,
    cache_models_to_volume: bool = False,
) -> dict:
    name = m["name"]
    slot = m["slot"]
    if not m.get("ssh_host"):
        return {"name": name, "status": "SKIPPED", "reason": "ssh_host is empty in cluster_config.json"}

    local_slot_dir = project_root / "persisted_slots"
    local_slot_dir.mkdir(parents=True, exist_ok=True)
    local_slot_tar = local_slot_dir / f"{slot}.tar.gz"
    persist_root = (m.get("persist_root") or "/workspace/wm_cluster").strip().rstrip("/")

    client = connect_ssh(m)
    try:
        if backup_slots_only:
            remote_tar = f"/tmp/{slot}_backup.tar.gz"
            rc, _ = run_remote(
                client,
                (
                    f"tar --exclude='*/antigravity/brain/*' --exclude='*/antigravity/conversations/*' "
                    f"--exclude='*/antigravity/scratch/*' --exclude='*/antigravity/cache/*' "
                    f"--exclude='*/antigravity-cli/brain/*' --exclude='*/antigravity-cli/conversations/*' "
                    f"--exclude='*/antigravity-cli/scratch/*' --exclude='*/antigravity-cli/cache/*' "
                    f"--exclude='*/antigravity-cli/log/*' --exclude='*/antigravity-cli/logs/*' "
                    f"--exclude='*/__pycache__/*' --exclude='*.pyc' --exclude='*/dot_claude/projects/*' "
                    f"--exclude='*.mp4' --exclude='*.mkv' --exclude='*.zip' "
                    f"-czf {remote_tar} -C {persist_root}/slots {slot} && ls -lh {remote_tar}"
                ),
                name,
            )
            if rc != 0:
                raise RuntimeError(f"Failed to pack remote slot {persist_root}/slots/{slot}")
            tmp_local_tar = local_slot_dir / f"{slot}.tar.gz.downloading"
            _fast_transfer(client, m, "get", tmp_local_tar, remote_tar)
            run_remote(client, f"rm -f {remote_tar}", name)
            old_kr, old_auth = _tar_auth_score(local_slot_tar, slot)
            new_kr, new_auth = _tar_auth_score(tmp_local_tar, slot)
            if old_auth and (not new_auth) and (not force_backup):
                tmp_local_tar.unlink(missing_ok=True)
                print(
                    f"[{name}] [ANTI-CLOBBER] Refusing to overwrite signed-in {local_slot_tar.name} "
                    f"(local keyring={old_kr}B) with unauthenticated remote slot (remote keyring={new_kr}B). "
                    f"Pass --force-backup to override.",
                    flush=True,
                )
                return {
                    "name": name,
                    "slot": slot,
                    "status": "SKIP_EMPTY_OVERWRITE",
                    "local_keyring_bytes": old_kr,
                    "remote_keyring_bytes": new_kr,
                }
            if local_slot_tar.is_file():
                bak_tar = local_slot_dir / f"{slot}.tar.gz.bak"
                import shutil
                shutil.copy2(local_slot_tar, bak_tar)
            tmp_local_tar.replace(local_slot_tar)
            return {
                "name": name,
                "slot": slot,
                "status": "SLOT_BACKED_UP",
                "local_backup": str(local_slot_tar),
                "keyring_bytes": new_kr,
                "authenticated": new_auth,
            }

        # Fast SHA-256 check: skip uploading ~12MB bundle if pre-baked/previous container already matches!
        bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
        rc_chk, chk_out = run_remote(
            client,
            f"mkdir -p /opt/wm_cluster && [ \"$(cat /opt/wm_cluster/.bundle.sha256 2>/dev/null)\" = \"{bundle_sha}\" ] && echo BUNDLE_MATCH || echo BUNDLE_NEED",
            name,
        )
        need_bundle = "BUNDLE_MATCH" not in chk_out
        if need_bundle:
            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf_tmp:
                tf_tmp.write(bundle_bytes)
                tmp_bundle = Path(tf_tmp.name)
            try:
                _fast_transfer(client, m, "put", tmp_bundle, "/tmp/wm_cluster_bundle.tar.gz")
            finally:
                tmp_bundle.unlink(missing_ok=True)

        # If we have a local opaque Linux slot backup (created on wm-slot-XX), restore it automatically
        # so pods without a $7/mo Network Volume still boot pre-authenticated across any datacenter!
        has_slot_backup = local_slot_tar.is_file() and local_slot_tar.stat().st_size > 0
        if has_slot_backup:
            _fast_transfer(client, m, "put", local_slot_tar, f"/tmp/{slot}_restore.tar.gz")

        # Sync cloud object storage rclone.conf (0-proxy-traffic R2/S3/OSS direct pull+push!) if configured
        rclone_conf_local = project_root / "rclone.conf"
        has_rclone_conf = rclone_conf_local.is_file() and rclone_conf_local.stat().st_size > 0
        if has_rclone_conf:
            raw_rc = rclone_conf_local.read_bytes().replace(b"\r\n", b"\n")
            sftp = client.open_sftp()
            try:
                with sftp.file("/tmp/wm_rclone.conf", "wb") as rf_rc:
                    rf_rc.write(raw_rc)
            finally:
                sftp.close()

        if need_bundle:
            rc, _ = run_remote(
                client,
                f"mkdir -p /opt/wm_cluster && tar -xzf /tmp/wm_cluster_bundle.tar.gz -C /opt/wm_cluster "
                f"&& rm -f /tmp/wm_cluster_bundle.tar.gz && printf '%s\\n' '{bundle_sha}' > /opt/wm_cluster/.bundle.sha256",
                name,
            )
            if rc != 0:
                raise RuntimeError("Failed to unpack /opt/wm_cluster bundle")

        if has_rclone_conf:
            run_remote(
                client,
                "mkdir -p /root/.config/rclone && mv -f /tmp/wm_rclone.conf /root/.config/rclone/rclone.conf && chmod 600 /root/.config/rclone/rclone.conf",
                name,
            )

        if has_slot_backup:
            run_remote(
                client,
                f"mkdir -p {persist_root}/slots && "
                f"[ ! -d {persist_root}/slots/{slot}/dot_gemini ] && tar -xzf /tmp/{slot}_restore.tar.gz -C {persist_root}/slots || true; "
                f"rm -f /tmp/{slot}_restore.tar.gz",
                name,
            )

        if seal_image:
            rc, _ = run_remote(client, "bash /opt/wm_cluster/cloud_scripts/bootstrap_base_image.sh --seal-image", name)
            if rc != 0:
                raise RuntimeError("--seal-image failed")
            return {"name": name, "status": "SEALED"}

        # Determine if install proxy is needed during bootstrap (e.g. AutoDL mainland China)
        install_proxy = m.get("transit_proxy", "").strip() or m.get("static_isp_proxy", "").strip()
        if not skip_bootstrap:
            proxy_arg = f"--proxy {shlex.quote(install_proxy)}" if m.get("transit_proxy", "").strip() else ""
            rc, _ = run_remote(
                client,
                f"bash /opt/wm_cluster/cloud_scripts/bootstrap_base_image.sh {proxy_arg}",
                name,
            )
            if rc != 0:
                raise RuntimeError("bootstrap_base_image.sh exited with non-zero code")

        # Initialize slot + persistent storage + static IP wrapper
        slot_cmd_parts = [
            "bash", "/opt/wm_cluster/cloud_scripts/init_worker_slot.sh",
            "--slot", shlex.quote(m["slot"]),
        ]
        if m.get("persist_root", "").strip():
            slot_cmd_parts += ["--persist-root", shlex.quote(m["persist_root"].strip())]
        if m.get("static_isp_proxy", "").strip():
            slot_cmd_parts += ["--static-proxy", shlex.quote(m["static_isp_proxy"].strip())]
        if m.get("transit_proxy", "").strip():
            slot_cmd_parts += ["--transit-proxy", shlex.quote(m["transit_proxy"].strip())]
        if m.get("gemini_api_key", "").strip():
            slot_cmd_parts += ["--api-key", shlex.quote(m["gemini_api_key"].strip())]
        if m.get("anthropic_api_key", "").strip():
            slot_cmd_parts += ["--anthropic-api-key", shlex.quote(m["anthropic_api_key"].strip())]
        if m.get("anthropic_base_url", "").strip():
            slot_cmd_parts += ["--anthropic-base-url", shlex.quote(m["anthropic_base_url"].strip())]
        if m.get("openai_api_key", "").strip():
            slot_cmd_parts += ["--openai-api-key", shlex.quote(m["openai_api_key"].strip())]
        if m.get("openai_base_url", "").strip():
            slot_cmd_parts += ["--openai-base-url", shlex.quote(m["openai_base_url"].strip())]
        if reset_auth:
            slot_cmd_parts.append("--reset-auth")

        rc, slot_out = run_remote(client, " ".join(slot_cmd_parts), name)
        if rc != 0:
            raise RuntimeError("init_worker_slot.sh failed")

        # Pull private gated V12 SMPL/SMPL-X + GVHMR + VGGT checkpoints straight to fast local NVMe
        # (V12.15: instant seed from RunPod Network Volume /workspace cache if present; one-time mirror back when mounted!)
        v12_models_ready = False
        if has_rclone_conf or cache_models_to_volume:
            _cv_env = "WM_CACHE_MODELS_TO_VOLUME=1 " if cache_models_to_volume else ""
            _, v12_out = run_remote(
                client,
                f"[ -f /opt/wm_cluster/cloud_scripts/pull_private_v12_models.sh ] && "
                f"{_cv_env}bash /opt/wm_cluster/cloud_scripts/pull_private_v12_models.sh || true",
                name,
            )
            v12_models_ready = "V12_PRIVATE_MODELS_READY" in v12_out

        # V12.15 Fast Auth Probe: always probe active primary engine; skip 25s CLI spawn on unconfigured secondary engines!
        primary_eng = (m.get("engine") or "agy").strip().lower()
        agy_ready = False
        if primary_eng in ("agy", "mixed") or m.get("gemini_api_key", "").strip():
            _, agy_out = run_remote(
                client,
                'timeout 25 /usr/local/bin/agy-worker -p "Reply with exactly READY" --output-format json 2>&1 || true',
                name,
            )
            agy_ready = _is_agy_auth_ready(agy_out)

        claude_ready = False
        if primary_eng in ("claude", "mixed") or m.get("anthropic_api_key", "").strip():
            _, claude_out = run_remote(
                client,
                'timeout 25 /usr/local/bin/claude-worker -p "Reply READY" --output-format json 2>&1 || true',
                name,
            )
            claude_ready = '"is_error":false' in claude_out.replace(" ", "") or (
                "READY" in claude_out and "Invalid API key" not in claude_out and "Please run /login" not in claude_out
            )
        else:
            _, c_chk = run_remote(client, 'test -s /root/.claude/.credentials.json && echo CLAUDE_CRED || true', name)
            claude_ready = "CLAUDE_CRED" in c_chk

        _, codex_out = run_remote(
            client,
            'test -s /root/.codex/auth.json -o -n "${OPENAI_API_KEY:-}" && echo CODEX_CRED_PRESENT || echo CODEX_NEEDS_LOGIN',
            name,
        )
        codex_ready = "CODEX_CRED_PRESENT" in codex_out or bool(m.get("openai_api_key", "").strip())

        any_ready = agy_ready or claude_ready or codex_ready
        return {
            "name": name,
            "slot": m["slot"],
            "ssh": f"ssh -p {m.get('ssh_port', 22)} {m.get('ssh_user', 'root')}@{m['ssh_host']}",
            "status": "READY" if any_ready else "NEEDS_ONE_TIME_OAUTH",
            "auth_ready": any_ready,
            "v12_gvhmr_models": v12_models_ready,
            "engines_ready": {
                "agy": agy_ready,
                "claude": claude_ready,
                "codex": codex_ready,
            },
        }
    finally:
        client.close()


def main():
    ap = argparse.ArgumentParser(description="Deploy & configure both cloud RTX 4090 machines in parallel")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "cluster_config.json"))
    ap.add_argument("--only", default="", help="Optional: deploy only machine_01 or machine_02")
    ap.add_argument("--skip-bootstrap", action="store_true", help="Skip base software install (when booting from saved custom image)")
    ap.add_argument("--seal-image", action="store_true", help="Purge auth tokens before saving template image")
    ap.add_argument("--backup-slots", action="store_true", help="Pull Linux encrypted slot_XX auth folder before terminating non-Network-Volume pods")
    ap.add_argument("--force-backup", action="store_true", help="Allow --backup-slots to overwrite a signed-in local slot with an unauthenticated remote one")
    ap.add_argument("--reset-auth", action="store_true", help="Purge cached remote OAuth/keyring tokens before re-binding a new account on the target slot")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    machines = [m for m in cfg["machines"] if (not args.only or m["name"] == args.only) and m.get("ssh_host", "").strip()]
    eff_skip_bootstrap = bool(args.skip_bootstrap or cfg.get("prebaked_image", False))

    bundle = b"" if args.backup_slots else build_lf_bundle(project_root)
    print(f"Provisioning {len(machines)} live machine(s) (skip_bootstrap={eff_skip_bootstrap})...")

    has_netvol = bool((cfg.get("runpod_network_volume_id") or "").strip())
    results = []
    with ThreadPoolExecutor(max_workers=max(1, min(len(machines), 24))) as pool:
        futs = {
            pool.submit(
                provision_one_machine,
                m,
                bundle,
                project_root,
                eff_skip_bootstrap,
                args.seal_image,
                args.backup_slots,
                args.force_backup,
                args.reset_auth,
                has_netvol,
            ): m["name"]
            for m in machines
        }
        for fut in as_completed(futs):
            mname = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                results.append({"name": mname, "status": "ERROR", "error": str(exc)})

    print("\n=== DEPLOYMENT SUMMARY ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    for r in results:
        if r.get("status") in ("SKIPPED", "ERROR", "SLOT_BACKED_UP", "SKIP_EMPTY_OVERWRITE") or not r.get("slot") or not r.get("ssh"):
            continue
        eng_map = r.get("engines_ready") or {}
        missing = [k for k in ("agy", "claude", "codex") if not eng_map.get(k)]
        if missing:
            print(
                f"\n[LOGIN TIPS] {r['name']} ({r['slot']}) — SSH: {r['ssh']}\n"
                f"  - agy (Google AI Ultra):    agy-worker                       (open URL in AdsPower {r['slot']})\n"
                f"  - Claude Code (Max/Pro):    claude-worker                    (or set anthropic_api_key in cluster_config.json)\n"
                f"  - OpenAI Codex (Plus/Pro):  codex-worker login --device-auth (or set openai_api_key in cluster_config.json)\n"
                f"  After signing in, run `--backup-slots` so all 3 logins persist in persisted_slots/{r['slot']}.tar.gz!"
            )


if __name__ == "__main__":
    main()
