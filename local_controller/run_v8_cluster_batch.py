"""
run_v8_cluster_batch.py
Account-Agnostic, Multi-Pod Parallel V8.0 White-Model GPU Fleet Dispatcher.

Works on ANY RunPod / AutoDL / SSH GPU cluster under ANY account (zero hardcoded user paths,
zero OAuth/slot_01 coupling):
  1. Connects to all live GPU pods in `cluster_config.json` (or `--nodes host:port,...`).
  2. Automatically uploads latest `cloud_skill/` & `cloud_scripts/` and runs idempotent
     `bootstrap_v8_worker.sh` (`V8_WORKER_READY_OK`) in parallel across every pod!
  3. Dispatches a JSON batch manifest of clips across all pods concurrently with dynamic
     load-balancing:
       - `stage="mocap"`: runs RTMW3D-X GPU mocap (`--depth-domain none`) + pulls `mocap_raw.json`.
       - `stage="build_and_audit"`: runs builder -> `audit_alignment_2d.py --step 1` ->
         `audit_blend_redlines.py --step 1` -> `fast_preview.py` + pulls reports & previews.
       - `stage="full_pack"`: runs builder -> strict `audit_alignment_2d --step 1 --strict` ->
         strict `audit_blend_redlines --step 1 --strict` -> 1080p letterbox-exact `compose_videos.py` ->
         `export_scene_json.py` -> `build_and_check_package.py` -> `qa_compare_motion.py` ->
         pulls ALL deliverables (`comparison.mp4`, `white_model.mp4`, `.zip`, `.sha256`, `.blend`,
         `alignment_overlay.jpg`, `alignment_report.json`, `audit_report_full.json`, `post_export_qa/`).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import sys
import time
import paramiko


CLUSTER_DIR = Path(__file__).resolve().parent.parent
CLOUD_SCRIPTS = CLUSTER_DIR / "cloud_scripts"
CLOUD_SKILL = CLUSTER_DIR / "cloud_skill"
EGL_ENV = "__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia EGL_PLATFORM=surfaceless"
R_SCRIPTS = "/opt/wm_cluster/cloud_skill/blender-white-model-delivery/scripts"


def connect_ssh(node: dict, retries: int = 5) -> paramiko.SSHClient:
    last_err = None
    for attempt in range(1, retries + 1):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kw = {
            "hostname": node["ssh_host"],
            "port": int(node.get("ssh_port", 22)),
            "username": node.get("ssh_user", "root"),
            "timeout": 25,
            "banner_timeout": 30,
        }
        key_path = node.get("ssh_key_path", "")
        if key_path and os.path.isfile(key_path):
            kw["key_filename"] = key_path
        elif node.get("ssh_password"):
            kw["password"] = node["ssh_password"]
        try:
            client.connect(**kw)
            tr = client.get_transport()
            if tr:
                tr.set_keepalive(15)
            return client
        except Exception as exc:
            last_err = exc
            try:
                client.close()
            except Exception:
                pass
            time.sleep(min(8, attempt * 2))
    raise last_err


def run_remote(client: paramiko.SSHClient, cmd: str, label: str, log_prefix: str = "") -> tuple[int, str]:
    wrapped = f"({cmd}) 2>&1"
    stdin, stdout, _ = client.exec_command(wrapped)
    lines = []
    for line in iter(stdout.readline, ""):
        s = line.rstrip("\r\n")
        lines.append(s)
        print(f"{log_prefix}[{label}] {s}", flush=True)
    rc = stdout.channel.recv_exit_status()
    return rc, "\n".join(lines)


def sftp_mkdir_p(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = [p for p in remote_dir.split("/") if p]
    cur = ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except IOError:
            try:
                sftp.mkdir(cur)
            except IOError:
                pass


def sftp_put_tree(sftp: paramiko.SFTPClient, local_dir: Path, remote_dir: str) -> None:
    sftp_mkdir_p(sftp, remote_dir)
    for item in sorted(local_dir.iterdir()):
        if item.name in ("__pycache__", "_models") or item.suffix in (".pyc", ".pyo"):
            continue
        r_item = f"{remote_dir}/{item.name}"
        if item.is_dir():
            sftp_put_tree(sftp, item, r_item)
        else:
            sftp.put(str(item), r_item)


def bootstrap_node(node: dict, skip_bootstrap: bool = False) -> dict:
    tag = f"[{node['name']}] "
    t0 = time.time()
    client = connect_ssh(node)
    try:
        sftp = client.open_sftp()
        sftp_mkdir_p(sftp, "/opt/wm_cluster/cloud_scripts")
        sftp_mkdir_p(sftp, "/opt/wm_cluster/cloud_skill")
        # Upload latest V11.0 scripts & ALL 7 lean white-model + anti-downgrade skills so NO pod ever runs stale code!
        for sh in CLOUD_SCRIPTS.glob("*.sh"):
            raw = sh.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            with sftp.open(f"/opt/wm_cluster/cloud_scripts/{sh.name}", "wb") as rf:
                rf.write(raw)
        for pyf in CLOUD_SCRIPTS.glob("*.py"):
            sftp.put(str(pyf), f"/opt/wm_cluster/cloud_scripts/{pyf.name}")
        for sk_dir in sorted(CLOUD_SKILL.iterdir()):
            if sk_dir.is_dir():
                sftp_put_tree(sftp, sk_dir, f"/opt/wm_cluster/cloud_skill/{sk_dir.name}")
        sftp.close()

        if not skip_bootstrap:
            rc, out = run_remote(client, "bash /opt/wm_cluster/cloud_scripts/bootstrap_v8_worker.sh", "bootstrap", tag)
            if rc != 0 or "V8_WORKER_READY_OK" not in out:
                raise RuntimeError(f"{tag} bootstrap_v8_worker failed (rc={rc})")
        print(f"{tag} READY in {time.time() - t0:.1f}s!", flush=True)
        return {"node": node["name"], "status": "READY", "sec": round(time.time() - t0, 1)}
    finally:
        client.close()


def run_single_job(node: dict, job: dict) -> dict:
    name = job["name"]
    pkg_id = job["pkg_id"]
    stage = job["stage"]
    local_out = Path(job["local_out"]).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    video_local = Path(job["video"]).resolve()
    tag = f"[{node['name']}:{name}] "
    r_root = f"/data/workspaces/v8_{name}"
    t0 = time.time()

    client = connect_ssh(node)
    try:
        rc, _ = run_remote(
            client,
            f"mkdir -p {r_root}/work {r_root}/staging/target {r_root}/staging/model_3d {r_root}/delivery {r_root}/extras",
            "prep", tag,
        )
        if rc != 0:
            return {"name": name, "status": "FAIL", "error": "prep failed"}

        # Upload source video (skip if same size already on pod) & builder + extras + cached mocap if present
        sftp = client.open_sftp()
        r_vid = f"{r_root}/staging/target/original.mp4"
        need_vid = True
        try:
            if sftp.stat(r_vid).st_size == video_local.stat().st_size:
                need_vid = False
        except IOError:
            pass
        if need_vid:
            print(f"{tag} Uploading {video_local.name} ({video_local.stat().st_size / 1048576:.1f} MB)...", flush=True)
            sftp.put(str(video_local), r_vid)

        if job.get("build_script"):
            bs_local = Path(job["build_script"]).resolve()
            sftp.put(str(bs_local), f"{r_root}/{bs_local.name}")

        if job.get("mocap_local") and Path(job["mocap_local"]).is_file():
            ml = Path(job["mocap_local"]).resolve()
            r_mc = f"{r_root}/work/mocap_raw.json"
            need_mc = True
            try:
                if sftp.stat(r_mc).st_size == ml.stat().st_size:
                    need_mc = False
            except IOError:
                pass
            if need_mc:
                print(f"{tag} Uploading cached mocap_raw.json...", flush=True)
                sftp.put(str(ml), r_mc)

        for ex_local in job.get("extra_uploads") or []:
            ep = Path(ex_local).resolve()
            if ep.is_file():
                r_ex = f"{r_root}/extras/{ep.name}"
                need_ex = True
                try:
                    if sftp.stat(r_ex).st_size == ep.stat().st_size:
                        need_ex = False
                except IOError:
                    pass
                if need_ex:
                    print(f"{tag} Uploading extra {ep.name}...", flush=True)
                    sftp.put(str(ep), r_ex)
        sftp.close()

        # Stage 1: GPU Mocap (if requested or mocap_raw.json missing)
        if stage in ("mocap", "mocap_and_build", "full_pack"):
            run_mocap = (stage == "mocap")
            if not run_mocap:
                rc_chk, _ = run_remote(client, f"test -s {r_root}/work/mocap_raw.json", "chk_mocap", tag)
                run_mocap = (rc_chk != 0)
            if run_mocap:
                rc, _ = run_remote(
                    client,
                    f"python3 {R_SCRIPTS}/mocap_extract.py "
                    f"--video {r_vid} --out-dir {r_root}/work "
                    f"--device cuda --depth-domain none",
                    "mocap_gpu", tag,
                )
                if rc != 0:
                    return {"name": name, "status": "FAIL", "error": "mocap_gpu failed"}
                sftp = client.open_sftp()
                for fn in ("mocap_raw.json", "person_boxes.json"):
                    try:
                        sftp.get(f"{r_root}/work/{fn}", str(local_out / fn))
                    except IOError:
                        pass
                sftp.close()
            if stage == "mocap":
                return {"name": name, "status": "OK", "stage": "mocap", "sec": round(time.time() - t0, 1)}

        # Stage 2: Build .blend
        bs_name = Path(job["build_script"]).name
        samples = int(job.get("samples", 8))
        extra_args = job.get("builder_extra_args", "")
        rc, _ = run_remote(
            client,
            f"{EGL_ENV} /usr/local/bin/blender -b --factory-startup --python-exit-code 1 "
            f"-P {r_root}/{bs_name} -- "
            f"--mocap {r_root}/work/mocap_raw.json "
            f"--out-blend {r_root}/staging/model_3d/{pkg_id}.blend "
            f"--hero-map-out {r_root}/work/hero_map.json "
            f"--stitched-mocap-out {r_root}/work/mocap_stitched.json "
            f"--scripts-dir {R_SCRIPTS} --samples {samples} {extra_args}",
            "build_v8", tag,
        )
        if rc != 0:
            return {"name": name, "status": "FAIL", "error": "build_v8 failed"}

        # Stage 3: 2D Alignment Gate (strict on full_pack, diagnostic on build_and_audit)
        strict_flag = "--strict" if stage == "full_pack" else ""
        skip_align = bool(job.get("skip_align_strict", False))
        align_strict = "" if skip_align else strict_flag
        mocap_for_align = f"{r_root}/work/mocap_stitched.json"
        rc_s, _ = run_remote(client, f"test -s {mocap_for_align}", "chk_stitched", tag)
        if rc_s != 0:
            mocap_for_align = f"{r_root}/work/mocap_raw.json"

        rc_a, _ = run_remote(
            client,
            f"{EGL_ENV} /usr/local/bin/blender -b -y --python-exit-code 1 "
            f"{r_root}/staging/model_3d/{pkg_id}.blend "
            f"-P {R_SCRIPTS}/audit_alignment_2d.py -- "
            f"--mocap {mocap_for_align} --video {r_vid} "
            f"--hero-map {r_root}/work/hero_map.json "
            f"--out-json {r_root}/work/alignment_report.json "
            f"--out-overlay {r_root}/work/alignment_overlay.jpg --step 1 {align_strict}",
            "audit_align_2d", tag,
        )
        if stage == "full_pack" and not skip_align and rc_a != 0:
            # Pull overlay & report even on fail for fast debugging!
            sftp = client.open_sftp()
            for rf, lf in (
                (f"{r_root}/work/alignment_report.json", local_out / "alignment_report.json"),
                (f"{r_root}/work/alignment_overlay.jpg", local_out / "alignment_overlay.jpg"),
            ):
                try:
                    sftp.get(rf, str(lf))
                except IOError:
                    pass
            sftp.close()
            return {"name": name, "status": "FAIL", "error": "audit_align_2d failed"}

        # Stage 4: Full step-1 BVH + Full Color-Card Redline Audit
        tier = job.get("tier", "G4")
        allow_leg = "--allow-legacy-rig" if job.get("allow_legacy_rig", False) else ""
        rc_r, _ = run_remote(
            client,
            f"{EGL_ENV} /usr/local/bin/blender -b -y --python-exit-code 1 "
            f"{r_root}/staging/model_3d/{pkg_id}.blend "
            f"-P {R_SCRIPTS}/audit_blend_redlines.py -- "
            f"--step 1 {strict_flag} --tier {tier} {allow_leg} "
            f"--json-out {r_root}/work/audit_report.json",
            "audit_redlines", tag,
        )
        if stage == "full_pack" and rc_r != 0:
            sftp = client.open_sftp()
            try:
                sftp.get(f"{r_root}/work/audit_report.json", str(local_out / "audit_report_full.json"))
            except IOError:
                pass
            sftp.close()
            return {"name": name, "status": "FAIL", "error": "audit_redlines failed"}

        if stage in ("build_and_audit", "mocap_and_build"):
            cuts = job.get("cuts", "")
            cuts_arg = f"--cuts {cuts}" if cuts else ""
            rc_p, _ = run_remote(
                client,
                f"{EGL_ENV} python3 {R_SCRIPTS}/fast_preview.py "
                f"--source {r_vid} --blend {r_root}/staging/model_3d/{pkg_id}.blend "
                f"--out-dir {r_root}/work/fast_preview {cuts_arg} --scale 45 --closeups",
                "fast_preview", tag,
            )
            sftp = client.open_sftp()
            for rf, lf in (
                (f"{r_root}/work/alignment_report.json", local_out / "alignment_report.json"),
                (f"{r_root}/work/alignment_overlay.jpg", local_out / "alignment_overlay.jpg"),
                (f"{r_root}/work/audit_report.json", local_out / "audit_report_full.json"),
                (f"{r_root}/work/hero_map.json", local_out / "hero_map.json"),
            ):
                try:
                    sftp.get(rf, str(lf))
                except IOError:
                    pass
            (local_out / "fast_preview").mkdir(parents=True, exist_ok=True)
            try:
                for fn in sftp.listdir(f"{r_root}/work/fast_preview"):
                    if fn.endswith((".jpg", ".png", ".json")):
                        sftp.get(f"{r_root}/work/fast_preview/{fn}", str(local_out / "fast_preview" / fn))
            except IOError:
                pass
            sftp.close()
            return {
                "name": name,
                "status": "OK" if (rc_a == 0 and rc_r == 0 and rc_p == 0) else "CHECK",
                "align_rc": rc_a, "audit_rc": rc_r, "sec": round(time.time() - t0, 1),
            }

        # Stage 5: Full 1080p Letterbox-Exact Render + Scene JSON + V1.1 Pack + Post-Export QA
        comp_mode = job.get("comparison_mode", "vstack_2h")
        rc, _ = run_remote(
            client,
            f"{EGL_ENV} python3 {R_SCRIPTS}/compose_videos.py "
            f"--source {r_vid} --package-root {r_root}/staging "
            f"--blend {r_root}/staging/model_3d/{pkg_id}.blend "
            f"--comparison-mode {comp_mode}",
            "render_1080p", tag,
        )
        if rc != 0:
            return {"name": name, "status": "FAIL", "error": "render_1080p failed"}

        sw = int(job.get("source_width", 1920))
        sh = int(job.get("source_height", 1080))
        notes = job.get("known_notes", "V8.0 球手精修+2D像素反投影对位+全场景色卡铁律+精确原画幅黑边+全帧step=1零穿模审计通过。")
        rc, _ = run_remote(
            client,
            f"{EGL_ENV} /usr/local/bin/blender -b -y --python-exit-code 1 "
            f"{r_root}/staging/model_3d/{pkg_id}.blend "
            f"-P {R_SCRIPTS}/export_scene_json.py -- "
            f"--package-root {r_root}/staging --id {pkg_id} --source-width {sw} --source-height {sh} "
            f"--known-notes \"{notes}\"",
            "export_json", tag,
        )
        if rc != 0:
            return {"name": name, "status": "FAIL", "error": "export_json failed"}

        rc, _ = run_remote(
            client,
            f"{EGL_ENV} python3 {R_SCRIPTS}/build_and_check_package.py "
            f"--staging {r_root}/staging --output-dir {r_root}/delivery --id {pkg_id} "
            f"--comparison-mode {comp_mode} --verified-audit-json {r_root}/work/audit_report.json",
            "pack_v11", tag,
        )
        if rc != 0:
            return {"name": name, "status": "FAIL", "error": "pack_v11 failed"}

        cuts = job.get("cuts", "")
        cuts_arg = f"--cuts {cuts}" if cuts else ""
        rc, _ = run_remote(
            client,
            f"python3 {R_SCRIPTS}/qa_compare_motion.py "
            f"--comparison {r_root}/delivery/comparison.mp4 "
            f"--out-dir {r_root}/work/post_export_qa {cuts_arg} --max-sheets 4 --skip-pose-align",
            "qa_compare", tag,
        )
        if rc != 0:
            return {"name": name, "status": "FAIL", "error": "qa_compare failed"}

        # Pull ALL deliverables back locally
        deliv_local = local_out / "delivery"
        deliv_local.mkdir(parents=True, exist_ok=True)
        qa_local = local_out / "post_export_qa"
        qa_local.mkdir(parents=True, exist_ok=True)
        sftp = client.open_sftp()
        for fn in ("comparison.mp4", f"{pkg_id}.zip", f"{pkg_id}.zip.sha256"):
            sftp.get(f"{r_root}/delivery/{fn}", str(deliv_local / fn))
        for rf, lf in (
            (f"{r_root}/staging/model_3d/{pkg_id}.blend", local_out / f"{pkg_id}.blend"),
            (f"{r_root}/staging/white_model/blendervid.mp4", deliv_local / "white_model.mp4"),
            (f"{r_root}/work/audit_report.json", local_out / "audit_report_full.json"),
            (f"{r_root}/work/alignment_report.json", local_out / "alignment_report.json"),
            (f"{r_root}/work/alignment_overlay.jpg", local_out / "alignment_overlay.jpg"),
            (f"{r_root}/work/hero_map.json", local_out / "hero_map.json"),
        ):
            try:
                sftp.get(rf, str(lf))
            except IOError:
                pass
        for fn in sftp.listdir(f"{r_root}/work/post_export_qa"):
            if fn.endswith((".jpg", ".png", ".json")):
                sftp.get(f"{r_root}/work/post_export_qa/{fn}", str(qa_local / fn))
        sftp.close()
        return {"name": name, "status": "PACK_OK", "sec": round(time.time() - t0, 1), "delivery": str(deliv_local)}
    finally:
        client.close()


def main():
    ap = argparse.ArgumentParser(description="Multi-Pod Parallel V8.0 White-Model GPU Fleet Dispatcher")
    ap.add_argument("--config", default=str(CLUSTER_DIR / "cluster_config.json"))
    ap.add_argument("--manifest", required=True, help="Path to JSON array of job specs")
    ap.add_argument("--skip-bootstrap", action="store_true")
    ap.add_argument("--stage-override", default="", help="Optional stage override for all jobs in manifest")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    nodes = [m for m in cfg.get("machines", []) if m.get("ssh_host")]
    if not nodes:
        raise SystemExit("No live SSH nodes found in cluster_config.json! Run manage_runpod_pods.py --up N first.")

    jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.stage_override:
        for j in jobs:
            j["stage"] = args.stage_override

    print(f"=== V8.0 Fleet: {len(nodes)} live GPU pod(s), {len(jobs)} job(s) ===", flush=True)
    # 1. Parallel bootstrap + script sync across ALL pods simultaneously
    with ThreadPoolExecutor(max_workers=len(nodes)) as ex:
        futs = [ex.submit(bootstrap_node, n, args.skip_bootstrap) for n in nodes]
        for fut in as_completed(futs):
            print("  Bootstrap:", fut.result(), flush=True)

    # 2. Dynamically load-balance jobs across all pods (1 worker thread per pod)
    job_q = queue.Queue()
    for j in jobs:
        job_q.put(j)

    results = []

    def worker(node):
        out_local = []
        while True:
            try:
                j = job_q.get_nowait()
            except queue.Empty:
                break
            try:
                res = run_single_job(node, j)
            except Exception as exc:
                res = {"name": j["name"], "status": "ERROR", "error": str(exc)}
            out_local.append(res)
            print("  JOB RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
            job_q.task_done()
        return out_local

    with ThreadPoolExecutor(max_workers=len(nodes)) as ex:
        futs = [ex.submit(worker, n) for n in nodes]
        for fut in as_completed(futs):
            results.extend(fut.result())

    print("=== V8.0 CLUSTER BATCH SUMMARY ===", flush=True)
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)
    bad = [r for r in results if r.get("status") not in ("OK", "PACK_OK")]
    if bad:
        sys.exit(1)
    print("V8_CLUSTER_BATCH_OK", flush=True)


if __name__ == "__main__":
    main()
