"""
run_v6_cloud_job.py
Executes the V6.0 GPU Mocap + Blender 3D Camera Tracking + Soft-AO Build + Preview/Full Render
directly on the live RunPod GPU pod configured in `cluster_config.json`, pulling outputs back locally.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import paramiko


def connect_m0(cfg_path: Path):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    m = cfg["machines"][0]
    if not m.get("ssh_host"):
        raise RuntimeError("No active cloud pod in cluster_config.json")
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=m["ssh_host"],
        port=int(m.get("ssh_port", 22)),
        username=m.get("ssh_user", "root"),
        key_filename=str(Path(m["ssh_key_path"]).expanduser()),
        timeout=25,
        banner_timeout=30,
        auth_timeout=25,
    )
    return client, m


def run_cmd(client, cmd: str, label: str = "cloud") -> int:
    print(f"\n>>> [{label}] {cmd}", flush=True)
    stdin, stdout, stderr = client.exec_command(f"({cmd}) 2>&1", get_pty=False)
    stdin.close()
    for line in iter(stdout.readline, ""):
        print(f"[{label}] {line.rstrip()}", flush=True)
    rc = stdout.channel.recv_exit_status()
    print(f"<<< [{label}] exit={rc}", flush=True)
    return rc


def sftp_put_text_lf(sftp, local_path: Path, remote_path: str):
    raw = local_path.read_bytes().replace(b"\r\n", b"\n")
    with sftp.file(remote_path, "wb") as rf:
        rf.write(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("mocap_and_preview", "cam_and_preview", "rebuild_and_preview", "render_and_pack", "build_render_and_pack"), required=True)
    ap.add_argument("--video", default=r"C:\Users\111\.gemini\antigravity\scratch\shibiaojian_20261203\extracted\试标件\建模\2-2\2-2.mp4")
    ap.add_argument("--build-script", default=r"C:\Users\111\.gemini\antigravity\scratch\shibiaojian_20261203\build_2_2_v7.py")
    ap.add_argument("--local-out", default=r"C:\Users\111\.gemini\antigravity\scratch\shibiaojian_20261203\work\2-2_v7")
    ap.add_argument("--pkg-id", default="i_corrupt_all_cops-39")
    ap.add_argument("--cuts", default="1,198")
    ap.add_argument("--samples", type=int, default=24)
    args = ap.parse_args()

    cluster_root = Path(__file__).resolve().parent.parent
    cfg_path = cluster_root / "cluster_config.json"
    local_out = Path(args.local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    r_root = "/data/workspaces/v6_2_2"
    r_scripts = "/opt/wm_cluster/cloud_skill/blender-white-model-delivery/scripts"
    egl_env = "__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia EGL_PLATFORM=surfaceless"

    client, m = connect_m0(cfg_path)
    try:
        run_cmd(client, f"mkdir -p {r_root}/work {r_root}/staging/target {r_root}/staging/model_3d {r_root}/delivery", "prep")
        sftp = client.open_sftp()

        # Always upload latest build script & updated local V7 skill scripts (hot-push in 0.5s!)
        sftp_put_text_lf(sftp, Path(args.build_script), f"{r_root}/build_2_2_v7.py")
        local_sk_scripts = Path(r"C:\Users\111\.gemini\config\skills\blender-white-model-delivery\scripts")
        for fn in (
            "blender_kit.py", "audit_blend_redlines.py", "audit_alignment_2d.py",
            "mocap_extract.py", "blender_camera_track.py", "mocap_retarget.py",
            "export_scene_json.py", "reconstruct_template.py", "fast_preview.py", "compose_videos.py",
        ):
            lp = local_sk_scripts / fn
            if lp.is_file():
                sftp_put_text_lf(sftp, lp, f"{r_scripts}/{fn}")
                sftp_put_text_lf(sftp, lp, f"/root/.gemini/config/skills/blender-white-model-delivery/scripts/{fn}")

        if args.stage == "mocap_and_preview":
            # Upload source video if not already present
            try:
                st = sftp.stat(f"{r_root}/staging/target/original.mp4")
                need_vid = (st.st_size != Path(args.video).stat().st_size)
            except IOError:
                need_vid = True
            if need_vid:
                print(f"[upload] Uploading {args.video} -> {r_root}/staging/target/original.mp4 ...", flush=True)
                sftp.put(args.video, f"{r_root}/staging/target/original.mp4")
        sftp.close()

        if args.stage == "mocap_and_preview":
            rc = run_cmd(
                client,
                f"python3 {r_scripts}/mocap_extract.py "
                f"--video {r_root}/staging/target/original.mp4 "
                f"--out-dir {r_root}/work --cuts {args.cuts} "
                f"--depth-domain none --device cuda",
                "mocap_4090",
            )
            if rc != 0:
                sys.exit(rc)

        if args.stage in ("mocap_and_preview", "cam_and_preview"):
            rc = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b --factory-startup -P {r_scripts}/blender_camera_track.py -- "
                f"--video {r_root}/staging/target/original.mp4 "
                f"--person-boxes {r_root}/work/person_boxes.json "
                f"--cuts {args.cuts} --out {r_root}/work/camera_track.json",
                "cam_track",
            )
            if rc != 0:
                sys.exit(rc)

        if args.stage in ("mocap_and_preview", "cam_and_preview", "rebuild_and_preview"):
            rc = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b --factory-startup --python-exit-code 1 -P {r_root}/build_2_2_v7.py -- "
                f"--mocap {r_root}/work/mocap_raw.json "
                f"--cam-track {r_root}/work/camera_track.json "
                f"--out-blend {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"--hero-map-out {r_root}/work/hero_map.json "
                f"--stitched-mocap-out {r_root}/work/mocap_stitched.json "
                f"--scripts-dir {r_scripts} --samples {args.samples}",
                "build_v7",
            )
            if rc != 0:
                sys.exit(rc)

            # V7.0 Hard Gate #1: 3D-to-2D Pixel-Projection & 3-Axis Head-Pose Alignment Audit + Overlay!
            rc_align = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b -y {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"-P {r_scripts}/audit_alignment_2d.py -- "
                f"--mocap {r_root}/work/mocap_stitched.json "
                f"--video {r_root}/staging/target/original.mp4 "
                f"--hero-map {r_root}/work/hero_map.json "
                f"--out-json {r_root}/work/alignment_report.json "
                f"--out-overlay {r_root}/work/alignment_overlay.jpg --step 1",
                "audit_align_2d",
            )
            print(f"[audit_align_2d] returncode={rc_align}", flush=True)

            # V7.0 Hard Gate #2: Full-Scene Strict Color Card + Zero Clipping + Zero Detach Audit!
            rc_aud = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b -y {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"-P {r_scripts}/audit_blend_redlines.py -- --step 4 --tier G4 "
                f"--json-out {r_root}/work/audit_report.json",
                "audit_v7_fast",
            )
            print(f"[audit_v7] returncode={rc_aud}", flush=True)

            # Render fast 16-frame letterboxed preview across S01 + S02 + close-up arm-link frames!
            rc_prev = run_cmd(
                client,
                f"{egl_env} python3 {r_scripts}/fast_preview.py "
                f"--source {r_root}/staging/target/original.mp4 "
                f"--blend {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"--out-dir {r_root}/work/fast_preview "
                f"--cuts 198 --frames 1,37,73,109,145,181,217,253,289,306,312,318,330,345,360,385 --scale 45 --closeups",
                "preview_v7",
            )
            print(f"[preview_v7] returncode={rc_prev}", flush=True)

            # Pull mocap cache, alignment report & overlay, audit report, camera track, and preview sheets locally!
            sftp = client.open_sftp()
            for rfile, lfile in (
                (f"{r_root}/work/mocap_raw.json", local_out / "mocap_raw.json"),
                (f"{r_root}/work/person_boxes.json", local_out / "person_boxes.json"),
                (f"{r_root}/work/hero_map.json", local_out / "hero_map.json"),
                (f"{r_root}/work/alignment_report.json", local_out / "alignment_report.json"),
                (f"{r_root}/work/alignment_overlay.jpg", local_out / "alignment_overlay.jpg"),
                (f"{r_root}/work/audit_report.json", local_out / "audit_report.json"),
                (f"{r_root}/work/camera_track.json", local_out / "camera_track.json"),
            ):
                try:
                    sftp.get(rfile, str(lfile))
                except IOError:
                    pass
            prev_local = local_out / "fast_preview"
            prev_local.mkdir(parents=True, exist_ok=True)
            try:
                for fn in sftp.listdir(f"{r_root}/work/fast_preview"):
                    if fn.endswith((".jpg", ".png", ".json")):
                        sftp.get(f"{r_root}/work/fast_preview/{fn}", str(prev_local / fn))
            except IOError:
                pass
            sftp.close()
            print(f"STAGE_{args.stage.upper()}_DONE -> {local_out}", flush=True)

        elif args.stage in ("render_and_pack", "build_render_and_pack"):
            if args.stage == "build_render_and_pack":
                rc = run_cmd(
                    client,
                    f"{egl_env} /usr/local/bin/blender -b --factory-startup --python-exit-code 1 -P {r_root}/build_2_2_v7.py -- "
                    f"--mocap {r_root}/work/mocap_raw.json "
                    f"--cam-track {r_root}/work/camera_track.json "
                    f"--out-blend {r_root}/staging/model_3d/{args.pkg_id}.blend "
                    f"--hero-map-out {r_root}/work/hero_map.json "
                    f"--stitched-mocap-out {r_root}/work/mocap_stitched.json "
                    f"--scripts-dir {r_scripts} --samples {args.samples}",
                    "build_v7",
                )
                if rc != 0:
                    sys.exit(rc)

            # 0A. Mandatory V7.0 2D-Projection & 3-Axis Head-Pose Alignment Hard Gate (--strict)!
            rc = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b -y --python-exit-code 1 {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"-P {r_scripts}/audit_alignment_2d.py -- "
                f"--mocap {r_root}/work/mocap_stitched.json "
                f"--video {r_root}/staging/target/original.mp4 "
                f"--hero-map {r_root}/work/hero_map.json "
                f"--out-json {r_root}/work/alignment_report.json "
                f"--out-overlay {r_root}/work/alignment_overlay.jpg --step 1 --strict",
                "audit_align_2d_strict",
            )
            if rc != 0:
                sys.exit(rc)

            # 0B. Mandatory FULL every-frame (--step 1 --strict) Red-Line BVH + Full Color-Card Audit!
            rc = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b -y --python-exit-code 1 {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"-P {r_scripts}/audit_blend_redlines.py -- --step 1 --strict --tier G4 "
                f"--json-out {r_root}/work/audit_report.json",
                "audit_v7_full_step1",
            )
            if rc != 0:
                sys.exit(rc)

            # 1. Full 1080p Letterbox-Exact EEVEE Soft-AO render + lossless audio + comparison + scene.json + V1.1 ZIP + SHA-256 + QA!
            rc = run_cmd(
                client,
                f"{egl_env} python3 {r_scripts}/compose_videos.py "
                f"--source {r_root}/staging/target/original.mp4 "
                f"--package-root {r_root}/staging "
                f"--blend {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"--comparison-mode vstack_2h",
                "render_1080p",
            )
            if rc != 0:
                sys.exit(rc)

            rc = run_cmd(
                client,
                f"{egl_env} /usr/local/bin/blender -b -y --python-exit-code 1 {r_root}/staging/model_3d/{args.pkg_id}.blend "
                f"-P {r_scripts}/export_scene_json.py -- "
                f"--package-root {r_root}/staging --id {args.pkg_id} --source-width 1920 --source-height 1080 "
                f"--known-notes \"V7.0 2D反投影精确对位(<3%头偏)+三轴转头+1920x816原画幅留132px黑边+全场景色卡铁律(角色仅红蓝绿黄紫、环境全灰白)+S1夜间花园派对与S2酒店门廊双布景+男主贴身曲肘挽臂，全片397帧零穿模。\"",
                "export_json",
            )
            if rc != 0:
                sys.exit(rc)

            rc = run_cmd(
                client,
                f"{egl_env} python3 {r_scripts}/build_and_check_package.py "
                f"--staging {r_root}/staging --output-dir {r_root}/delivery --id {args.pkg_id} "
                f"--comparison-mode vstack_2h --verified-audit-json {r_root}/work/audit_report.json",
                "pack_v11",
            )
            if rc != 0:
                sys.exit(rc)

            rc = run_cmd(
                client,
                f"python3 {r_scripts}/qa_compare_motion.py "
                f"--comparison {r_root}/delivery/comparison.mp4 "
                f"--out-dir {r_root}/work/post_export_qa --cuts 198 --max-sheets 4",
                "qa_compare",
            )
            if rc != 0:
                sys.exit(rc)

            # Pull V1.1 delivery trio + blend + white_model + alignment + audit + QA sheets back to local Windows!
            deliv_local = local_out / "delivery"
            deliv_local.mkdir(parents=True, exist_ok=True)
            qa_local = local_out / "post_export_qa"
            qa_local.mkdir(parents=True, exist_ok=True)
            sftp = client.open_sftp()
            for fn in ("comparison.mp4", f"{args.pkg_id}.zip", f"{args.pkg_id}.zip.sha256"):
                print(f"[pull] Pulling delivery/{fn} ...", flush=True)
                sftp.get(f"{r_root}/delivery/{fn}", str(deliv_local / fn))
            for rfile, lfile in (
                (f"{r_root}/staging/model_3d/{args.pkg_id}.blend", local_out / f"{args.pkg_id}.blend"),
                (f"{r_root}/staging/white_model/blendervid.mp4", deliv_local / "white_model.mp4"),
                (f"{r_root}/work/audit_report.json", local_out / "audit_report_full.json"),
                (f"{r_root}/work/alignment_report.json", local_out / "alignment_report.json"),
                (f"{r_root}/work/alignment_overlay.jpg", local_out / "alignment_overlay.jpg"),
                (f"{r_root}/work/hero_map.json", local_out / "hero_map.json"),
            ):
                try:
                    print(f"[pull] Pulling {rfile} ...", flush=True)
                    sftp.get(rfile, str(lfile))
                except IOError:
                    pass
            for fn in sftp.listdir(f"{r_root}/work/post_export_qa"):
                if fn.endswith((".jpg", ".png", ".json")):
                    sftp.get(f"{r_root}/work/post_export_qa/{fn}", str(qa_local / fn))
            sftp.close()
            print(f"RENDER_AND_PACK_V7_DONE -> {deliv_local}", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
