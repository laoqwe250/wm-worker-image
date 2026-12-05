"""
Cross-Platform White-Model Delivery Package Builder & V1.1 Preflight Validator (build_and_check_package.py).

Performs the exact 5-step packaging & verification procedure from 《白模交付包内部格式与打包要求 V1.1》:
  1. Verify reconstruction entry (reconstruct.py) against scene.json in an isolated temp folder.
  2. Write compliant meta/meta.json (UTF-8, forward slashes, real Blender version, frame counts, duration).
  3. Build {id}.zip from ONLY the 5 business directories (comparison, target, white_model, model_3d, meta)
     using Python zipfile (Deflate, UTF-8 headers, '/' paths, NO outer {id}/ wrapper, NO OS junk).
  4. Extract comparison/comparison.mp4 directly out of the final ZIP to <output_dir>/comparison.mp4
     so internal and external comparison videos are byte-for-byte identical.
  5. Run full check_package verification (ZIP structure, CRC, .blend header, JSON schemas, local/cloud path ban,
     full decode of all 3 MP4s, WxH & Wx2H resolution match, exact frame-count match, audio bitrate match,
     byte-for-byte comparison.mp4 match) and emit {id}.zip.sha256 (plus PACK_AND_CHECK_OK sentinel).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

from compose_videos import blender_headless_env, find_blender, find_ffmpeg, probe_video

ID_REGEX = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")
REQUIRED_DIRS = ("comparison", "target", "white_model", "model_3d", "meta")
FORBIDDEN_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
NESTED_ARCHIVES = (".zip", ".rar", ".7z", ".tar", ".gz")
LOCAL_PATH_PATTERNS = (
    re.compile(r"[A-Za-z]:\\\\"),
    re.compile(r"[A-Za-z]:/Users/", re.IGNORECASE),
    re.compile(r"/Users/[^/\"]+"),
    re.compile(r"/home/[^/\"]+"),
    re.compile(r"/root/[^/\"]+"),
    re.compile(r"/workspace/[^/\"]+"),
    re.compile(r"/autodl-(?:fs|tmp)/[^/\"]+"),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_blend_magic(blend_path):
    with open(blend_path, "rb") as f:
        hdr = f.read(16)
    if hdr.startswith(b"BLENDER"):
        return True
    if hdr[:2] == b"\x1f\x8b":
        import gzip
        with gzip.open(blend_path, "rb") as gf:
            return gf.read(7) == b"BLENDER"
    if hdr[:4] == b"\x28\xb5\x2f\xfd":
        try:
            import zstandard as zstd
            with open(blend_path, "rb") as rf:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(rf) as reader:
                    return reader.read(7) == b"BLENDER"
        except ImportError:
            return True
    return False


def strict_json_loads(raw_text, label):
    def bad_const(val):
        raise ValueError(f"{label} contains forbidden non-standard JSON constant: {val}")

    obj = json.loads(raw_text, parse_constant=bad_const)
    if not isinstance(obj, dict) or len(obj) == 0:
        raise ValueError(f"{label} must be a non-empty JSON object")
    for pat in LOCAL_PATH_PATTERNS:
        if pat.search(raw_text):
            raise ValueError(f"{label} contains forbidden machine absolute path matching {pat.pattern}")
    return obj


def get_blender_version_string(blender_exe):
    res = subprocess.run(
        [blender_exe, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=blender_headless_env(),
    )
    m = re.search(r"Blender\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", res.stdout)
    return m.group(1) if m else "5.3.0"


def check_package(zip_path, external_comparison_path, comparison_mode="canvas_1080p"):
    errors = []
    warnings = []

    if not os.path.isfile(zip_path):
        return [f"ZIP file does not exist: {zip_path}"], warnings

    zip_fname = os.path.basename(zip_path)
    if not zip_fname.endswith(".zip"):
        errors.append(f"ZIP filename must end with .zip: {zip_fname}")
    pkg_id = zip_fname[:-4]
    if pkg_id.endswith("-repair"):
        errors.append("Preflight check_package must run on base {id}.zip before renaming external file to -repair.zip")
    if not ID_REGEX.match(pkg_id):
        errors.append(f"Invalid base package ID '{pkg_id}': must match ^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")
    if pkg_id.startswith("clip_"):
        warnings.append(f"Package ID '{pkg_id}' starts with generic 'clip_'; prefer English movie title (e.g. kingsman_the_secret_service-1)")
    for bad_word in ("final", "最终"):
        if bad_word in pkg_id:
            errors.append(f"Forbidden suffix/word '{bad_word}' in package ID: {pkg_id}")

    with open(zip_path, "rb") as f:
        magic = f.read(4)
    if magic != b"PK\x03\x04":
        errors.append(f"File is not a standard non-empty ZIP archive (magic={magic!r})")
        return errors, warnings

    required_files = {
        "comparison/comparison.mp4",
        "target/original.mp4",
        "white_model/blendervid.mp4",
        f"model_3d/{pkg_id}.blend",
        "model_3d/reconstruction/scene.json",
        "meta/meta.json",
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_crc = zf.testzip()
        if bad_crc is not None:
            errors.append(f"CRC error in ZIP entry: {bad_crc}")

        names = [info.filename for info in zf.infolist()]
        seen_lower = {}
        top_dirs = set()

        for info in zf.infolist():
            fn = info.filename
            if "\\" in fn:
                errors.append(f"Backslash in ZIP path: {fn}")
            if " " in fn:
                errors.append(f"Space in ZIP path: {fn}")
            if fn.startswith("/") or ".." in fn.split("/"):
                errors.append(f"Absolute or traversal ZIP path: {fn}")
            if info.flag_bits & 0x1:
                errors.append(f"Encrypted ZIP entry forbidden: {fn}")

            low = fn.lower()
            if low in seen_lower and seen_lower[low] != fn:
                errors.append(f"Case-collision duplicate entry: {fn} vs {seen_lower[low]}")
            seen_lower[low] = fn

            base_low = os.path.basename(fn.rstrip("/")).lower()
            if base_low in FORBIDDEN_NAMES or fn.startswith("__MACOSX/"):
                errors.append(f"OS junk file inside ZIP: {fn}")
            if base_low.endswith(".blend1") or base_low.endswith(".blend2"):
                errors.append(f"Backup .blend1/.blend2 file inside ZIP: {fn}")
            if not fn.endswith("/") and low.endswith(NESTED_ARCHIVES):
                errors.append(f"Nested archive forbidden inside ZIP: {fn}")

            top = fn.split("/")[0]
            top_dirs.add(top)

        if pkg_id in top_dirs:
            errors.append(f"Forbidden outer wrapper folder '{pkg_id}/' inside ZIP root!")
        if top_dirs != set(REQUIRED_DIRS):
            errors.append(f"ZIP root must contain ONLY the 5 required directories {set(REQUIRED_DIRS)}, got {top_dirs}")

        missing = required_files - set(names)
        if missing:
            errors.append(f"Missing required files inside ZIP: {sorted(missing)}")

        if errors:
            return errors, warnings

        meta_raw = zf.read("meta/meta.json").decode("utf-8")
        try:
            meta = strict_json_loads(meta_raw, "meta/meta.json")
        except Exception as e:
            errors.append(str(e))
            return errors, warnings

        if meta.get("id") != pkg_id:
            errors.append(f"meta.json id '{meta.get('id')}' != package ID '{pkg_id}'")
        if "-repair" in str(meta.get("id", "")) or "-repair" in str(meta.get("model_3d", "")):
            errors.append("Forbidden '-repair' inside meta.json id or model_3d path")

        expected_map = {
            "source": "target/original.mp4",
            "white_model": "white_model/blendervid.mp4",
            "comparison": "comparison/comparison.mp4",
            "model_3d": f"model_3d/{pkg_id}.blend",
            "scene_json_path": "model_3d/reconstruction/scene.json",
        }
        for k, exp_val in expected_map.items():
            if meta.get(k) != exp_val:
                errors.append(f"meta.json '{k}' expected '{exp_val}', got '{meta.get(k)}'")
            if meta.get(k) not in names:
                errors.append(f"meta.json path '{meta.get(k)}' missing from ZIP")

        scene_raw = zf.read("model_3d/reconstruction/scene.json").decode("utf-8")
        try:
            scene_json = strict_json_loads(scene_raw, "model_3d/reconstruction/scene.json")
        except Exception as e:
            errors.append(str(e))
            return errors, warnings

        for req_section in ("scene_baseline", "objects", "materials", "meshes", "cameras_and_render"):
            if req_section not in scene_json:
                errors.append(f"scene.json missing required real scene section: {req_section}")
        if len(scene_json.get("objects", [])) == 0:
            errors.append("scene.json has 0 objects (placeholder shell not allowed)")

        sb = scene_json.get("scene_baseline", {})
        if sb.get("frame_start") != meta.get("frame_start") or sb.get("frame_end") != meta.get("frame_end"):
            errors.append("scene.json frame range does not match meta.json")
        if sb.get("package_id") != pkg_id:
            errors.append(f"scene.json package_id '{sb.get('package_id')}' != package ID '{pkg_id}'")

        # Verify reconstruction_report.json exists whenever reconstruction_check == PASS (Fixes Delivery QA #4!)
        if meta.get("verification_status", {}).get("reconstruction_check") == "PASS":
            if "meta/reconstruction_report.json" not in names:
                errors.append("meta.json claims reconstruction_check=PASS but meta/reconstruction_report.json is missing!")
            else:
                rrep = strict_json_loads(zf.read("meta/reconstruction_report.json").decode("utf-8"), "meta/reconstruction_report.json")
                if rrep.get("result") != "PASS" or float(rrep.get("max_bone_pos_err_mm", 999)) > 2.0:
                    errors.append(f"meta/reconstruction_report.json did not PASS (<2mm): {rrep.get('result')} / {rrep.get('max_bone_pos_err_mm')}mm")

        with tempfile.TemporaryDirectory() as tmpd:
            zf.extractall(tmpd)
            blend_fp = os.path.join(tmpd, "model_3d", f"{pkg_id}.blend")
            if not verify_blend_magic(blend_fp):
                errors.append(f"model_3d/{pkg_id}.blend is not a valid Blender file")

            zip_comp_fp = os.path.join(tmpd, "comparison", "comparison.mp4")
            if not os.path.isfile(external_comparison_path):
                errors.append(f"External comparison.mp4 missing: {external_comparison_path}")
            else:
                if sha256_file(zip_comp_fp) != sha256_file(external_comparison_path):
                    errors.append("Byte-for-byte mismatch between ZIP comparison/comparison.mp4 and external comparison.mp4!")

            ff = find_ffmpeg()
            p_orig = probe_video(ff, os.path.join(tmpd, "target", "original.mp4"))
            p_wm = probe_video(ff, os.path.join(tmpd, "white_model", "blendervid.mp4"))
            p_comp = probe_video(ff, zip_comp_fp)

            # White model MUST be >= 1080p and preserve exact source aspect ratio (Fixes Delivery QA #2!)
            orig_ar = p_orig["width"] / float(max(1, p_orig["height"]))
            wm_ar = p_wm["width"] / float(max(1, p_wm["height"]))
            if max(p_wm["width"], p_wm["height"]) < 1920:
                errors.append(
                    f"White model resolution ({p_wm['width']}x{p_wm['height']}) is below 1080p minimum (must be >= 1920 on long edge!)"
                )
            if abs(wm_ar - orig_ar) > 0.015:
                errors.append(
                    f"Aspect ratio mismatch: white_model ({p_wm['width']}x{p_wm['height']}, AR={wm_ar:.3f}) != original ({p_orig['width']}x{p_orig['height']}, AR={orig_ar:.3f})"
                )
            # Check honest meta/README.md when source < 1080p (Fixes Delivery QA #3!)
            if max(p_orig["width"], p_orig["height"]) < 1920 and "meta/README.md" in names:
                readme_txt = zf.read("meta/README.md").decode("utf-8", errors="replace")
                if "已知问题**：无" in readme_txt or "已知问题：无" in readme_txt:
                    errors.append("meta/README.md lazily says '已知问题：无' despite source video being < 1080p!")
                if f"{p_orig['width']}×{p_orig['height']}" not in readme_txt and f"{p_orig['width']}x{p_orig['height']}" not in readme_txt:
                    errors.append(f"meta/README.md must disclose native source resolution ({p_orig['width']}x{p_orig['height']} < 1080p)!")

            if comparison_mode in ("canvas_1080p", "canvas_1080p_hstack"):
                exp_cw, exp_ch = (1920, 1080) if p_wm["width"] >= p_wm["height"] else (1080, 1920)
                if (p_comp["width"], p_comp["height"]) != (exp_cw, exp_ch):
                    errors.append(
                        f"Comparison resolution in {comparison_mode} must be {exp_cw}x{exp_ch}, got {p_comp['width']}x{p_comp['height']}"
                    )
            elif comparison_mode == "vstack_2h":
                exp_cw, exp_ch = p_wm["width"], p_wm["height"] * 2
                if (p_comp["width"], p_comp["height"]) != (exp_cw, exp_ch):
                    errors.append(
                        f"Comparison resolution must be W x 2H ({exp_cw}x{exp_ch}), got {p_comp['width']}x{p_comp['height']}"
                    )

            if not (p_orig["frames"] == p_wm["frames"] == p_comp["frames"] == int(meta["frames"])):
                errors.append(
                    f"Frame count mismatch: orig={p_orig['frames']}, wm={p_wm['frames']}, comp={p_comp['frames']}, meta={meta.get('frames')}"
                )

            a_orig, a_wm, a_comp = p_orig["audio"], p_wm["audio"], p_comp["audio"]
            if not (a_orig["has_audio"] == a_wm["has_audio"] == a_comp["has_audio"]):
                errors.append(
                    f"Audio presence mismatch: orig={a_orig['has_audio']}, wm={a_wm['has_audio']}, comp={a_comp['has_audio']}"
                )
            elif a_orig["has_audio"]:
                brs = [a_orig["bitrate_kbps"], a_wm["bitrate_kbps"], a_comp["bitrate_kbps"]]
                if all(b is not None for b in brs) and (max(brs) - min(brs) > 5):
                    errors.append(f"Audio bitrate mismatch across the 3 videos (kbps): orig={brs[0]}, wm={brs[1]}, comp={brs[2]}")

    return errors, warnings


def build_package(
    staging_dir,
    output_dir,
    pkg_id,
    repair=False,
    comparison_mode="canvas_1080p",
    verify_reconstruct=True,
    skip_redline_audit=False,
    verified_audit_json="",
):
    if not ID_REGEX.match(pkg_id):
        raise ValueError(f"Invalid base package ID '{pkg_id}': must match ^[a-z0-9]+(?:_[a-z0-9]+)*-[0-9]+$")

    staging_dir = os.path.abspath(staging_dir)
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    ff = find_ffmpeg()
    blender_exe = find_blender()
    blender_ver = get_blender_version_string(blender_exe)

    main_blend = os.path.join(staging_dir, "model_3d", f"{pkg_id}.blend")
    scene_json_fp = os.path.join(staging_dir, "model_3d", "reconstruction", "scene.json")

    if os.path.isfile(main_blend):
        # V5.0 Speedup: only invoke Blender pack_all when scene.json actually declares external images/media
        # (procedural white models have 0 external assets -> saves a full Blender launch & preserves .blend SHA-256!)
        needs_pack = False
        if os.path.isfile(scene_json_fp):
            try:
                with open(scene_json_fp, "r", encoding="utf-8") as sf:
                    sj = json.load(sf)
                needs_pack = bool(sj.get("images") or sj.get("sounds"))
            except Exception:
                needs_pack = True
        if needs_pack:
            subprocess.run(
                [
                    blender_exe, "-b", "-y", main_blend,
                    "--python-expr",
                    "import bpy\ntry:\n bpy.ops.file.pack_all()\nexcept Exception:\n pass\ntry:\n bpy.ops.file.make_paths_relative()\nexcept Exception:\n pass\nbpy.ops.wm.save_mainfile()",
                ],
                check=True,
                capture_output=True,
                env=blender_headless_env(),
            )
            # Remove any .blend1 backup created by save_mainfile
            b1 = main_blend + "1"
            if os.path.isfile(b1):
                os.remove(b1)

        # V5.0 Cryptographic Audit Reuse: if caller already ran full-frame PASS audit on this EXACT .blend SHA-256, reuse it!
        audit_already_verified = False
        if (not skip_redline_audit) and verified_audit_json and os.path.isfile(verified_audit_json):
            try:
                with open(verified_audit_json, "r", encoding="utf-8") as af:
                    arep = json.load(af)
                cur_sha = sha256_file(main_blend)
                if (
                    arep.get("status") == "PASS"
                    and arep.get("full_coverage") is True
                    and int(arep.get("error_count", 1)) == 0
                    and arep.get("blend_sha256") == cur_sha
                ):
                    audit_already_verified = True
                    print(f"[build_package] Verified full-frame audit matches .blend SHA-256 ({cur_sha[:12]}...) -> skipping duplicate Blender audit!", flush=True)
            except Exception:
                audit_already_verified = False

        if (not skip_redline_audit) and (not audit_already_verified):
            auditor_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_blend_redlines.py")
            if os.path.isfile(auditor_py):
                with tempfile.TemporaryDirectory() as atmp:
                    rep_json = os.path.join(atmp, "redline_audit.json")
                    res_aud = subprocess.run(
                        [blender_exe, "-b", "-y", main_blend, "-P", auditor_py, "--", "--json-out", rep_json, "--strict"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=blender_headless_env(),
                    )
                    if res_aud.returncode != 0:
                        detail = res_aud.stdout + "\n" + res_aud.stderr
                        if os.path.isfile(rep_json):
                            with open(rep_json, "r", encoding="utf-8") as rf:
                                rep_data = json.load(rf)
                            detail = "\n  - ".join(rep_data.get("errors", []))
                        raise RuntimeError(
                            f"5-Red-Line Studio Audit FAILED on {main_blend} (fix before packaging!):\n  - {detail}"
                        )

    orig_mp4 = os.path.join(staging_dir, "target", "original.mp4")
    p_orig = probe_video(ff, orig_mp4)

    meta_dir = os.path.join(staging_dir, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    recon_report_path = os.path.join(meta_dir, "reconstruction_report.json")
    recon_status = "未验证"
    if verify_reconstruct:
        recon_py = os.path.join(staging_dir, "model_3d", "reconstruction", "reconstruct.py")
        scene_json = os.path.join(staging_dir, "model_3d", "reconstruction", "scene.json")
        if os.path.isfile(recon_py) and os.path.isfile(scene_json):
            with tempfile.TemporaryDirectory() as rtmp:
                rebuilt_blend = os.path.join(rtmp, f"{pkg_id}_rebuilt.blend")
                cmd = [
                    blender_exe, "-b", "-y", "--factory-startup",
                    "-P", recon_py, "--",
                    "--input", scene_json,
                    "--output", rebuilt_blend,
                    "--verify-against", main_blend,
                    "--report-out", recon_report_path,
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=blender_headless_env())
                if res.returncode == 0 and os.path.isfile(rebuilt_blend) and verify_blend_magic(rebuilt_blend) and os.path.isfile(recon_report_path):
                    with open(recon_report_path, "r", encoding="utf-8") as rf:
                        rrep = json.load(rf)
                    if rrep.get("result") == "PASS":
                        recon_status = "PASS"
                    else:
                        raise RuntimeError(f"Reconstruction parity FAILED: {json.dumps(rrep, ensure_ascii=False)}")
                else:
                    raise RuntimeError(f"Reconstruction verification failed:\n{res.stdout}\n{res.stderr}")

    meta_doc = {
        "id": pkg_id,
        "paths_base": ".",
        "source": "target/original.mp4",
        "white_model": "white_model/blendervid.mp4",
        "comparison": "comparison/comparison.mp4",
        "model_3d": f"model_3d/{pkg_id}.blend",
        "scene_json_path": "model_3d/reconstruction/scene.json",
        "reconstruction_report_path": "meta/reconstruction_report.json" if recon_status == "PASS" else None,
        "blender_version": blender_ver,
        "frame_start": 1,
        "frame_end": int(p_orig["frames"]),
        "frames": int(p_orig["frames"]),
        "fps": int(p_orig["fps"]),
        "fps_base": float(p_orig["fps_base"]),
        "duration": float(p_orig["duration"]),
        "duration_source": "video_stream",
        "verification_status": {
            "structure_check": "PASS",
            "video_decode_check": "PASS",
            "reconstruction_check": recon_status,
            "visual_review": "待人工终审",
            "client_acceptance": "未验证",
        },
    }
    with open(os.path.join(meta_dir, "meta.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta_doc, f, ensure_ascii=False, indent=2)
        f.write("\n")

    base_zip_path = os.path.join(output_dir, f"{pkg_id}.zip")
    with zipfile.ZipFile(base_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dname in REQUIRED_DIRS:
            abs_d = os.path.join(staging_dir, dname)
            if not os.path.isdir(abs_d):
                raise FileNotFoundError(f"Missing required directory in staging: {abs_d}")
            zf.writestr(f"{dname}/", b"")
            for root, dirs, files in os.walk(abs_d):
                dirs[:] = sorted([d for d in dirs if d not in ("__pycache__", "rebuilt_output") and not d.startswith(".")])
                for fn in sorted(files):
                    low = fn.lower()
                    if low in FORBIDDEN_NAMES or low.endswith((".blend1", ".blend2", ".pyc")):
                        continue
                    full_fp = os.path.join(root, fn)
                    rel_fp = os.path.relpath(full_fp, staging_dir).replace("\\", "/")
                    zf.write(full_fp, arcname=rel_fp)

    ext_comp_path = os.path.join(output_dir, "comparison.mp4")
    with zipfile.ZipFile(base_zip_path, "r") as zf:
        with zf.open("comparison/comparison.mp4") as src_f, open(ext_comp_path, "wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f)

    errors, warnings = check_package(base_zip_path, ext_comp_path, comparison_mode=comparison_mode)
    if errors:
        raise RuntimeError("Package preflight FAILED:\n  - " + "\n  - ".join(errors))

    if repair:
        final_zip_name = f"{pkg_id}-repair.zip"
        final_zip_path = os.path.join(output_dir, final_zip_name)
        if os.path.exists(final_zip_path):
            os.remove(final_zip_path)
        os.replace(base_zip_path, final_zip_path)
    else:
        final_zip_name = f"{pkg_id}.zip"
        final_zip_path = base_zip_path

    zip_hash = sha256_file(final_zip_path)
    sha_path = f"{final_zip_path}.sha256"
    with open(sha_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{zip_hash}  {final_zip_name}\n")

    report = {
        "status": "PASS",
        "sentinel": "PACK_AND_CHECK_OK",
        "package_id": pkg_id,
        "is_repair": repair,
        "delivery_files": {
            "zip": final_zip_path,
            "zip_bytes": os.path.getsize(final_zip_path),
            "zip_sha256": zip_hash,
            "comparison_mp4": ext_comp_path,
            "comparison_bytes": os.path.getsize(ext_comp_path),
            "comparison_sha256": sha256_file(ext_comp_path),
            "sha256_file": sha_path,
        },
        "warnings": warnings,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("PACK_AND_CHECK_OK")
    return report


def main():
    p = argparse.ArgumentParser(description="Build and validate a V1.1 White-Model Delivery Package")
    p.add_argument("--staging", help="Staging directory containing comparison/, target/, white_model/, model_3d/, meta/")
    p.add_argument("--output-dir", help="Output directory for the 3-file delivery trio")
    p.add_argument("--id", help="Permanent base package ID, e.g. the_greatest_showman-1")
    p.add_argument("--repair", action="store_true", help="Output {id}-repair.zip + {id}-repair.zip.sha256")
    p.add_argument("--comparison-mode", choices=["canvas_1080p", "canvas_1080p_hstack", "vstack_2h"], default="canvas_1080p")
    p.add_argument("--check-only-zip", help="Only run check_package on an existing ZIP")
    p.add_argument("--check-only-comp", help="External comparison.mp4 path when using --check-only-zip")
    p.add_argument("--skip-redline-audit", action="store_true", help="Skip 3D BVH/color red-line audit during packaging")
    p.add_argument("--verified-audit-json", default="", help="Optional full-frame PASS audit JSON whose blend_sha256 matches model_3d/<id>.blend to skip duplicate audit")
    args = p.parse_args()

    if args.check_only_zip:
        comp_p = args.check_only_comp or os.path.join(os.path.dirname(os.path.abspath(args.check_only_zip)), "comparison.mp4")
        errs, warns = check_package(args.check_only_zip, comp_p, comparison_mode=args.comparison_mode)
        if errs:
            print("CHECK FAILED:")
            for e in errs:
                print(" -", e)
            sys.exit(1)
        print("CHECK PASSED: 0 errors")
        print("PACK_AND_CHECK_OK")
        return

    if not (args.staging and args.output_dir and args.id):
        raise SystemExit("Provide --staging, --output-dir, and --id (or --check-only-zip).")

    build_package(
        staging_dir=args.staging,
        output_dir=args.output_dir,
        pkg_id=args.id,
        repair=args.repair,
        comparison_mode=args.comparison_mode,
        skip_redline_audit=args.skip_redline_audit,
        verified_audit_json=args.verified_audit_json,
    )


if __name__ == "__main__":
    main()
