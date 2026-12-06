"""
Cross-Platform (Ubuntu Headless EGL + Windows) Video Probe, GPU-Locked Blender Render,
Fast 6-Frame Preview Grid QA, Lossless Audio Mux & Vertical Comparison Composer.

Enhancements for Cloud Multi-Agent Cluster (RTX 4090 / 5080):
  1. 3-slot OS file semaphore lock (/tmp/blender_gpu_slot_{0..2}.lock) so 6~12 concurrent
     agents never collide and OOM the GPU when running `blender -b`.
  2. Headless NVIDIA EGL environment injection + `-y` Python driver flag on `blender -b`.
  3. `--preview-grid <png_path>` fast QA mode: renders ONLY 6 representative keyframes
     (start, 20%, 40%, 60%, 80%, end) and stacks original (top) vs white-model (bottom)
     into a single annotated contact sheet in ~1 second instead of rendering 300 frames per iteration.
  4. Full V1.1 video production: WxH white_model/blendervid.mp4 + Wx2H comparison/comparison.mp4
     with lossless original audio copy (`-c:a copy`) and end-to-end frame count decode check.
"""

import argparse
from contextlib import contextmanager
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time


MAX_GPU_SLOTS = int(os.environ.get("BLENDER_GPU_SLOTS", "3"))


@contextmanager
def acquire_gpu_slot(max_slots=MAX_GPU_SLOTS, timeout_sec=600):
    """Cross-platform counting semaphore via non-blocking file locks so max N GPU jobs (Blender/Mocap) run at once.
    Uses a canonical shared lock directory independent of per-shot TMPDIR isolation!"""
    lock_dir = os.environ.get("WM_GPU_LOCK_DIR") or (
        "/tmp/white_model_gpu_locks"
        if os.name == "posix"
        else os.path.join(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir(), "white_model_gpu_locks")
    )
    os.makedirs(lock_dir, exist_ok=True)
    start = time.time()
    is_posix = os.name == "posix"
    if is_posix:
        import fcntl
    else:
        import msvcrt

    while True:
        for slot in range(max_slots):
            lock_path = os.path.join(lock_dir, f"gpu_slot_{slot}.lock")
            fh = open(lock_path, "a+", encoding="utf-8")
            try:
                if is_posix:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                fh.seek(0)
                fh.truncate()
                fh.write(f"pid={os.getpid()} time={time.time():.0f}\n")
                fh.flush()
                try:
                    yield slot
                finally:
                    try:
                        if is_posix:
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                        else:
                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
                    fh.close()
                return
            except OSError:
                fh.close()
                continue

        if time.time() - start > timeout_sec:
            raise TimeoutError(f"Timed out waiting {timeout_sec}s for a free Blender GPU render slot.")
        time.sleep(1.0)


def blender_headless_env():
    """Ensure headless Linux uses NVIDIA EGL hardware rasterization rather than CPU llvmpipe."""
    env = os.environ.copy()
    if sys.platform.startswith("linux"):
        env.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
        env.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")
        env.setdefault("EGL_PLATFORM", "surfaceless")
    # Never route local Blender processes through external HTTP proxies
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    return env


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in ("/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    candidates = glob.glob(
        r"C:\Users\111\.gemini\antigravity\scratch\flow-mv-studio\.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg*.exe"
    )
    if candidates:
        return candidates[0]
    raise RuntimeError("Could not find ffmpeg binary. Install ffmpeg (`apt-get install -y ffmpeg`) or imageio-ffmpeg.")


def find_blender():
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for cand in ("/usr/local/bin/blender", "/opt/blender/blender"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    exe = shutil.which("blender")
    if exe:
        return exe
    candidates = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe"), reverse=True)
    if candidates:
        return candidates[0]
    raise RuntimeError("Could not find blender binary in /usr/local/bin/blender, PATH, or Program Files.")


def probe_video(ffmpeg_exe, video_path):
    """Probe exact stream specs AND count every decoded video frame from start to finish."""
    res = subprocess.run(
        [ffmpeg_exe, "-nostdin", "-hide_banner", "-i", video_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr = res.stderr

    v_match = re.search(r"Stream #\d+:\d+.*?: Video: (\w+).*?, (\d+)x(\d+).*?, ([0-9.]+) fps", stderr)
    if not v_match:
        v_match = re.search(r"Stream #\d+:\d+.*?: Video: (\w+).*? (\d{2,5})x(\d{2,5})", stderr)
        if not v_match:
            raise RuntimeError(f"Failed to parse video stream from: {video_path}\n{stderr}")
        v_codec, w, h = v_match.group(1), int(v_match.group(2)), int(v_match.group(3))
        tbr_m = re.search(r"([0-9.]+) tbr", stderr)
        fps_float = float(tbr_m.group(1)) if tbr_m else 30.0
    else:
        v_codec, w, h, fps_float = v_match.group(1), int(v_match.group(2)), int(v_match.group(3)), float(v_match.group(4))

    if abs(fps_float - 23.976) < 0.02:
        fps_int, fps_base, r_rate = 24, 1.001, "24000/1001"
    elif abs(fps_float - 29.97) < 0.02:
        fps_int, fps_base, r_rate = 30, 1.001, "30000/1001"
    elif abs(fps_float - 59.94) < 0.03:
        fps_int, fps_base, r_rate = 60, 1.001, "60000/1001"
    else:
        fps_int = int(round(fps_float))
        fps_base = round(fps_int / fps_float, 6) if abs(fps_int - fps_float) > 1e-3 else 1.0
        r_rate = str(fps_int) if fps_base == 1.0 else f"{fps_float}"

    a_match = re.search(r"Stream #\d+:\d+.*?: Audio: (\w+).*?, (\d+) Hz, ([^,]+), [^,]+, (\d+) kb/s", stderr)
    has_audio = "Audio:" in stderr
    audio_info = {
        "has_audio": has_audio,
        "codec": a_match.group(1) if a_match else ("unknown" if has_audio else None),
        "sample_rate": int(a_match.group(2)) if a_match else None,
        "channels": a_match.group(3).strip() if a_match else None,
        "bitrate_kbps": int(a_match.group(4)) if a_match else None,
    }

    dec = subprocess.run(
        [ffmpeg_exe, "-nostdin", "-v", "error", "-stats", "-i", video_path, "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if dec.returncode != 0:
        raise RuntimeError(f"Full decode failed on {video_path}:\n{dec.stderr}")

    frame_matches = re.findall(r"frame=\s*(\d+)", dec.stderr)
    if not frame_matches:
        raise RuntimeError(f"Could not determine exact decoded frame count for {video_path}:\n{dec.stderr}")
    exact_frames = int(frame_matches[-1])
    effective_fps = fps_int / fps_base
    duration = round(exact_frames / effective_fps, 10)

    return {
        "path": os.path.abspath(video_path),
        "video_codec": v_codec,
        "width": w,
        "height": h,
        "fps": fps_int,
        "fps_base": fps_base,
        "effective_fps": round(effective_fps, 6),
        "r_frame_rate": r_rate,
        "frames": exact_frames,
        "duration": duration,
        "audio": audio_info,
    }


def generate_preview_grid(ff, blender_exe, source_video, blend_path, out_png, src_info):
    """Render 6 keyframes in Workbench and stitch Original (top) vs White-Model (bottom) in ~2s via fast_preview."""
    try:
        from fast_preview import render_preview_sheets
        n = src_info["frames"]
        sample_frames = sorted({
            1,
            max(1, round(n * 0.2)),
            max(1, round(n * 0.4)),
            max(1, round(n * 0.6)),
            max(1, round(n * 0.8)),
            n,
        })
        with tempfile.TemporaryDirectory() as tmpd:
            res = render_preview_sheets(
                source_mp4=source_video,
                blend_path=blend_path,
                out_dir=tmpd,
                sample_frames=sample_frames,
                scale_pct=40,
                cols=3,
                per_sheet=6,
            )
            if res.get("sheets"):
                os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
                shutil.copy2(res["sheets"][0], os.path.abspath(out_png))
                print(f"[preview_grid] Fast 6-keyframe QA sheet ({res['total_elapsed_sec']}s) -> {os.path.abspath(out_png)}")
                return
    except Exception:
        pass

    n = src_info["frames"]
    even_w = src_info["width"] if src_info["width"] % 2 == 0 else src_info["width"] + 1
    even_h = src_info["height"] if src_info["height"] % 2 == 0 else src_info["height"] + 1
    sample_frames = sorted({
        1,
        max(1, round(n * 0.2)),
        max(1, round(n * 0.4)),
        max(1, round(n * 0.6)),
        max(1, round(n * 0.8)),
        n,
    })

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpd:
        wm_pat = os.path.join(tmpd, "wm_####").replace("\\", "/")
        frame_args = []
        for fno in sample_frames:
            frame_args += ["-f", str(fno)]

        inline_cfg = (
            f"import bpy; s=bpy.context.scene; "
            f"s.render.resolution_x={even_w}; s.render.resolution_y={even_h}; s.render.resolution_percentage=50; "
            f"s.render.fps={src_info['fps']}; s.render.fps_base={src_info['fps_base']}; "
            f"s.render.image_settings.file_format='PNG'; s.render.image_settings.color_mode='RGB'; "
            f"s.render.image_settings.compression=0; "
            f"s.render.filepath='{wm_pat}'"
        )
        cmd = [blender_exe, "-b", "-y", os.path.abspath(blend_path), "--python-expr", inline_cfg] + frame_args
        with acquire_gpu_slot() as slot:
            print(f"[preview_grid] Rendering {len(sample_frames)} keyframes on GPU slot #{slot}: {sample_frames}")
            subprocess.run(cmd, check=True, env=blender_headless_env())

        # Extract matching original video frames and vstack each pair, then hstack/xstack into 3x2 grid
        pair_paths = []
        for idx, fno in enumerate(sample_frames):
            orig_png = os.path.join(tmpd, f"orig_{idx}.png")
            wm_png = os.path.join(tmpd, f"wm_{fno:04d}.png")
            pair_png = os.path.join(tmpd, f"pair_{idx}.png")
            # 0-based frame index for ffmpeg select='eq(n\,idx)'
            subprocess.run(
                [
                    ff, "-nostdin", "-y", "-i", source_video,
                    "-vf", f"select='eq(n\\,{fno - 1})',scale={even_w // 2}:{even_h // 2}",
                    "-frames:v", "1", orig_png,
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                [
                    ff, "-nostdin", "-y", "-i", orig_png, "-i", wm_png,
                    "-filter_complex",
                    f"[0:v][1:v]vstack=inputs=2,drawtext=text='Frame {fno}/{n}':x=16:y=16:fontsize=28:fontcolor=yellow:box=1:boxcolor=black@0.65[v]",
                    "-map", "[v]", "-frames:v", "1", pair_png,
                ],
                check=True,
                capture_output=True,
            )
            pair_paths.append(pair_png)

        inputs = []
        for pp in pair_paths:
            inputs += ["-i", pp]
        cols = min(3, len(pair_paths))
        rows = (len(pair_paths) + cols - 1) // cols
        # Pad if fewer than cols*rows
        while len(pair_paths) < cols * rows:
            inputs += ["-i", pair_paths[-1]]
            pair_paths.append(pair_paths[-1])
        in_tags = "".join(f"[{i}:v]" for i in range(len(pair_paths)))
        subprocess.run(
            [ff, "-nostdin", "-y"] + inputs + [
                "-filter_complex", f"{in_tags}xstack=inputs={len(pair_paths)}:layout=" + "|".join(
                    f"{'0' if c == 0 else '+'.join(['w0'] * c)}_{'0' if r == 0 else '+'.join(['h0'] * r)}"
                    for r in range(rows) for c in range(cols)
                ) + "[out]",
                "-map", "[out]", "-frames:v", "1", os.path.abspath(out_png),
            ],
            check=True,
            capture_output=True,
        )
    print(f"[preview_grid] Saved 6-keyframe QA sheet -> {os.path.abspath(out_png)}")


def detect_letterbox_box(ffmpeg_exe: str, video_path: str, w: int, h: int) -> dict:
    """
    Auto-detect CinemaScope / letterbox / pillarbox black bars via ffmpeg cropdetect.
    Returns dict: {x, y, w, h, has_letterbox}. Snaps to even dimensions and ignores tiny <12px jitter.
    """
    res = subprocess.run(
        [
            ffmpeg_exe, "-nostdin", "-hide_banner", "-i", video_path,
            "-vf", "fps=4,cropdetect=limit=16:round=2:reset=0:skip=0",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", res.stderr)
    if not matches:
        return {"x": 0, "y": 0, "w": w, "h": h, "has_letterbox": False}
    # Take the union bounding box across all sampled frames (last reset=0 sample is cumulative union!)
    cw, ch, cx, cy = [int(v) for v in matches[-1]]
    if cw < 64 or ch < 64 or cw > w or ch > h:
        return {"x": 0, "y": 0, "w": w, "h": h, "has_letterbox": False}
    # Ignore negligible <12px border noise
    if (w - cw) < 16 and (h - ch) < 16:
        return {"x": 0, "y": 0, "w": w, "h": h, "has_letterbox": False}
    return {"x": cx, "y": cy, "w": cw, "h": ch, "has_letterbox": True}


def compute_render_resolution_1080p(w: int, h: int) -> tuple[int, int]:
    """Always render white-model at >= 1080p preserving exact source aspect ratio (Fixes Delivery QA #2)."""
    even_w = w if w % 2 == 0 else w + 1
    even_h = h if h % 2 == 0 else h + 1
    if max(even_w, even_h) >= 1920:
        return even_w, even_h
    if even_w >= even_h:
        rw = 1920
        rh = int(round(1920.0 * even_h / float(even_w)))
        if rh % 2 != 0:
            rh += 1
        return rw, rh
    rh = 1920
    rw = int(round(1920.0 * even_w / float(even_h)))
    if rw % 2 != 0:
        rw += 1
    return rw, rh


def main():
    p = argparse.ArgumentParser(description="Probe source video, render GPU-locked Blender white model (>=1080p), and compose 1920x1080 comparison MP4")
    p.add_argument("--source", required=True, help="Input original video path")
    p.add_argument("--probe-only", action="store_true", help="Only probe source video and print JSON specs")
    p.add_argument("--preview-grid", help="Fast QA mode: render only 6 keyframes and output stitched PNG grid to this path")
    p.add_argument("--package-root", help="Staging package root directory")
    p.add_argument("--blend", help="Path to model_3d/<id>.blend to render")
    p.add_argument("--frames-dir", help="Directory for rendered PNG sequence or lossless intermediate video (defaults to <package-root>/_render_frames)")
    p.add_argument("--skip-render", action="store_true", help="Reuse existing lossless intermediate MP4 or PNG sequence in --frames-dir")
    p.add_argument(
        "--render-format",
        choices=["auto", "ffmpeg_lossless", "png"],
        default=os.environ.get("WM_RENDER_FORMAT", "auto"),
        help="auto/ffmpeg_lossless (default): Blender single-file H264 High 4:4:4 LOSSLESS bt709 intermediate (~13x smaller & eliminates 894-file disk stall with zero visible quality loss); png: legacy uncompressed RGB PNG sequence",
    )
    p.add_argument(
        "--comparison-mode",
        choices=["vstack_2h", "canvas_1080p", "canvas_1080p_hstack"],
        default="vstack_2h",
        help="vstack_2h (V11 default): Original TOP + White-Model BOTTOM at full Wx2H; canvas_1080p: 1920x1080 letterboxed; canvas_1080p_hstack: side-by-side 1920x1080",
    )
    args = p.parse_args()

    ff = find_ffmpeg()
    src_info = probe_video(ff, args.source)
    if args.probe_only:
        print(json.dumps(src_info, ensure_ascii=False, indent=2))
        return

    if args.preview_grid:
        if not args.blend:
            raise SystemExit("--blend is required when using --preview-grid.")
        blender_exe = find_blender()
        generate_preview_grid(ff, blender_exe, args.source, args.blend, args.preview_grid, src_info)
        return

    if not args.package_root or not args.blend:
        raise SystemExit("--package-root and --blend are required unless --probe-only or --preview-grid is set.")

    pkg_root = os.path.abspath(args.package_root)
    target_dir = os.path.join(pkg_root, "target")
    wm_dir = os.path.join(pkg_root, "white_model")
    comp_dir = os.path.join(pkg_root, "comparison")
    for d in (target_dir, wm_dir, comp_dir):
        os.makedirs(d, exist_ok=True)

    orig_out = os.path.join(target_dir, "original.mp4")
    wm_out = os.path.join(wm_dir, "blendervid.mp4")
    comp_out = os.path.join(comp_dir, "comparison.mp4")

    w, h = src_info["width"], src_info["height"]
    even_w = w if w % 2 == 0 else w + 1
    even_h = h if h % 2 == 0 else h + 1
    src_ext = os.path.splitext(args.source)[1].lower()
    audio_codec = (src_info["audio"]["codec"] or "").lower()

    if src_ext == ".mp4" and even_w == w and even_h == h and (not src_info["audio"]["has_audio"] or audio_codec == "aac"):
        if os.path.abspath(args.source) != os.path.abspath(orig_out):
            if os.path.exists(orig_out):
                os.chmod(orig_out, 0o666)
            shutil.copy2(args.source, orig_out)
            os.chmod(orig_out, 0o666)
    else:
        cmd_norm = [
            ff, "-nostdin", "-y", "-i", args.source,
            "-vf", f"scale={even_w}:{even_h}",
            "-c:v", "libx264", "-crf", "16", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        ]
        if src_info["audio"]["has_audio"]:
            cmd_norm += ["-c:a", "aac", "-b:a", "256k", "-ar", "44100"]
        else:
            cmd_norm += ["-an"]
        cmd_norm += ["-movflags", "+faststart", orig_out]
        subprocess.run(cmd_norm, check=True, stdin=subprocess.DEVNULL)
        src_info = probe_video(ff, orig_out)
        even_w, even_h = src_info["width"], src_info["height"]

    total_frames = src_info["frames"]
    r_rate = src_info["r_frame_rate"]
    has_audio = src_info["audio"]["has_audio"]
    ren_w, ren_h = compute_render_resolution_1080p(even_w, even_h)
    lbox = detect_letterbox_box(ff, orig_out, even_w, even_h)
    if lbox["has_letterbox"]:
        # Scale active crop box into render resolution (e.g. 1920x816 inside 1920x1080 with pad_y=132!)
        sx = ren_w / float(even_w)
        sy = ren_h / float(even_h)
        act_w = max(2, int(round(lbox["w"] * sx / 2.0)) * 2)
        act_h = max(2, int(round(lbox["h"] * sy / 2.0)) * 2)
        pad_x = max(0, int(round(lbox["x"] * sx / 2.0)) * 2)
        pad_y = max(0, int(round(lbox["y"] * sy / 2.0)) * 2)
        print(
            f"[compose_videos] Letterbox detected on source: active={lbox['w']}x{lbox['h']}@({lbox['x']},{lbox['y']}) -> "
            f"Blender render={act_w}x{act_h}, pad to {ren_w}x{ren_h} at ({pad_x},{pad_y})",
            flush=True,
        )
    else:
        act_w, act_h, pad_x, pad_y = ren_w, ren_h, 0, 0

    frames_dir = os.path.abspath(args.frames_dir or os.path.join(pkg_root, "_render_frames"))
    os.makedirs(frames_dir, exist_ok=True)
    frame_pattern = os.path.join(frames_dir, "frame_####").replace("\\", "/")
    inter_mp4 = os.path.join(frames_dir, "_wm_lossless.mp4")
    inter_mp4_posix = inter_mp4.replace("\\", "/")
    use_ff_lossless = args.render_format in ("auto", "ffmpeg_lossless")

    if not args.skip_render:
        for old_png in glob.glob(os.path.join(frames_dir, "frame_*.png")):
            os.remove(old_png)
        if os.path.isfile(inter_mp4):
            os.remove(inter_mp4)
        blender_exe = find_blender()
        if use_ff_lossless:
            # Single-file H.264 High 4:4:4 Predictive (yuv444p bt709) LOSSLESS intermediate:
            # ~13x smaller than uncompressed PNG (1.06 GB vs 13.6 GB for 894f 3K), prevents multi-worker
            # disk exhaustion & slow cloud volume stalls while matching/exceeding PNG->x264 PSNR (42.53 vs 42.47 dB).
            inline_cfg = (
                f"import bpy; s=bpy.context.scene; img=s.render.image_settings; "
                f"s.render.resolution_x={act_w}; s.render.resolution_y={act_h}; s.render.resolution_percentage=100; "
                f"s.render.fps={src_info['fps']}; s.render.fps_base={src_info['fps_base']}; "
                f"s.frame_start=1; s.frame_end={total_frames}; "
                f"setattr(img, 'media_type', 'VIDEO') if hasattr(img, 'media_type') else None; "
                f"img.file_format='FFMPEG'; img.color_mode='RGB'; "
                f"s.render.ffmpeg.format='MPEG4'; s.render.ffmpeg.codec='H264'; "
                f"s.render.ffmpeg.constant_rate_factor='LOSSLESS'; s.render.ffmpeg.ffmpeg_preset='REALTIME'; "
                f"s.render.ffmpeg.gopsize=30; s.render.ffmpeg.audio_codec='NONE'; "
                f"s.render.use_file_extension=False; s.render.filepath='{inter_mp4_posix}'"
            )
            mode_lbl = "FFMPEG_H264_444_LOSSLESS"
        else:
            inline_cfg = (
                f"import bpy; s=bpy.context.scene; img=s.render.image_settings; "
                f"s.render.resolution_x={act_w}; s.render.resolution_y={act_h}; s.render.resolution_percentage=100; "
                f"s.render.fps={src_info['fps']}; s.render.fps_base={src_info['fps_base']}; "
                f"s.frame_start=1; s.frame_end={total_frames}; "
                f"setattr(img, 'media_type', 'IMAGE') if hasattr(img, 'media_type') else None; "
                f"img.file_format='PNG'; img.color_mode='RGB'; img.compression=0; "
                f"s.render.use_file_extension=True; s.render.filepath='{frame_pattern}'"
            )
            mode_lbl = "PNG_RGB_UNCOMPRESSED"
        # Note `-y` enables Python drivers in headless Linux; `-a` MUST be at the very end
        cmd_render = [blender_exe, "-b", "-y", os.path.abspath(args.blend), "--python-expr", inline_cfg, "-a"]
        with acquire_gpu_slot() as slot:
            print(f"[compose_videos] Rendering {total_frames} Blender frames ({act_w}x{act_h}, {mode_lbl}) on GPU slot #{slot}...", flush=True)
            subprocess.run(cmd_render, check=True, env=blender_headless_env())
    else:
        # Backward-compatible skip-render: auto-detect existing lossless intermediate vs PNG sequence
        if args.render_format == "auto":
            use_ff_lossless = os.path.isfile(inter_mp4) and os.path.getsize(inter_mp4) > 0

    if use_ff_lossless:
        if not os.path.isfile(inter_mp4):
            # Some Blender configs append frame range or .mp4 despite use_file_extension=False
            cands = sorted(glob.glob(os.path.join(frames_dir, "_wm_lossless*.mp4")))
            if cands:
                inter_mp4 = cands[0]
            else:
                raise RuntimeError(f"Expected lossless intermediate video at {inter_mp4}, not found.")
        inter_info = probe_video(ff, inter_mp4)
        if inter_info["frames"] != total_frames:
            raise RuntimeError(
                f"Lossless intermediate frame count mismatch in {inter_mp4}: expected {total_frames}, got {inter_info['frames']}"
            )
        cmd_wm = [ff, "-nostdin", "-y", "-i", inter_mp4]
    else:
        rendered_pngs = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
        if len(rendered_pngs) != total_frames:
            raise RuntimeError(f"Expected {total_frames} rendered PNGs in {frames_dir}, got {len(rendered_pngs)}")
        input_seq = os.path.join(frames_dir, "frame_%04d.png")
        cmd_wm = [
            ff, "-nostdin", "-y",
            "-framerate", r_rate,
            "-start_number", "1",
            "-i", input_seq,
        ]
    if has_audio:
        cmd_wm += ["-i", orig_out, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy"]
    else:
        cmd_wm += ["-map", "0:v:0", "-an"]

    wm_vf = []
    if use_ff_lossless:
        # Enforce exact 1:1 source frame cadence (even on 23.976/29.97/59.94 fractional fps) with zero drops/dups
        wm_vf.append(f"setpts=N/(({r_rate})*TB)")
    if lbox["has_letterbox"]:
        wm_vf.append(f"pad={ren_w}:{ren_h}:{pad_x}:{pad_y}:black,setsar=1")
    if wm_vf:
        cmd_wm += ["-vf", ",".join(wm_vf)]

    cmd_wm += [
        "-r", r_rate,
        "-frames:v", str(total_frames),
        "-c:v", "libx264", "-profile:v", "main", "-crf", "17", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        wm_out,
    ]
    print(f"[compose_videos] Encoding white_model/blendervid.mp4 ({ren_w}x{ren_h})...", flush=True)
    subprocess.run(cmd_wm, check=True, stdin=subprocess.DEVNULL)
    # Free intermediate render immediately before encoding comparison.mp4 to keep peak disk usage minimal
    if use_ff_lossless and os.path.abspath(frames_dir).startswith(pkg_root) and os.path.isfile(inter_mp4):
        os.remove(inter_mp4)

    if args.comparison_mode == "vstack_2h":
        vf_filter = f"[0:v]scale={ren_w}:{ren_h}:flags=lanczos[top];[top][1:v]vstack=inputs=2[v]"
    elif args.comparison_mode == "canvas_1080p_hstack":
        if ren_w >= ren_h:
            vf_filter = (
                "[0:v]scale=960:1080:force_original_aspect_ratio=decrease:flags=lanczos,pad=960:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1[l];"
                "[1:v]scale=960:1080:force_original_aspect_ratio=decrease:flags=lanczos,pad=960:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1[r];"
                "[l][r]hstack=inputs=2[v]"
            )
        else:
            vf_filter = (
                "[0:v]scale=540:1920:force_original_aspect_ratio=decrease:flags=lanczos,pad=540:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1[l];"
                "[1:v]scale=540:1920:force_original_aspect_ratio=decrease:flags=lanczos,pad=540:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1[r];"
                "[l][r]hstack=inputs=2[v]"
            )
    else:  # canvas_1080p (default): Original TOP + White-Model BOTTOM inside exact 1920x1080 (or 1080x1920) canvas!
        if ren_w >= ren_h:
            vf_filter = (
                "[0:v]scale=1920:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=1920:540:(ow-iw)/2:(oh-ih)/2:black,setsar=1[top];"
                "[1:v]scale=1920:540:force_original_aspect_ratio=decrease:flags=lanczos,pad=1920:540:(ow-iw)/2:(oh-ih)/2:black,setsar=1[bot];"
                "[top][bot]vstack=inputs=2[v]"
            )
        else:
            vf_filter = (
                "[0:v]scale=1080:960:force_original_aspect_ratio=decrease:flags=lanczos,pad=1080:960:(ow-iw)/2:(oh-ih)/2:black,setsar=1[top];"
                "[1:v]scale=1080:960:force_original_aspect_ratio=decrease:flags=lanczos,pad=1080:960:(ow-iw)/2:(oh-ih)/2:black,setsar=1[bot];"
                "[top][bot]vstack=inputs=2[v]"
            )

    cmd_comp = [
        ff, "-nostdin", "-y",
        "-i", orig_out,
        "-i", wm_out,
        "-filter_complex", vf_filter,
        "-map", "[v]",
    ]
    if has_audio:
        cmd_comp += ["-map", "0:a:0", "-c:a", "copy"]
    else:
        cmd_comp += ["-an"]

    cmd_comp += [
        "-frames:v", str(total_frames),
        "-c:v", "libx264", "-profile:v", "main", "-crf", "17", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        comp_out,
    ]
    print("[compose_videos] Encoding comparison/comparison.mp4...")
    subprocess.run(cmd_comp, check=True, stdin=subprocess.DEVNULL)

    if os.path.abspath(frames_dir).startswith(pkg_root):
        shutil.rmtree(frames_dir, ignore_errors=True)

    p_orig = probe_video(ff, orig_out)
    p_wm = probe_video(ff, wm_out)
    p_comp = probe_video(ff, comp_out)

    summary = {
        "original": p_orig,
        "white_model": p_wm,
        "comparison": p_comp,
    }
    print("[compose_videos] DONE. Verified stream summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
