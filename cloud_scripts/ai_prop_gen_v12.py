"""
ai_prop_gen_v12.py — V12.5 P2 on-demand single-image AI 3D low-poly prop generator (RTX 4090).

Use ONLY for rare hero props that `previs_props.py` cannot build (sculptures, exotic weapons, antique vases,
special machinery, animals). NEVER for mannequins, walls or ordinary chairs/tables (keeps scene.json tiny and
topology clean). Output GLB is then imported in Blender with `previs_props.import_ai_prop(...)`, which decimates
to 800-1500 faces, grounds it at Z=0 and FORCES the white-model colour card material.

Backends:
  - hunyuan3d (default): Tencent `Hunyuan3D-2mini` shape-only DiT (`hy3dgen`), ~6 GB VRAM, ~10-25 s.
      License: Tencent Hunyuan Community License (NOT valid in EU / UK / South Korea; see model card).
  - trellis: Microsoft `TRELLIS-image-large` (MIT code; some CUDA deps carry their own licenses).
Both are installed on demand on the GPU node with `bash cloud_scripts/install_ai3d_on_gpu.sh`.

Usage:
  python ai_prop_gen_v12.py --image crop.png --out prop.glb [--backend hunyuan3d|trellis]
  python ai_prop_gen_v12.py --video src.mp4 --frame 120 --bbox 640,300,980,720 --out vase.glb
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import time


def backend_ready(backend: str) -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
    except Exception as exc:
        return False, f"torch unavailable ({exc})"
    if backend == "hunyuan3d":
        ok = importlib.util.find_spec("hy3dgen") is not None
        return ok, "hy3dgen ready" if ok else "hy3dgen not installed (run install_ai3d_on_gpu.sh)"
    if backend == "trellis":
        ok = importlib.util.find_spec("trellis") is not None
        return ok, "trellis ready" if ok else "trellis not installed (run install_ai3d_on_gpu.sh --trellis)"
    return False, f"unknown backend {backend}"


def load_input_image(image: str = "", video: str = "", frame: int = 0, bbox: str = "", pad: float = 0.08):
    """Return an RGBA PIL image of the prop (crop from a video frame when --video/--frame/--bbox given)."""
    from PIL import Image

    if image:
        return Image.open(image).convert("RGBA")
    if not (video and frame > 0 and bbox):
        raise ValueError("Provide --image, or --video + --frame (1-based) + --bbox x0,y0,x1,y1")
    import cv2

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame - 1))
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame {frame} from {video}")
    x0, y0, x1, y1 = [float(v) for v in bbox.split(",")]
    h, w = fr.shape[:2]
    pw, ph = (x1 - x0) * pad, (y1 - y0) * pad
    xa, ya = int(max(0, x0 - pw)), int(max(0, y0 - ph))
    xb, yb = int(min(w, x1 + pw)), int(min(h, y1 + ph))
    crop = cv2.cvtColor(fr[ya:yb, xa:xb], cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop).convert("RGBA")


def _ensure_alpha(img):
    """Remove background if the image has no meaningful alpha (uses hy3dgen's remover when present, else rembg)."""
    alpha = img.getchannel("A")
    if alpha.getextrema()[0] < 250:
        return img
    if importlib.util.find_spec("hy3dgen") is not None:
        from hy3dgen.rembg import BackgroundRemover

        return BackgroundRemover()(img.convert("RGB"))
    if importlib.util.find_spec("rembg") is not None:
        from rembg import remove

        return remove(img)
    raise RuntimeError("Input has no alpha and no background remover available (install hy3dgen or rembg).")


def generate_glb(img, out_path: Path, backend: str = "hunyuan3d", seed: int = 12345, steps: int = 30) -> dict:
    ok, note = backend_ready(backend)
    if not ok:
        raise RuntimeError(f"AI 3D backend '{backend}' not ready: {note}")
    import torch

    t0 = time.time()
    img = _ensure_alpha(img)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "hunyuan3d":
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            "tencent/Hunyuan3D-2mini", subfolder="hunyuan3d-dit-v2-mini", variant="fp16"
        )
        mesh = pipe(
            image=img, num_inference_steps=int(steps), octree_resolution=256, num_chunks=20000,
            generator=torch.manual_seed(int(seed)), output_type="trimesh",
        )[0]
        mesh.export(str(out_path))
        n_faces = int(len(mesh.faces))
    else:
        import numpy as np
        import trimesh
        from trellis.pipelines import TrellisImageTo3DPipeline

        pipe = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
        pipe.cuda()
        outs = pipe.run(img, seed=int(seed), formats=["mesh"])
        m = outs["mesh"][0]
        verts = m.vertices.detach().cpu().numpy() if hasattr(m.vertices, "detach") else np.asarray(m.vertices)
        faces = m.faces.detach().cpu().numpy() if hasattr(m.faces, "detach") else np.asarray(m.faces)
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        tm.export(str(out_path))
        n_faces = int(len(tm.faces))
    del pipe
    torch.cuda.empty_cache()
    return {"backend": backend, "out": str(out_path), "raw_faces": n_faces, "elapsed_s": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser(description="V12.5 on-demand single-image AI 3D prop generator (rare hero props only)")
    ap.add_argument("--image", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--frame", type=int, default=0, help="1-based frame for --video crop")
    ap.add_argument("--bbox", default="", help="x0,y0,x1,y1 pixels for --video crop")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=("hunyuan3d", "trellis"), default="hunyuan3d")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    img = load_input_image(a.image, a.video, a.frame, a.bbox)
    res = generate_glb(img, Path(a.out), backend=a.backend, seed=a.seed, steps=a.steps)
    print(f"AI_PROP_GLB_OK | {res}")
    print("Next (Blender): previs_props.import_ai_prop(glb_path, name, target_faces=1200, handheld=<bool>, height_m=<m>)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"AI_PROP_GEN_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
