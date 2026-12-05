"""
update_runpod_template.py
Inspect or update RunPod template `wm-white-model-worker` (`7mfwt2hpqn`) via RunPod GraphQL API.

Examples:
  # Show current template config
  python update_runpod_template.py --show

  # Bind pre-baked V11 Docker image (cuts pod boot from ~4 min down to ~30 sec!)
  python update_runpod_template.py --image ghcr.io/xiaoceng100/wm-worker:v11

  # Revert to stock RunPod PyTorch image if needed
  python update_runpod_template.py --reset-base
"""

import argparse
import json
from pathlib import Path
import urllib.request

STOCK_BASE_IMAGE = "runpod/pytorch:2.2.0-cu1320-torch280-ubuntu2404"


def gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    url = f"https://api.runpod.io/graphql?api_key={api_key}"
    body = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "wm-template-mgr/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


def fetch_template(api_key: str, tpl_id: str) -> dict | None:
    q = """
    query {
      myself {
        podTemplates {
          id
          name
          imageName
          containerDiskInGb
          volumeInGb
          volumeMountPath
          ports
          dockerArgs
          env { key value }
        }
      }
    }
    """
    for t in gql(api_key, q)["myself"].get("podTemplates") or []:
        if t["id"] == tpl_id:
            return t
    return None


def main():
    ap = argparse.ArgumentParser(description="Inspect or update RunPod wm-white-model-worker template image")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "cluster_config.json"))
    ap.add_argument("--show", action="store_true", help="Display current template settings")
    ap.add_argument("--image", default="", help="New pre-baked Docker image (e.g. ghcr.io/xiaoceng100/wm-worker:v11)")
    ap.add_argument("--reset-base", action="store_true", help="Reset template back to stock RunPod PyTorch base image")
    ap.add_argument("--container-disk", type=int, default=50)
    ap.add_argument("--volume-gb", type=int, default=60)
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    api_key = cfg.get("runpod_api_key", "").strip()
    tpl_id = cfg.get("runpod_template_id", "7mfwt2hpqn").strip()
    tpl_name = cfg.get("runpod_template_name", "wm-white-model-worker").strip()
    if not api_key:
        raise SystemExit("runpod_api_key missing in cluster_config.json")

    cur = fetch_template(api_key, tpl_id)
    if args.show or (not args.image and not args.reset_base):
        print(json.dumps({
            "template": cur,
            "cluster_prebaked_image": bool(cfg.get("prebaked_image", False)),
        }, ensure_ascii=False, indent=2))
        return

    target_image = STOCK_BASE_IMAGE if args.reset_base else args.image.strip()
    is_prebaked = not args.reset_base

    mut = """
    mutation($input: SaveTemplateInput!) {
      saveTemplate(input: $input) {
        id
        name
        imageName
        containerDiskInGb
        volumeInGb
        volumeMountPath
        ports
      }
    }
    """
    existing_env = [{"key": e["key"], "value": e["value"]} for e in ((cur or {}).get("env") or []) if "key" in e]
    inp = {
        "id": tpl_id,
        "name": (cur or {}).get("name") or tpl_name,
        "imageName": target_image,
        "containerDiskInGb": int(args.container_disk),
        "volumeInGb": int(args.volume_gb),
        "volumeMountPath": (cur or {}).get("volumeMountPath") or "/workspace",
        "ports": (cur or {}).get("ports") or "22/tcp",
        "dockerArgs": (cur or {}).get("dockerArgs") or "",
        "env": existing_env,
        "isServerless": False,
        "startSsh": True,
        "startJupyter": False,
    }
    updated = gql(api_key, mut, {"input": inp})["saveTemplate"]
    cfg["prebaked_image"] = is_prebaked
    cfg["prebaked_image_name"] = target_image if is_prebaked else ""
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("RUNPOD_TEMPLATE_UPDATED_OK:")
    print(json.dumps({"template": updated, "prebaked_image": is_prebaked}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
