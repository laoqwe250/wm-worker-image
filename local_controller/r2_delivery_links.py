#!/usr/bin/env python3
"""
r2_delivery_links.py (V12.18 Cloudflare R2 Direct HTTPS Download Links + Live Receiver Web Portal)

Zero-dependency (Python stdlib AWS SigV4) per-shot streaming delivery receiver for private
Cloudflare R2 buckets ($0 egress bandwidth fees!):
  1. Generate real 7-day presigned HTTPS GET links for every finished shot's V1.1 trio:
       - `{shot_id}.zip` (forces browser download via Content-Disposition: attachment)
       - `comparison.mp4` (inline playback in browser or download)
       - `{shot_id}.zip.sha256`
     (Or clean permanent links automatically if `r2_public_base_url` is set in `cluster_config.json`.)
  2. Export `download_links.json`, `download_links.csv`, `download_links.txt`, and single-file
     `delivery_portal.html` (auto-refreshing receiver page showing newest completed clips first!).
  3. `--publish-index`: uploads `delivery_portal.html` to `<rclone_dest>/live_index/index.html`
     and writes ONE shareable 7-day HTTPS URL into `LIVE_PORTAL_URL.txt` so opening that single
     link in any browser/phone lists every finished video live!
  4. `--serve --port 8788`: starts a lightweight local / LAN live HTTP receiver portal
     (`http://127.0.0.1:8788`) that auto-refreshes every 15s, plays `comparison.mp4` inline,
     and redirects/streams `.zip` downloads from local disk (if synced) or R2 presigned URL
     without exposing long-term API keys in the browser URL!
  5. `send_shot_webhook()`: optional instant per-shot push notification for Feishu, DingTalk,
     WeCom, Discord, Telegram, or generic JSON endpoints the exact second a clip turns PASS.

SECURITY NOTE: Never print `access_key_id`, `secret_access_key`, or full presigned query strings
to public logs; write full signed links only to local files inside `<output-dir>/`.
"""
from __future__ import annotations

import argparse
import configparser
import csv
import datetime as _dt
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser

CLUSTER_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = CLUSTER_ROOT / "cluster_config.json"
DEFAULT_RCLONE_CONF = CLUSTER_ROOT / "rclone.conf"
RCLONE_EXE = CLUSTER_ROOT / "tools" / "rclone" / "rclone.exe"

# Cloudflare R2 S3 SigV4 maximum presigned TTL is 7 days (604800 seconds)
MAX_PRESIGN_SEC = 604800


def _rclone_bin() -> str:
    return str(RCLONE_EXE) if RCLONE_EXE.is_file() else (shutil.which("rclone") or "rclone")


def _direct_env() -> dict:
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(k, None)
    return env


def parse_rclone_dest(rclone_dest: str) -> tuple[str, str, str]:
    """Parse `'r2:wm-deliveries/wm_v11'` -> `('r2', 'wm-deliveries', 'wm_v11')`."""
    raw = (rclone_dest or "").strip().rstrip("/")
    if ":" not in raw:
        raise ValueError(f"Invalid rclone remote path (expected remote:bucket/prefix): {rclone_dest!r}")
    remote, rest = raw.split(":", 1)
    rest = rest.lstrip("/")
    if "/" in rest:
        bucket, prefix = rest.split("/", 1)
    else:
        bucket, prefix = rest, ""
    if not remote or not bucket:
        raise ValueError(f"Missing remote or bucket in rclone_dest: {rclone_dest!r}")
    return remote.strip(), bucket.strip(), prefix.strip("/")


def load_r2_credentials(rclone_conf: Path = DEFAULT_RCLONE_CONF, remote_name: str = "r2") -> dict | None:
    """Read S3 endpoint & keys from rclone.conf (never raises on missing file; returns None)."""
    rp = Path(rclone_conf)
    if not rp.is_file():
        return None
    cp = configparser.ConfigParser()
    cp.read(rp, encoding="utf-8")
    if remote_name not in cp:
        return None
    sec = cp[remote_name]
    ak = (sec.get("access_key_id") or "").strip()
    sk = (sec.get("secret_access_key") or "").strip()
    ep = (sec.get("endpoint") or "").strip().rstrip("/")
    region = (sec.get("region") or "auto").strip() or "auto"
    if not (ak and sk and ep):
        return None
    if "://" not in ep:
        ep = "https://" + ep
    return {
        "access_key_id": ak,
        "secret_access_key": sk,
        "endpoint": ep,
        "region": region,
    }


def _sign_hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_signing_key(secret_key: str, date_stamp: str, region: str, service: str = "s3") -> bytes:
    k_date = _sign_hmac(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _sign_hmac(k_date, region)
    k_service = _sign_hmac(k_region, service)
    return _sign_hmac(k_service, "aws4_request")


def _rfc3986_encode(val: str, safe: str = "-_.~") -> str:
    return urllib.parse.quote(str(val), safe=safe)


def presign_s3_get(
    creds: dict,
    bucket: str,
    object_key: str,
    expires_sec: int = MAX_PRESIGN_SEC,
    download_filename: str = "",
    content_type: str = "",
    now_utc: _dt.datetime | None = None,
) -> str:
    """Generate a path-style AWS Signature V4 presigned HTTPS GET URL compatible with Cloudflare R2."""
    ttl = max(60, min(MAX_PRESIGN_SEC, int(expires_sec)))
    dt = now_utc or _dt.datetime.now(_dt.timezone.utc)
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt.strftime("%Y%m%d")
    region = creds.get("region") or "auto"
    service = "s3"

    parsed = urllib.parse.urlsplit(creds["endpoint"])
    scheme = (parsed.scheme or "https").lower()
    host = parsed.netloc
    base_path = (parsed.path or "").rstrip("/")

    key_clean = object_key.lstrip("/")
    encoded_bucket = _rfc3986_encode(bucket, safe="-_.~")
    encoded_key = "/".join(_rfc3986_encode(seg, safe="-_.~") for seg in key_clean.split("/"))
    canonical_uri = f"{base_path}/{encoded_bucket}/{encoded_key}"

    cred_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    query_params: dict[str, str] = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{creds['access_key_id']}/{cred_scope}",
        "X-Amz-Date": amz_date,
        "X-Amz-Expires": str(ttl),
        "X-Amz-SignedHeaders": "host",
    }
    if download_filename:
        safe_fn = download_filename.replace('"', "").replace("\r", "").replace("\n", "")
        query_params["response-content-disposition"] = f'attachment; filename="{safe_fn}"'
    if content_type:
        query_params["response-content-type"] = content_type

    canonical_qs = "&".join(
        f"{_rfc3986_encode(k)}={_rfc3986_encode(v)}"
        for k, v in sorted(query_params.items(), key=lambda kv: kv[0])
    )
    canonical_headers = f"host:{host}\n"
    canonical_request = "\n".join([
        "GET",
        canonical_uri,
        canonical_qs,
        canonical_headers,
        "host",
        "UNSIGNED-PAYLOAD",
    ])
    string_to_sign = "\n".join([
        "AWS4-HMAC-SHA256",
        amz_date,
        cred_scope,
        hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
    ])
    signing_key = _sigv4_signing_key(creds["secret_access_key"], date_stamp, region, service)
    signature = hmac.new(signing_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{scheme}://{host}{canonical_uri}?{canonical_qs}&X-Amz-Signature={signature}"


def build_object_url(
    object_key: str,
    bucket: str,
    creds: dict | None,
    public_base_url: str = "",
    expires_sec: int = MAX_PRESIGN_SEC,
    download_filename: str = "",
    content_type: str = "",
) -> str:
    """Return permanent public URL if `r2_public_base_url` is configured, else 7-day SigV4 presigned URL."""
    pub = (public_base_url or "").strip().rstrip("/")
    if pub:
        enc_key = "/".join(_rfc3986_encode(seg, safe="-_.~") for seg in object_key.lstrip("/").split("/"))
        return f"{pub}/{enc_key}"
    if creds is None:
        return ""
    return presign_s3_get(
        creds,
        bucket,
        object_key,
        expires_sec=expires_sec,
        download_filename=download_filename,
        content_type=content_type,
    )


def build_shot_links(
    shot_id: str,
    rclone_dest: str,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
    public_base_url: str = "",
    expires_sec: int = MAX_PRESIGN_SEC,
    zip_name: str = "",
    zip_bytes: int = 0,
    zip_sha256: str = "",
    comparison_bytes: int = 0,
    critic_score: float | None = None,
    video_duration_sec: float = 0.0,
    finished_at: float = 0.0,
    local_dir: str = "",
    repair: bool = False,
) -> dict:
    """Construct complete V1.1 download links for one finished shot."""
    zn = zip_name or f"{shot_id}.zip"
    remote, bucket, prefix = parse_rclone_dest(rclone_dest)
    creds = None if (public_base_url or "").strip() else load_r2_credentials(rclone_conf, remote_name=remote)
    sub = f"repair/{shot_id}/v2" if repair else f"data/{shot_id}/v1"
    base_key = f"{prefix}/{sub}" if prefix else sub

    zip_key = f"{base_key}/{zn}"
    comp_key = f"{base_key}/comparison.mp4"
    sha_key = f"{base_key}/{zn}.sha256"

    ttl = max(60, min(MAX_PRESIGN_SEC, int(expires_sec)))
    exp_ts = 0 if (public_base_url or "").strip() else int(time.time()) + ttl
    exp_str = "永久 (自定义域名)" if not exp_ts else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(exp_ts))

    return {
        "shot_id": shot_id,
        "version": "v2" if repair else "v1",
        "zip_name": zn,
        "zip_bytes": int(zip_bytes or 0),
        "zip_sha256": str(zip_sha256 or ""),
        "comparison_bytes": int(comparison_bytes or 0),
        "critic_score": critic_score,
        "video_duration_sec": round(float(video_duration_sec or 0.0), 2),
        "finished_at": float(finished_at or time.time()),
        "r2_dir": f"{remote}:{bucket}/{base_key}",
        "r2_zip_key": zip_key,
        "r2_comparison_key": comp_key,
        "r2_sha256_key": sha_key,
        "zip_url": build_object_url(zip_key, bucket, creds, public_base_url, ttl, download_filename=zn, content_type="application/zip"),
        "comparison_url": build_object_url(comp_key, bucket, creds, public_base_url, ttl, content_type="video/mp4"),
        "comparison_dl_url": build_object_url(comp_key, bucket, creds, public_base_url, ttl, download_filename=f"{shot_id}_comparison.mp4", content_type="video/mp4"),
        "sha256_url": build_object_url(sha_key, bucket, creds, public_base_url, ttl, download_filename=f"{zn}.sha256", content_type="text/plain; charset=utf-8"),
        "local_dir": str(local_dir or ""),
        "expires_at": exp_ts,
        "expires_str": exp_str,
        "link_mode": "public" if (public_base_url or "").strip() else ("presigned_sigv4" if creds else "none"),
    }


def list_r2_completed_trios(rclone_dest: str, rclone_conf: Path = DEFAULT_RCLONE_CONF) -> list[dict]:
    """Scan R2 via `rclone lsjson` for all completed V1.1 trios (atomic marker: `.zip` + `.zip.sha256` present)."""
    cmd = [_rclone_bin()]
    if Path(rclone_conf).is_file():
        cmd += ["--config", str(rclone_conf)]
    cmd += ["lsjson", "--files-only", "-R", f"{rclone_dest.rstrip('/')}/data"]
    pr = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=_direct_env(), timeout=60)
    if pr.returncode != 0:
        return []
    try:
        items = json.loads(pr.stdout or "[]")
    except Exception:
        return []
    grouped: dict[str, dict] = {}
    for it in items:
        rel = str(it.get("Path") or "").replace("\\", "/")
        parts = rel.split("/")
        if len(parts) != 3 or parts[1] != "v1":
            continue
        sid, _, fn = parts
        g = grouped.setdefault(sid, {"shot_id": sid, "zip_name": "", "zip_bytes": 0, "comparison_bytes": 0, "has_sha": False, "mod_ts": 0.0})
        sz = int(it.get("Size") or 0)
        mt = str(it.get("ModTime") or "")
        if mt:
            try:
                ts = _dt.datetime.fromisoformat(mt.replace("Z", "+00:00")).timestamp()
                g["mod_ts"] = max(g["mod_ts"], ts)
            except Exception:
                pass
        if fn.endswith(".zip.sha256"):
            g["has_sha"] = True
        elif fn.endswith(".zip"):
            g["zip_name"] = fn
            g["zip_bytes"] = sz
        elif fn == "comparison.mp4":
            g["comparison_bytes"] = sz
    ready = [g for g in grouped.values() if g["zip_name"] and g["has_sha"]]
    ready.sort(key=lambda x: (-x["mod_ts"], x["shot_id"]))
    return ready


_PORTAL_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>白模成品实时接收中心 — __TITLE__</title>
<style>
  :root { --bg:#0c1017; --card:#141a24; --card2:#1a2230; --bd:#283347; --txt:#e8edf7; --mut:#8c98b0; --blue:#3b82f6; --grn:#22c55e; --cyn:#22d3ee; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--txt); }
  header { position:sticky; top:0; z-index:10; background:rgba(12,16,23,.95); backdrop-filter:blur(10px); border-bottom:1px solid var(--bd); padding:14px 20px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }
  h1 { margin:0; font-size:18px; display:flex; align-items:center; gap:8px; }
  .pill { font-size:11px; padding:2px 8px; border-radius:99px; background:#163022; color:#86efac; border:1px solid #22c55e; }
  .sub { font-size:12px; color:var(--mut); margin-top:3px; }
  .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  input[type=text] { background:var(--card2); border:1px solid var(--bd); color:var(--txt); border-radius:7px; padding:7px 11px; font-size:13px; min-width:210px; }
  button, a.btn { background:var(--card2); color:var(--txt); border:1px solid var(--bd); border-radius:7px; padding:6px 11px; font-size:12.5px; text-decoration:none; cursor:pointer; display:inline-flex; align-items:center; gap:5px; }
  button:hover, a.btn:hover { border-color:var(--blue); background:#222c3f; }
  a.btn.dl { background:#1d4ed8; border-color:#3b82f6; color:#fff; font-weight:600; }
  a.btn.dl:hover { background:#1e40af; }
  a.btn.play { background:#14532d; border-color:#22c55e; color:#dcfce7; font-weight:600; }
  .stats { display:flex; flex-wrap:wrap; gap:10px; padding:12px 20px; border-bottom:1px solid var(--bd); background:#10151f; font-size:13px; color:var(--mut); }
  .stats b { color:var(--txt); }
  .wrap { padding:14px 20px 36px; overflow-x:auto; }
  table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--bd); border-radius:10px; overflow:hidden; font-size:13px; }
  th, td { padding:10px 12px; border-bottom:1px solid #1e2636; text-align:left; vertical-align:middle; }
  th { background:#18202e; color:var(--mut); font-weight:600; font-size:12px; white-space:nowrap; }
  tr:hover td { background:#17202e; }
  .mono { font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:12.5px; }
  .acts { display:flex; flex-wrap:wrap; gap:6px; }
  .empty { text-align:center; padding:56px 20px; color:var(--mut); }
  .modal { position:fixed; inset:0; background:rgba(5,7,11,.92); display:none; flex-direction:column; align-items:center; justify-content:center; z-index:99; padding:20px; }
  .modal.open { display:flex; }
  .modal video { max-width:95vw; max-height:80vh; border-radius:8px; border:1px solid var(--bd); background:#000; }
  .mhead { width:min(1100px,95vw); display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
  .toast { position:fixed; bottom:18px; right:18px; background:#14532d; color:#dcfce7; border:1px solid #22c55e; padding:8px 14px; border-radius:8px; font-size:12.5px; display:none; z-index:120; }
</style>
</head>
<body>
<header>
  <div>
    <h1>📦 白模成品实时接收中心 <span class="pill" id="liveBadge">逐条即时更新</span></h1>
    <div class="sub" id="subInfo"></div>
  </div>
  <div class="bar">
    <input type="text" id="q" placeholder="搜索 shot_id..." oninput="render()" />
    <button onclick="copyAllZipUrls()">复制全部 ZIP 下载链接</button>
    <button onclick="exportTxt()">导出链接清单 (.txt)</button>
    <button onclick="refreshNow()">🔄 立即刷新</button>
  </div>
</header>
<div class="stats" id="stats"></div>
<div class="wrap">
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>成品编号 (shot_id)</th>
        <th>完成时间</th>
        <th>时长 / 评分</th>
        <th>ZIP 大小</th>
        <th>SHA-256 (前12位)</th>
        <th>本地状态</th>
        <th>即时下载 / 预览</th>
      </tr>
    </thead>
    <tbody id="tbody"></tbody>
  </table>
  <div class="empty" id="empty" style="display:none">暂无已完成的成品（云端每做完 1 条会自动出现在这里，页面每 15 秒自动刷新）。</div>
</div>
<div class="modal" id="vmodal" onclick="if(event.target===this)closeVid()">
  <div class="mhead">
    <b class="mono" id="vtitle"></b>
    <div style="display:flex;gap:8px">
      <a class="btn dl" id="vdl" href="#" target="_blank" rel="noopener">⬇ 下载对比视频</a>
      <button onclick="closeVid()">关闭 (Esc)</button>
    </div>
  </div>
  <video id="vplayer" controls autoplay loop playsinline></video>
</div>
<div class="toast" id="toast"></div>
<script id="portal-data" type="application/json">__DATA_JSON__</script>
<script>
let DATA = JSON.parse(document.getElementById('portal-data').textContent);
const IS_LIVE_SERVER = __IS_LIVE_SERVER__;

function esc(s){ return String(s??'').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function fmtB(b){ if(!b)return '-'; if(b>=1e9)return (b/1e9).toFixed(2)+' GB'; if(b>=1e6)return (b/1e6).toFixed(1)+' MB'; return Math.round(b/1e3)+' KB'; }
function fmtT(ts){ if(!ts)return '-'; return new Date(ts*1000).toLocaleString(); }
function toast(msg){ const el=document.getElementById('toast'); el.textContent=msg; el.style.display='block'; setTimeout(()=>el.style.display='none', 2200); }

function render(){
  const items = (DATA.items || []);
  const q = (document.getElementById('q').value||'').trim().toLowerCase();
  const list = q ? items.filter(x => (x.shot_id||'').toLowerCase().includes(q)) : items;
  const totBytes = items.reduce((a,b)=>a+(b.zip_bytes||0), 0);
  const syncedCnt = items.filter(x=>x.local_ready).length;
  document.getElementById('subInfo').textContent =
    `来源: ${DATA.rclone_dest || '本地目录'} · 更新于 ${DATA.generated_at || '-'} · 链接有效期: ${DATA.expires_str || '-'}`;
  document.getElementById('stats').innerHTML =
    `<span>已完成成品: <b>${items.length}</b> 条</span>` +
    `<span>ZIP 总大小: <b>${fmtB(totBytes)}</b></span>` +
    (syncedCnt ? `<span>已自动同步本机: <b>${syncedCnt}</b> 条</span>` : '') +
    `<span>排序: <b>最新完成在前</b>（做好一条立刻出现一条）</span>`;

  const tb = document.getElementById('tbody');
  const em = document.getElementById('empty');
  if(!list.length){ tb.innerHTML=''; em.style.display='block'; return; }
  em.style.display='none';
  tb.innerHTML = list.map((it, i) => {
    const zUrl = it.zip_url || '';
    const cUrl = it.comparison_url || '';
    const cDl = it.comparison_dl_url || cUrl;
    const sUrl = it.sha256_url || '';
    const durSc = `${it.video_duration_sec ? it.video_duration_sec+'s' : '-'} / ${it.critic_score != null ? it.critic_score+'分' : '-'}`;
    const locTag = it.local_ready ? '<span style="color:#86efac">✓ 已落本机</span>' : '<span style="color:#94a3b8">云端 R2</span>';
    return `<tr>
      <td>${i+1}</td>
      <td class="mono"><b>${esc(it.shot_id)}</b></td>
      <td style="font-size:12px;color:var(--mut)">${esc(fmtT(it.finished_at))}</td>
      <td>${esc(durSc)}</td>
      <td>${fmtB(it.zip_bytes)}</td>
      <td class="mono" style="color:var(--mut)" title="${esc(it.zip_sha256||'')}">${esc((it.zip_sha256||'').slice(0,12)||'-')}</td>
      <td style="font-size:12px">${locTag}</td>
      <td><div class="acts">
        ${zUrl ? `<a class="btn dl" href="${esc(zUrl)}" target="_blank" rel="noopener">⬇ 下载 ZIP</a>` : ''}
        ${cUrl ? `<button class="btn play" data-sid="${esc(it.shot_id)}" data-url="${esc(cUrl)}" data-dl="${esc(cDl)}" onclick="openVid(this.dataset.sid,this.dataset.url,this.dataset.dl)">▶ 预览对比</button>` : ''}
        ${sUrl ? `<a class="btn" href="${esc(sUrl)}" target="_blank" rel="noopener">SHA256</a>` : ''}
      </div></td>
    </tr>`;
  }).join('');
}

function openVid(sid, url, dl){
  document.getElementById('vtitle').textContent = sid + ' — comparison.mp4';
  document.getElementById('vdl').href = dl || url;
  const v = document.getElementById('vplayer'); v.src = url;
  document.getElementById('vmodal').classList.add('open');
}
function closeVid(){ const v=document.getElementById('vplayer'); v.pause(); v.removeAttribute('src'); document.getElementById('vmodal').classList.remove('open'); }
document.addEventListener('keydown', e=>{ if(e.key==='Escape') closeVid(); });

function copyAllZipUrls(){
  const urls = (DATA.items||[]).map(x=>x.zip_url).filter(Boolean);
  if(!urls.length){ toast('暂无可复制的链接'); return; }
  const txt = urls.map(u => IS_LIVE_SERVER && u.startsWith('/') ? (location.origin + u) : u).join('\n');
  navigator.clipboard.writeText(txt).then(()=>toast(`已复制 ${urls.length} 条 ZIP 下载链接！`)).catch(()=>exportTxt());
}

function exportTxt(){
  const lines = (DATA.items||[]).map(x => {
    const abs = u => (IS_LIVE_SERVER && u && u.startsWith('/')) ? (location.origin + u) : (u||'');
    return `# ${x.shot_id} (${fmtB(x.zip_bytes)})\nZIP: ${abs(x.zip_url)}\nCMP: ${abs(x.comparison_dl_url||x.comparison_url)}\nSHA: ${abs(x.sha256_url)}\n`;
  });
  const blob = new Blob([lines.join('\n')], {type:'text/plain;charset=utf-8'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'download_links.txt'; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href), 1200);
}

async function refreshNow(){
  if(IS_LIVE_SERVER){
    try{
      const r = await fetch('/api/items?t=' + Date.now());
      if(r.ok){ DATA = await r.json(); render(); toast('已刷新最新成品列表'); return; }
    }catch(e){}
  }
  location.reload();
}

render();
if(IS_LIVE_SERVER){
  setInterval(async ()=>{
    if(document.getElementById('vmodal').classList.contains('open')) return;
    try{ const r=await fetch('/api/items?t='+Date.now()); if(r.ok){ DATA=await r.json(); render(); } }catch{}
  }, 15000);
}
</script>
</body>
</html>
"""


def write_delivery_link_files(
    out_dir: Path,
    items: list[dict],
    rclone_dest: str = "",
    publish_r2_index: bool = False,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
    public_base_url: str = "",
    expires_sec: int = MAX_PRESIGN_SEC,
) -> dict:
    """Atomically write `download_links.json`, `.csv`, `.txt`, and `delivery_portal.html`.
    Optionally uploads `delivery_portal.html` to `<rclone_dest>/live_index/index.html` and saves
    one single shareable 7-day link into `LIVE_PORTAL_URL.txt`."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Sort newest completed first so newly finished clips are always right at the top!
    ordered = sorted(items, key=lambda x: (-float(x.get("finished_at") or 0.0), str(x.get("shot_id") or "")))
    for it in ordered:
        sid = str(it.get("shot_id") or "")
        zn = str(it.get("zip_name") or f"{sid}.zip")
        v1_zip = out / "data" / sid / "v1" / zn
        v1_sha = out / "data" / sid / "v1" / f"{zn}.sha256"
        it["local_ready"] = bool(v1_zip.is_file() and v1_sha.is_file())

    exp_str = ordered[0].get("expires_str", "7天") if ordered else f"{max(1, int(expires_sec)//3600)} 小时"
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rclone_dest": rclone_dest,
        "count": len(ordered),
        "expires_str": exp_str,
        "items": ordered,
    }

    def _atomic_write(p: Path, text: str) -> None:
        tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        try:
            for attempt in range(5):
                try:
                    os.replace(tmp, p)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.04 * (attempt + 1))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    json_p = out / "download_links.json"
    csv_p = out / "download_links.csv"
    txt_p = out / "download_links.txt"
    html_p = out / "delivery_portal.html"

    _atomic_write(json_p, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    buf_rows = []
    import io as _io
    sio = _io.StringIO()
    cw = csv.writer(sio)
    cw.writerow(["shot_id", "zip_bytes", "zip_sha256", "critic_score", "video_duration_sec", "expires_str", "local_ready", "zip_url", "comparison_url", "sha256_url"])
    for it in ordered:
        cw.writerow([
            it["shot_id"], it.get("zip_bytes", 0), it.get("zip_sha256", ""),
            "" if it.get("critic_score") is None else it.get("critic_score"),
            it.get("video_duration_sec", 0.0), it.get("expires_str", ""),
            "1" if it.get("local_ready") else "0",
            it.get("zip_url", ""), it.get("comparison_url", ""), it.get("sha256_url", ""),
        ])
    _atomic_write(csv_p, "\ufeff" + sio.getvalue())

    lines = [
        f"# 白模成品即时下载链接清单 ({payload['generated_at']})",
        f"# 共 {len(ordered)} 条已完成成品 | 链接有效期: {exp_str}",
        f"# 注意: 含私有预签名下载凭证，仅限你本人或授权验收方使用。",
        "",
    ]
    for it in ordered:
        mb = round(float(it.get("zip_bytes") or 0) / 1e6, 2)
        sc = f" | score={it['critic_score']}" if it.get("critic_score") is not None else ""
        lines += [
            f"[{it['shot_id']}] {mb} MB{sc} | sha256={str(it.get('zip_sha256') or '')[:16]}",
            f"  ZIP : {it.get('zip_url', '')}",
            f"  对比: {it.get('comparison_url', '')}",
            f"  SHA : {it.get('sha256_url', '')}",
            "",
        ]
    _atomic_write(txt_p, "\n".join(lines))

    data_js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (
        _PORTAL_HTML
        .replace("__TITLE__", out.name.replace("<", "&lt;").replace(">", "&gt;"))
        .replace("__DATA_JSON__", data_js)
        .replace("__IS_LIVE_SERVER__", "false")
    )
    _atomic_write(html_p, html)

    portal_url = ""
    portal_url_file = out / "LIVE_PORTAL_URL.txt"
    if publish_r2_index and rclone_dest and Path(rclone_conf).is_file():
        try:
            remote, bucket, prefix = parse_rclone_dest(rclone_dest)
            idx_key = f"{prefix}/live_index/index.html" if prefix else "live_index/index.html"
            remote_target = f"{remote}:{bucket}/{idx_key}"
            subprocess.run(
                [
                    _rclone_bin(), "--config", str(rclone_conf),
                    "copyto", str(html_p), remote_target,
                    "--header-upload", "Content-Type: text/html; charset=utf-8",
                    "--header-upload", "Cache-Control: no-store, max-age=0",
                    "--retries", "3",
                ],
                check=True, capture_output=True, env=_direct_env(), timeout=45,
            )
            creds = None if (public_base_url or "").strip() else load_r2_credentials(rclone_conf, remote_name=remote)
            portal_url = build_object_url(
                idx_key, bucket, creds, public_base_url, expires_sec=expires_sec,
                content_type="text/html; charset=utf-8",
            )
            if portal_url:
                _atomic_write(
                    portal_url_file,
                    f"# 单一云端实时接收总入口链接 (更新于 {payload['generated_at']}, 有效期至 {exp_str})\n"
                    f"# 任何浏览器/手机打开此链接即可看到全部已完成成品并点击下载（每做完 1 条自动覆盖更新，链接本身 7 天内不变！）\n"
                    f"{portal_url}\n",
                )
        except Exception as exc:
            print(f"[links] WARN: Failed to publish live R2 index page: {exc}", flush=True)

    return {
        "count": len(ordered),
        "json": str(json_p),
        "csv": str(csv_p),
        "txt": str(txt_p),
        "html": str(html_p),
        "portal_url_file": str(portal_url_file) if portal_url else "",
        "has_portal_url": bool(portal_url),
    }


def send_shot_webhook(webhook_url: str, shot_links: dict, summary: dict | None = None) -> bool:
    """Send an instant per-shot completion notification with clickable HTTPS download links.
    Auto-formats payload for Feishu, DingTalk, WeCom, Discord, or generic JSON webhook."""
    url = (webhook_url or "").strip()
    if not url:
        return False
    sid = shot_links.get("shot_id", "")
    mb = round(float(shot_links.get("zip_bytes") or 0) / 1e6, 2)
    sc = f" | 裁判分: {shot_links['critic_score']}" if shot_links.get("critic_score") is not None else ""
    prog = ""
    if isinstance(summary, dict) and summary.get("total"):
        prog = f" ({summary.get('pass', 0)}/{summary['total']} PASS)"
    baidu_line = ""
    if shot_links.get("baidu_share_url"):
        pw = f" (提取码: {shot_links['baidu_share_pwd']})" if shot_links.get("baidu_share_pwd") else ""
        baidu_line = f"\n百度网盘: {shot_links['baidu_share_url']}{pw}"
    elif shot_links.get("baidu_remote_dir"):
        baidu_line = f"\n百度网盘目录: {shot_links['baidu_remote_dir']}"
    text = (
        f"✅ 白模成品已完成: {sid}{prog}\n"
        f"大小: {mb} MB{sc} | 有效至: {shot_links.get('expires_str', '7天')}\n"
        f"ZIP下载: {shot_links.get('zip_url') or '(本地已同步)'}\n"
        f"对比视频: {shot_links.get('comparison_url') or '-'}\n"
        f"SHA256: {str(shot_links.get('zip_sha256') or '')[:16]}{baidu_line}"
    )
    low = url.lower()
    if "open.feishu.cn" in low or "open.larksuite.com" in low:
        body = {"msg_type": "text", "content": {"text": text}}
    elif "oapi.dingtalk.com" in low:
        body = {"msgtype": "text", "text": {"content": text}}
    elif "qyapi.weixin.qq.com" in low:
        body = {"msgtype": "text", "text": {"content": text}}
    elif "discord.com/api/webhooks" in low or "discordapp.com/api/webhooks" in low:
        body = {"content": text[:1950]}
    else:
        body = {"event": "shot_completed", "text": text, "shot": shot_links, "summary": summary or {}}
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "wm-delivery-notifier/12.18"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        print(f"[webhook] WARN: Notification failed for '{sid}': {exc}", flush=True)
        return False


def _detect_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def serve_live_portal(
    local_dir: Path,
    rclone_dest: str,
    rclone_conf: Path,
    public_base_url: str = "",
    host: str = "0.0.0.0",
    port: int = 8788,
    open_browser: bool = False,
) -> None:
    """Start a live local/LAN HTTP receiver web portal (no credentials in browser URLs!)."""
    out_root = Path(local_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    cache = {"ts": 0.0, "data": None}
    cache_lock = threading.Lock()

    def _collect_live_items() -> dict:
        with cache_lock:
            if cache["data"] is not None and (time.time() - cache["ts"]) < 6.0:
                return cache["data"]

        by_id: dict[str, dict] = {}
        # 1. Local synced data/{sid}/v1/ & flat {sid}/ folders
        data_d = out_root / "data"
        if data_d.is_dir():
            for sd in data_d.iterdir():
                v1 = sd / "v1"
                if not v1.is_dir():
                    continue
                sid = sd.name
                zp = v1 / f"{sid}.zip"
                cp = v1 / "comparison.mp4"
                sp = v1 / f"{sid}.zip.sha256"
                if not (zp.is_file() or cp.is_file()):
                    continue
                sha_hex = ""
                if sp.is_file():
                    try:
                        sha_hex = sp.read_text(encoding="utf-8", errors="ignore").strip().split()[0]
                    except Exception:
                        pass
                by_id[sid] = {
                    "shot_id": sid,
                    "zip_name": zp.name if zp.is_file() else f"{sid}.zip",
                    "zip_bytes": zp.stat().st_size if zp.is_file() else 0,
                    "zip_sha256": sha_hex,
                    "comparison_bytes": cp.stat().st_size if cp.is_file() else 0,
                    "critic_score": None,
                    "video_duration_sec": 0.0,
                    "finished_at": zp.stat().st_mtime if zp.is_file() else cp.stat().st_mtime,
                    "local_ready": bool(zp.is_file() and sp.is_file()),
                    "zip_url": f"/dl/{urllib.parse.quote(sid)}/zip" if zp.is_file() else "",
                    "comparison_url": f"/dl/{urllib.parse.quote(sid)}/comparison" if cp.is_file() else "",
                    "comparison_dl_url": f"/dl/{urllib.parse.quote(sid)}/comparison?dl=1" if cp.is_file() else "",
                    "sha256_url": f"/dl/{urllib.parse.quote(sid)}/sha256" if sp.is_file() else "",
                }

        # 2. Enrich metadata from batch_queue.db if present
        db_p = out_root / "batch_queue.db"
        if db_p.is_file():
            import sqlite3
            try:
                conn = sqlite3.connect(str(db_p), timeout=5.0)
                conn.row_factory = sqlite3.Row
                for r in conn.execute("SELECT shot_id, zip_name, zip_bytes, zip_sha256, comparison_bytes, critic_score, video_duration_sec, finished_at FROM jobs WHERE status='PASS'"):
                    sid = str(r["shot_id"])
                    rec = by_id.setdefault(sid, {
                        "shot_id": sid,
                        "zip_name": str(r["zip_name"] or f"{sid}.zip"),
                        "zip_bytes": int(r["zip_bytes"] or 0),
                        "zip_sha256": str(r["zip_sha256"] or ""),
                        "comparison_bytes": int(r["comparison_bytes"] or 0),
                        "local_ready": False,
                        "zip_url": f"/dl/{urllib.parse.quote(sid)}/zip",
                        "comparison_url": f"/dl/{urllib.parse.quote(sid)}/comparison",
                        "comparison_dl_url": f"/dl/{urllib.parse.quote(sid)}/comparison?dl=1",
                        "sha256_url": f"/dl/{urllib.parse.quote(sid)}/sha256",
                    })
                    rec["critic_score"] = r["critic_score"]
                    rec["video_duration_sec"] = round(float(r["video_duration_sec"] or 0.0), 2)
                    rec["finished_at"] = max(float(rec.get("finished_at") or 0.0), float(r["finished_at"] or 0.0))
                    if not rec.get("zip_sha256") and r["zip_sha256"]:
                        rec["zip_sha256"] = str(r["zip_sha256"])
                conn.close()
            except Exception:
                pass

        # 3. Scan live Cloudflare R2 bucket for any finished trios not yet on disk!
        if rclone_dest and Path(rclone_conf).is_file():
            for g in list_r2_completed_trios(rclone_dest, rclone_conf):
                sid = g["shot_id"]
                rec = by_id.get(sid)
                if rec is None:
                    by_id[sid] = {
                        "shot_id": sid,
                        "zip_name": g["zip_name"],
                        "zip_bytes": g["zip_bytes"],
                        "zip_sha256": "",
                        "comparison_bytes": g["comparison_bytes"],
                        "critic_score": None,
                        "video_duration_sec": 0.0,
                        "finished_at": g["mod_ts"],
                        "local_ready": False,
                        "zip_url": f"/dl/{urllib.parse.quote(sid)}/zip",
                        "comparison_url": f"/dl/{urllib.parse.quote(sid)}/comparison",
                        "comparison_dl_url": f"/dl/{urllib.parse.quote(sid)}/comparison?dl=1",
                        "sha256_url": f"/dl/{urllib.parse.quote(sid)}/sha256",
                    }
                else:
                    if not rec.get("zip_url"):
                        rec["zip_url"] = f"/dl/{urllib.parse.quote(sid)}/zip"
                    if not rec.get("comparison_url"):
                        rec["comparison_url"] = f"/dl/{urllib.parse.quote(sid)}/comparison"
                        rec["comparison_dl_url"] = f"/dl/{urllib.parse.quote(sid)}/comparison?dl=1"
                    if not rec.get("sha256_url"):
                        rec["sha256_url"] = f"/dl/{urllib.parse.quote(sid)}/sha256"

        ordered = sorted(by_id.values(), key=lambda x: (-float(x.get("finished_at") or 0.0), str(x.get("shot_id") or "")))
        doc = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rclone_dest": rclone_dest or str(out_root),
            "count": len(ordered),
            "expires_str": "实时动态签名 (永不过期)",
            "items": ordered,
        }
        with cache_lock:
            cache["ts"] = time.time()
            cache["data"] = doc
        return doc

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_file(self, fp: Path, as_attachment: bool, ctype: str):
            sz = fp.stat().st_size
            rng = self.headers.get("Range", "")
            start, end = 0, sz - 1
            status = 200
            if rng.startswith("bytes=") and "-" in rng:
                try:
                    a, b = rng[6:].split("-", 1)
                    start = int(a) if a else 0
                    end = int(b) if b else sz - 1
                    start = max(0, min(start, sz - 1))
                    end = max(start, min(end, sz - 1))
                    status = 206
                except ValueError:
                    start, end, status = 0, sz - 1, 200
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{sz}")
            if as_attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
            self.end_headers()
            with fp.open("rb") as fh:
                fh.seek(start)
                left = length
                while left > 0:
                    chunk = fh.read(min(262144, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def do_GET(self):
            u = urllib.parse.urlsplit(self.path)
            p = u.path
            qs = urllib.parse.parse_qs(u.query)
            if p in ("/", "/index.html"):
                doc = _collect_live_items()
                data_js = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
                html = (
                    _PORTAL_HTML
                    .replace("__TITLE__", "实时服务")
                    .replace("__DATA_JSON__", data_js)
                    .replace("__IS_LIVE_SERVER__", "true")
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if p == "/api/items":
                raw = json.dumps(_collect_live_items(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if p.startswith("/dl/"):
                parts = [urllib.parse.unquote(x) for x in p[4:].split("/")]
                if len(parts) != 2 or not parts[0] or "/" in parts[0] or ".." in parts[0] or "\\" in parts[0]:
                    self.send_error(400, "Invalid shot_id")
                    return
                sid, kind = parts
                v1 = out_root / "data" / sid / "v1"
                if kind == "zip":
                    fp = v1 / f"{sid}.zip"
                    if fp.is_file():
                        self._send_file(fp, True, "application/zip")
                        return
                elif kind == "comparison":
                    fp = v1 / "comparison.mp4"
                    if fp.is_file():
                        self._send_file(fp, bool(qs.get("dl")), "video/mp4")
                        return
                elif kind == "sha256":
                    fp = v1 / f"{sid}.zip.sha256"
                    if fp.is_file():
                        self._send_file(fp, True, "text/plain; charset=utf-8")
                        return
                else:
                    self.send_error(404, "Unknown file kind")
                    return
                # Fallback: generate short-lived 1-hour redirect straight to Cloudflare R2 ($0 egress!)
                if rclone_dest:
                    sl = build_shot_links(sid, rclone_dest, rclone_conf, public_base_url, expires_sec=3600)
                    target = (
                        sl["zip_url"] if kind == "zip"
                        else (sl["comparison_dl_url"] if (kind == "comparison" and qs.get("dl")) else (sl["comparison_url"] if kind == "comparison" else sl["sha256_url"]))
                    )
                    if target:
                        self.send_response(302)
                        self.send_header("Location", target)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                self.send_error(404, "File not ready")
                return
            self.send_error(404, "Not found")

    srv = ThreadingHTTPServer((host, int(port)), Handler)
    lan = _detect_lan_ip()
    local_url = f"http://127.0.0.1:{port}/"
    print(f"=== 白模成品实时接收网页已启动 ===", flush=True)
    print(f"  本机打开: {local_url}", flush=True)
    if host == "0.0.0.0" and lan != "127.0.0.1":
        print(f"  局域网设备(手机/平板/同事电脑): http://{lan}:{port}/", flush=True)
    print(f"  监控本地目录: {out_root}", flush=True)
    print(f"  联动云端 R2 : {rclone_dest or '(未配置)'}", flush=True)
    print(f"  按 Ctrl+C 停止服务。", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped live receiver portal.", flush=True)
    finally:
        srv.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate 7-day Cloudflare R2 HTTPS download links or launch live receiver web portal ($0 egress)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--rclone-conf", default=str(DEFAULT_RCLONE_CONF))
    ap.add_argument("--remote", default="", help="Override rclone_dest (e.g. r2:wm-deliveries/wm_v11)")
    ap.add_argument("--out-dir", default=str(CLUSTER_ROOT / "batch_deliveries" / "r2_synced"), help="Folder containing local deliveries & where link files are saved")
    ap.add_argument("--expires-hours", type=float, default=168.0, help="Presigned link lifetime in hours (max 168 = 7 days, default 168)")
    ap.add_argument("--publish-index", action="store_true", help="Upload delivery_portal.html to R2 and save ONE shareable 7-day URL into LIVE_PORTAL_URL.txt")
    ap.add_argument("--serve", action="store_true", help="Run live auto-refreshing HTTP receiver portal (default http://127.0.0.1:8788)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--open", action="store_true", help="Open portal in default web browser")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).is_file() else {}
    rclone_dest = (args.remote or cfg.get("rclone_dest") or "").strip().rstrip("/")
    pub_base = (cfg.get("r2_public_base_url") or "").strip().rstrip("/")
    rc_conf = Path(args.rclone_conf).resolve()
    out_dir = Path(args.out_dir).resolve()

    if args.serve:
        serve_live_portal(out_dir, rclone_dest, rc_conf, pub_base, host=args.host, port=args.port, open_browser=args.open)
        return 0

    if not rclone_dest:
        raise SystemExit("ERROR: `rclone_dest` is empty in cluster_config.json and --remote was not passed.")

    ttl = max(60, min(MAX_PRESIGN_SEC, int(round(float(args.expires_hours) * 3600.0))))
    trios = list_r2_completed_trios(rclone_dest, rc_conf)
    items = [
        build_shot_links(
            g["shot_id"], rclone_dest, rc_conf, pub_base, expires_sec=ttl,
            zip_name=g["zip_name"], zip_bytes=g["zip_bytes"],
            comparison_bytes=g["comparison_bytes"], finished_at=g["mod_ts"],
        )
        for g in trios
    ]
    res = write_delivery_link_files(
        out_dir, items, rclone_dest=rclone_dest,
        publish_r2_index=bool(args.publish_index),
        rclone_conf=rc_conf, public_base_url=pub_base, expires_sec=ttl,
    )
    print(f"R2_LINKS_OK | count={res['count']} | txt={res['txt']} | html={res['html']}")
    if res["has_portal_url"]:
        print(f"LIVE_PORTAL_URL saved -> {res['portal_url_file']} (contains private 7-day signed URL; open directly in browser!)")
    if args.open:
        webbrowser.open(Path(res["html"]).as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
