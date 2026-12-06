"""
sync_v5_skills.py
Mirrors local V5.0 white-model skills & scripts -> white-model-cloud-cluster (cloud_skill/,
cloud_scripts/, persisted_slots/slot_01.tar.gz) while strictly verifying:
  1. Pure LF (\n, 0 \r) on all cloud_scripts/*.sh
  2. Byte-for-byte preservation of slot_01/keyrings/login.keyring SHA-256
  3. py_compile pass on ALL local + cloud + controller Python files.
"""

import hashlib
import py_compile
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

# Empty gnome-keyring template is ~100 bytes; real OAuth-authenticated keyrings are larger
EMPTY_KEYRING_MAX_BYTES = 180
LOCAL_SKILLS = Path(r"C:\Users\111\.gemini\config\skills")
CLUSTER = Path(r"C:\Users\111\.gemini\antigravity\scratch\white-model-cloud-cluster")
CLOUD_SKILL = CLUSTER / "cloud_skill"
CLOUD_SCRIPTS = CLUSTER / "cloud_scripts"
SLOT_TAR = CLUSTER / "persisted_slots" / "slot_01.tar.gz"
SKILL_NAMES = [
    "blender-white-model-delivery",
    "blender-hand-animation",
    "blender-previs-craft",
    "agy-anti-downgrade",
    "verification-before-completion",
    "systematic-debugging",
    "pua",
]


def main():
    # 1. Mirror all 7 lean V11 white-model + anti-downgrade skills -> cloud_skill/ (excluding __pycache__)
    for sn in SKILL_NAMES:
        src = LOCAL_SKILLS / sn
        assert src.is_dir(), f"Missing local skill dir: {src}"
        dst = CLOUD_SKILL / sn
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    print(f"[1/5] Mirrored {len(SKILL_NAMES)} skills -> cloud_skill/: {SKILL_NAMES}")

    # 2. Copy all .py scripts from blender-white-model-delivery/scripts -> cloud_scripts/
    src_scripts = LOCAL_SKILLS / "blender-white-model-delivery" / "scripts"
    copied_py = []
    for fp in sorted(src_scripts.glob("*.py")):
        shutil.copy2(fp, CLOUD_SCRIPTS / fp.name)
        copied_py.append(fp.name)
    print(f"[2/5] Synced {len(copied_py)} scripts -> cloud_scripts/: {copied_py}")

    # 3. Enforce pure LF (\n, 0 \r) on all .sh files in cloud_scripts/
    for sh_fp in sorted(CLOUD_SCRIPTS.glob("*.sh")):
        raw = sh_fp.read_bytes()
        clean = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if clean != raw:
            sh_fp.write_bytes(clean)
        assert b"\r" not in sh_fp.read_bytes(), f"CR found in {sh_fp}"
        print(f"  [3/5] LF verified (0 CR): {sh_fp.name} ({len(clean)} bytes)")

    # Extract fresh V5.0 GEMINI.md block from init_worker_slot.sh
    init_sh_txt = (CLOUD_SCRIPTS / "init_worker_slot.sh").read_text(encoding="utf-8")
    m_gem = re.search(r"cat > /root/\.gemini/config/GEMINI\.md <<'RULES_EOF'\n(.*?)\nRULES_EOF", init_sh_txt, re.S)
    assert m_gem, "Could not extract GEMINI.md block from init_worker_slot.sh"
    gemini_md_bytes = (m_gem.group(1) + "\n").encode("utf-8")

    # 4. Repack ALL persisted_slots/slot_*.tar.gz (1..150 slots!) preserving each login.keyring byte-for-byte
    slot_tars = sorted((CLUSTER / "persisted_slots").glob("slot_*.tar.gz"))
    for s_tar in slot_tars:
        slot_name = s_tar.name.replace(".tar.gz", "")
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_p = Path(tmpd)
            with tarfile.open(s_tar, "r:gz") as tf:
                tf.extractall(tmp_p, filter="fully_trusted")
            kr_fp = tmp_p / slot_name / "keyrings" / "login.keyring"
            assert kr_fp.is_file(), f"login.keyring missing in {s_tar}"
            kr_bytes = kr_fp.read_bytes()
            assert len(kr_bytes) > 0, f"login.keyring is 0 bytes in {s_tar}"
            pre_sha = hashlib.sha256(kr_bytes).hexdigest().lower()
            # Never pin one hardcoded SHA (breaks whenever the user switches accounts or refreshes OAuth tokens!).
            # Instead, enforce exact post_sha == pre_sha across EVERY slot_01..slot_150 and warn only if NO auth files exist.
            oauth_tok = tmp_p / slot_name / "dot_gemini" / "antigravity-cli" / "antigravity-oauth-token"
            jetski_p = tmp_p / slot_name / "dot_gemini" / "antigravity-cli" / "jetski_state.pbtxt"
            claude_cred = tmp_p / slot_name / "dot_claude" / ".credentials.json"
            codex_cred = tmp_p / slot_name / "dot_codex" / "auth.json"
            has_any_auth = (
                len(kr_bytes) > EMPTY_KEYRING_MAX_BYTES
                or (oauth_tok.is_file() and oauth_tok.stat().st_size > 10)
                or (jetski_p.is_file() and jetski_p.stat().st_size > 150)
                or (claude_cred.is_file() and claude_cred.stat().st_size > 10)
                or (codex_cred.is_file() and codex_cred.stat().st_size > 10)
            )
            auth_note = "" if has_any_auth else " [WARN: no cached OAuth creds — sign in with one_click_oauth_bind.py]"

            # V12.11: Auto-slim transient CLI caches/transcripts on every repack so --down backups
            # NEVER bloat slot_XX.tar.gz back to 300+ MB (preserves all OAuth tokens, keyring & settings!).
            _cli_dir = tmp_p / slot_name / "dot_gemini" / "antigravity-cli"
            for _junk in ("brain", "conversations", "scratch", "cache", "log", "logs", "telemetry", "tmp"):
                _jp = _cli_dir / _junk
                if _jp.is_dir():
                    shutil.rmtree(_jp, ignore_errors=True)
                elif _jp.is_file():
                    _jp.unlink(missing_ok=True)
            _slot_skills_note = ""

            slot_skills = tmp_p / slot_name / "dot_gemini" / "config" / "skills"
            slot_skills.mkdir(parents=True, exist_ok=True)
            for sn in SKILL_NAMES:
                dst_s = slot_skills / sn
                if dst_s.exists():
                    shutil.rmtree(dst_s)
                shutil.copytree(CLOUD_SKILL / sn, dst_s, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

            (tmp_p / slot_name / "dot_gemini" / "config" / "GEMINI.md").write_bytes(gemini_md_bytes)
            for extra_md in (
                tmp_p / slot_name / "dot_claude" / "CLAUDE.md",
                tmp_p / slot_name / "dot_codex" / "AGENTS.md",
            ):
                if extra_md.parent.is_dir():
                    extra_md.write_bytes(gemini_md_bytes)

            new_tar = tmp_p / f"{slot_name}_new.tar.gz"
            with tarfile.open(new_tar, "w:gz") as tf_out:
                tf_out.add(tmp_p / slot_name, arcname=slot_name)

            with tarfile.open(new_tar, "r:gz") as tf_chk:
                kr_member = tf_chk.extractfile(f"{slot_name}/keyrings/login.keyring").read()
                post_sha = hashlib.sha256(kr_member).hexdigest().lower()
                assert post_sha == pre_sha, f"Post-repack keyring mismatch for {slot_name}: {post_sha} != {pre_sha}"
                names = tf_chk.getnames()
                assert any(n.endswith("fast_preview.py") for n in names), f"fast_preview.py missing from {s_tar.name}!"
            shutil.copy2(new_tar, s_tar)
            print(f"[4/5] Repacked {s_tar.name} ({s_tar.stat().st_size} bytes) | login.keyring SHA-256 VERIFIED: {post_sha} ({len(kr_member)}B){auth_note}")

    # 4b. Also export account-agnostic V11 portable worker bundle (zero OAuth/slot/user-path coupling!)
    portable_tar = CLUSTER / "persisted_slots" / "v8_portable_worker_kit.tar.gz"
    portable_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(portable_tar, "w:gz") as tf_p:
        tf_p.add(CLOUD_SKILL, arcname="wm_cluster/cloud_skill")
        tf_p.add(CLOUD_SCRIPTS, arcname="wm_cluster/cloud_scripts")
    print(f"[4b/5] Built account-agnostic portable bundle: {portable_tar.name} ({portable_tar.stat().st_size} bytes)")

    # 5. py_compile EVERY .py in local skills, cloud_skill, cloud_scripts, local_controller, fingerprint_browser
    py_targets = (
        list((LOCAL_SKILLS / "blender-white-model-delivery" / "scripts").glob("*.py"))
        + list((CLOUD_SKILL / "blender-white-model-delivery" / "scripts").glob("*.py"))
        + list(CLOUD_SCRIPTS.glob("*.py"))
        + list((CLUSTER / "local_controller").glob("*.py"))
        + list((CLUSTER / "fingerprint_browser").glob("*.py"))
    )
    for pf in py_targets:
        py_compile.compile(str(pf), doraise=True)
    print(f"[5/5] py_compile PASS on all {len(py_targets)} Python files!")
    print("CLOUD_SYNC_V5_OK")


if __name__ == "__main__":
    main()
