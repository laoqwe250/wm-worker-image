#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-}"
SLOT="${2:-slot_01}"

if [[ -z "$ACTION" ]]; then
  echo "Usage: $0 {store|lookup|clear} <slot>" >&2
  exit 2
fi

ENV_FILE="/etc/wm_slot_${SLOT}.env"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

if [[ -f /usr/local/bin/wm-keyring-up ]]; then
  # shellcheck disable=SC1091
  source /usr/local/bin/wm-keyring-up
fi

if ! command -v secret-tool >/dev/null 2>&1; then
  echo "WM_PROBE_ERR reason=secret-tool-missing host=$(hostname)" >&2
  exit 1
fi

case "$ACTION" in
  store)
    TOKEN="wm-keyring-token-${SLOT}-$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s' "$TOKEN" | secret-tool store --label="WM Probe ${SLOT}" service wmprobe account "${SLOT}"
    READBACK="$(secret-tool lookup service wmprobe account "${SLOT}" || true)"
    if [[ "$READBACK" != "$TOKEN" ]]; then
      echo "WM_PROBE_ERR action=store slot=${SLOT} host=$(hostname) reason=readback-mismatch" >&2
      exit 1
    fi
    echo "WM_PROBE_OK action=store slot=${SLOT} host=$(hostname) value=${READBACK}"
    ;;
  lookup)
    READBACK="$(secret-tool lookup service wmprobe account "${SLOT}" || true)"
    if [[ -z "$READBACK" ]]; then
      echo "WM_PROBE_ERR action=lookup slot=${SLOT} host=$(hostname) reason=not-found" >&2
      exit 1
    fi
    echo "WM_PROBE_OK action=lookup slot=${SLOT} host=$(hostname) value=${READBACK}"
    ;;
  clear)
    secret-tool clear service wmprobe account "${SLOT}" || true
    echo "WM_PROBE_OK action=clear slot=${SLOT} host=$(hostname)"
    ;;
  *)
    echo "Unknown action: $ACTION" >&2
    exit 2
    ;;
esac
