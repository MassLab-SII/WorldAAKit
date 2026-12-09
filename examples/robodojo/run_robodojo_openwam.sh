#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$SCRIPT_DIR/robodojo_openwam_example.yaml"
ACTION="${1:-plan}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$ACTION" in
  plan|setup|doctor|run) ;;
  *) echo "Usage: $0 [plan|setup|doctor|run] [suite options...]" >&2; exit 2 ;;
esac
RUN_ARGS=(--config "$CONFIG")
if [[ "$ACTION" == run ]]; then
  RUN_ARGS+=(--preflight)
fi
exec worldaakit suite "$ACTION" "${RUN_ARGS[@]}" "$@"
