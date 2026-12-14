#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${1:-recorded}"
ACTION="${2:-plan}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  recorded) CONFIG="$SCRIPT_DIR/stevo-recorded-qwen.yaml" ;;
  wan22) CONFIG="$SCRIPT_DIR/stevo-wan2.2-qwen.yaml" ;;
  muse) CONFIG="$SCRIPT_DIR/stevo-muse-qwen.yaml" ;;
  matrix) CONFIG="$SCRIPT_DIR/stevo-matrix-qwen.yaml" ;;
  *) echo "Usage: $0 [recorded|wan22|matrix|muse] [plan|setup|doctor|run] [suite options...]" >&2; exit 2 ;;
esac
case "$ACTION" in
  plan|setup|doctor|run) ;;
  *) echo "Usage: $0 [recorded|wan22|matrix|muse] [plan|setup|doctor|run] [suite options...]" >&2; exit 2 ;;
esac
ARGS=(--config "$CONFIG")
if [[ "$ACTION" == run ]]; then ARGS+=(--preflight); fi
exec worldaakit suite "$ACTION" "${ARGS[@]}" "$@"
