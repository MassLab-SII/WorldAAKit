#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG="$SCRIPT_DIR/generation-benchmarks.yaml"

# TEST_MODE=1 caps each benchmark at its test subset; 0 keeps normal limits.
: "${TEST_MODE:=0}"
: "${GENERATION_GPUS:=0,1,2,3,4,5,6,7}"
: "${JUDGE_GPU:=0,1,2,3,4,5,6,7}"
: "${WORLDAAKIT_CORE_ENV:=worldaakit-core}"
: "${WAN22_ENV:=$WORLDAAKIT_CORE_ENV}"
: "${VBENCH2_ENV:=worldaakit-vbench2}"
: "${WORLDMODELBENCH_ENV:=worldaakit-worldmodelbench}"
: "${PHYGROUND_ENV:=$WORLDAAKIT_CORE_ENV}"

# Required model, judge, and dataset paths. Keep them empty here and set them
# in the environment before running this script.
: "${WAN22_CHECKPOINT:=}"
: "${VILA_WMB_JUDGE:=}"
: "${QWEN35_9B_CHECKPOINT:=}"
: "${PHYJUDGE_9B_LORA:=}"

export GENERATION_GPUS JUDGE_GPU WORLDAAKIT_CORE_ENV
export WAN22_ENV VBENCH2_ENV WORLDMODELBENCH_ENV PHYGROUND_ENV
export WAN22_CHECKPOINT VILA_WMB_JUDGE QWEN35_9B_CHECKPOINT PHYJUDGE_9B_LORA

required=(
  WAN22_CHECKPOINT
  VILA_WMB_JUDGE
  QWEN35_9B_CHECKPOINT PHYJUDGE_9B_LORA
)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required environment variable: $name" >&2
    exit 2
  fi
done

export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required to run the configured environments" >&2
  exit 2
fi
RUN_ARGS=(--config "$CONFIG")
case "${PREFLIGHT:-0}" in
  0) ;;
  1) RUN_ARGS+=(--preflight) ;;
  *) echo "PREFLIGHT must be 0 or 1" >&2; exit 2 ;;
esac
case "$TEST_MODE" in
  0) ;;
  1) RUN_ARGS+=(--test) ;;
  *) echo "TEST_MODE must be 0 or 1" >&2; exit 2 ;;
esac
case "${REUSE_RESULTS:-1}" in
  1) ;;
  0) RUN_ARGS+=(--no-cache) ;;
  *) echo "REUSE_RESULTS must be 0 or 1" >&2; exit 2 ;;
esac
# run prepares only uncached stages; a full setup would also require cached judges.
echo "[WorldAA] Starting environment ${WORLDAAKIT_CORE_ENV}; TEST_MODE=${TEST_MODE}; REUSE_RESULTS=${REUSE_RESULTS:-1}" >&2
exec conda run --no-capture-output -n "$WORLDAAKIT_CORE_ENV" \
  python -u -m worldaakit suite run "${RUN_ARGS[@]}"
