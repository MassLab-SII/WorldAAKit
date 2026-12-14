#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
: "${WORLDAAKIT_CORE_ENV:=worldaakit}"
: "${GENERATION_GPUS:=0}"
export GENERATION_GPUS
: "${JUDGE_GPUS:=0}"
export JUDGE_GPUS
: "${WAN22_CHECKPOINT:?Set WAN22_CHECKPOINT}"
export WAN22_CHECKPOINT
: "${WAN22_ENV:=worldaakit-hf}"
export WAN22_ENV
: "${WBENCH_WEIGHTS:?Set WBENCH_WEIGHTS}"
export WBENCH_WEIGHTS
: "${WBENCH_DATA:?Set WBENCH_DATA}"
export WBENCH_DATA
: "${VLM_MODEL_NAME:=kimi-k2.6}"
export VLM_MODEL_NAME
: "${VLM_API_URL:?Set the self-hosted Kimi K2.6 API root, including /v1}"
export VLM_API_URL
: "${WBENCH_ENV:=worldaakit-wbench}"
export WBENCH_ENV
: "${WBENCH_PAVRM:?Set WBENCH_PAVRM}"
export WBENCH_PAVRM
: "${WBENCH_VP_ENV:=worldaakit-wbench-vp}"
export WBENCH_VP_ENV
: "${PAVRM_GPUS:=$JUDGE_GPUS}"
export PAVRM_GPUS
: "${VLM_API_KEY:?Set VLM_API_KEY for the VLM judge}"
export VLM_API_KEY

RUN_ARGS=(--config "$SCRIPT_DIR/wan2.2-5b.yaml")
case "${TEST_MODE:-0}" in
  0) ;;
  1) RUN_ARGS+=(--test) ;;
  *) echo "TEST_MODE must be 0 or 1" >&2; exit 2 ;;
esac
case "${REUSE_RESULTS:-1}" in
  1) ;;
  0) RUN_ARGS+=(--no-cache) ;;
  *) echo "REUSE_RESULTS must be 0 or 1" >&2; exit 2 ;;
esac
exec conda run --no-capture-output -n "$WORLDAAKIT_CORE_ENV" \
  python -u -m worldaakit suite run "${RUN_ARGS[@]}"
