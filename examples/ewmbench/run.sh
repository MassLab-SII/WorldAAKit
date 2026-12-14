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
: "${EWMBENCH_DATA:?Set EWMBENCH_DATA}"
export EWMBENCH_DATA
: "${EWMBENCH_DINOV2:?Set EWMBENCH_DINOV2}"
export EWMBENCH_DINOV2
: "${EWMBENCH_CLIP_VIT_B32:?Set EWMBENCH_CLIP_VIT_B32}"
export EWMBENCH_CLIP_VIT_B32
: "${EWMBENCH_CLIP_VIT_B16:?Set EWMBENCH_CLIP_VIT_B16}"
export EWMBENCH_CLIP_VIT_B16
: "${QWEN25_VL_JUDGE:?Set QWEN25_VL_JUDGE}"
export QWEN25_VL_JUDGE
: "${QWEN25_ENV:=worldaakit-qwen25-vl}"
export QWEN25_ENV
: "${QWEN25_GPUS:=$JUDGE_GPUS}"
export QWEN25_GPUS
: "${EWMBENCH_YOLO_WORLD:?Set EWMBENCH_YOLO_WORLD}"
export EWMBENCH_YOLO_WORLD
: "${EWMBENCH_ENV:=worldaakit-ewmbench}"
export EWMBENCH_ENV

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
