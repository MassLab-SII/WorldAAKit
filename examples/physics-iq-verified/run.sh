#!/usr/bin/env bash
# Full Physics-IQ Verified; invoke once, without an outer torchrun.
# From WorldAAKit, after preparing environments as in docs/en/environments.md:
#   export WORLDAAKIT_DATA="$PWD/worldaakit_data"
#   export WAN22_CHECKPOINT="$WORLDAAKIT_MODELS/Wan2.2-I2V-A14B"
#   export WAN22_ENV=/path/to/wan-environment
#   export PHYSICS_IQ_ENV=/path/to/physics-iq-environment
#   export GENERATION_GPUS=0,1,2,3
#   bash examples/physics-iq-verified/run.sh
# The existing suite runs all 198 cases and enables official scoring. Interrupted
# runs reuse validated stages/sample outputs under its output_dir; do not delete it.
set -Eeuo pipefail
KIT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
WORLDAAKIT_DATA="${WORLDAAKIT_DATA:-$(worldaakit paths data)}"
export WORLDAAKIT_DATA
: "${PHYSICS_IQ_ENV:?Set PHYSICS_IQ_ENV to the evaluator environment directory}"
profile="${1:-wan}"
case "$profile" in
  wan)
    config=physics-iq-verified.yaml
    : "${WAN22_CHECKPOINT:?Set WAN22_CHECKPOINT}" "${WAN22_ENV:?Set WAN22_ENV}"
    export GENERATION_GPUS="${GENERATION_GPUS:-0,1,2,3}"
    ;;
  super|edge|nano)
    config=physics-iq-cosmos3-verified.yaml
    [[ "$profile" == super ]] || config="physics-iq-cosmos3-$profile-verified.yaml"
    : "${COSMOS3_CHECKPOINT:?Set COSMOS3_CHECKPOINT to the selected model weights}"
    : "${COSMOS3_REPO:?Set COSMOS3_REPO}" "${COSMOS3_ENV:?Set COSMOS3_ENV}"
    : "${COSMOS_WAN_VAE_PATH:?Set COSMOS_WAN_VAE_PATH}" "${COSMOS_AVAE_DIR:?Set COSMOS_AVAE_DIR}"
    export VIDEO_FFMPEG="${VIDEO_FFMPEG:-$PHYSICS_IQ_ENV/bin/ffmpeg}"
    export VIDEO_FFPROBE="${VIDEO_FFPROBE:-$PHYSICS_IQ_ENV/bin/ffprobe}"
    if [[ "$profile" == super ]]; then
      export GENERATION_GPUS="${GENERATION_GPUS:-0,1,2,3}"
    else
      export GENERATION_GPUS="${GENERATION_GPUS:-0}"
    fi
    if [[ "$profile" != nano ]]; then
      [[ -f "$WORLDAAKIT_DATA/physics-iq/prompts/nvidia-i2v-prompts.json" ]] || {
        echo 'Download the fixed prompt asset first: bash examples/physics-iq-verified/download_prompts.sh' >&2
        exit 1
      }
    fi
    ;;
  minimax)
    config=physics-iq-minimax-h3-verified.yaml
    : "${MINIMAX_CHECKPOINT:?Set MINIMAX_CHECKPOINT}" "${MINIMAX_H3_ENV:?Set MINIMAX_H3_ENV}"
    : "${MINIMAX_BASE_URL:?Start the resident FL2VA service and set MINIMAX_BASE_URL}"
    export VIDEO_FFMPEG="${VIDEO_FFMPEG:-$PHYSICS_IQ_ENV/bin/ffmpeg}"
    export VIDEO_FFPROBE="${VIDEO_FFPROBE:-$PHYSICS_IQ_ENV/bin/ffprobe}"
    ;;
  lingbot)
    config=physics-iq-lingbot-v2-verified.yaml
    : "${LINGBOT_CHECKPOINT:?Set LINGBOT_CHECKPOINT}" "${LINGBOT_REPO:?Set LINGBOT_REPO}" "${LINGBOT_ENV:?Set LINGBOT_ENV}"
    export VIDEO_FFMPEG="${VIDEO_FFMPEG:-$PHYSICS_IQ_ENV/bin/ffmpeg}"
    export GENERATION_GPUS="${GENERATION_GPUS:-0,1,2,3,4,5,6,7}"
    ;;
  seedance)
    config=physics-iq-seedance2.5-verified.yaml
    : "${SEEDANCE_BASE_URL:?Set the gateway used by your Seedance provider}"
    [[ "${CONFIRM_PAID_GENERATION:-}" == 1 ]] || {
      echo 'Seedance submits paid API tasks. Set CONFIRM_PAID_GENERATION=1 to run.' >&2
      exit 1
    }
    ;;
  muse)
    config=physics-iq-muse-video-verified.yaml
    : "${MUSE_VIDEO_BASE_URL:?Set the compatible Muse Video gateway URL}"
    : "${MUSE_VIDEO_API_KEY:?Set the gateway API key in your environment}"
    [[ "${CONFIRM_PAID_GENERATION:-}" == 1 ]] || {
      echo 'Muse Video submits paid API tasks. Set CONFIRM_PAID_GENERATION=1 to run.' >&2
      exit 1
    }
    ;;
  *) echo 'Usage: bash examples/physics-iq-verified/run.sh [wan|super|edge|nano|minimax|lingbot|seedance|muse]' >&2; exit 2 ;;
esac
export PYTHONPATH="${KIT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
for action in setup doctor run; do
  "${PYTHON_BIN}" -m worldaakit suite "${action}" --config "${KIT}/examples/physics-iq-verified/$config"
done
