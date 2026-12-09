#!/usr/bin/env bash
# Basic BPP, seed 42. Set MINIMAX_CHECKPOINT or WORLDAAKIT_MODELS.
# Requires PHYSICS_IQ_ENV, MINIMAX_H3_ENV and MINIMAX_BASE_URL.
# Start the SGLang 0.5.20 FL2VA resident service before running this script.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MINIMAX_CHECKPOINT="${MINIMAX_CHECKPOINT:-${WORLDAAKIT_MODELS:-$(worldaakit paths models)}/MiniMax-H3}"
exec bash "$HERE/run.sh" minimax
