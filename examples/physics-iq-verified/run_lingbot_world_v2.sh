#!/usr/bin/env bash
# Basic BPP, static camera. Set LINGBOT_CHECKPOINT or WORLDAAKIT_MODELS.
# Requires PHYSICS_IQ_ENV, LINGBOT_REPO and LINGBOT_ENV.
# Requires eight GPUs; per-sample seeds and camera settings are in the YAML.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LINGBOT_CHECKPOINT="${LINGBOT_CHECKPOINT:-${WORLDAAKIT_MODELS:-$(worldaakit paths models)}/lingbot-world-v2-14b-causal-fast}"
exec bash "$HERE/run.sh" lingbot
