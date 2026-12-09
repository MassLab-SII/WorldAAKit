#!/usr/bin/env bash
# Frozen expanded BPP, seed 0. Set COSMOS3_SUPER_CHECKPOINT or WORLDAAKIT_MODELS.
# Requires PHYSICS_IQ_ENV, COSMOS3_REPO, COSMOS3_ENV,
# COSMOS_WAN_VAE_PATH and COSMOS_AVAE_DIR. Defaults to four GPUs.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export COSMOS3_CHECKPOINT="${COSMOS3_SUPER_CHECKPOINT:-${WORLDAAKIT_MODELS:-$(worldaakit paths models)}/Cosmos3-Super-Image2Video}"
bash "$HERE/download_prompts.sh"
exec bash "$HERE/run.sh" super
