#!/usr/bin/env bash
# Frozen expanded BPP, seed 2. Set COSMOS3_EDGE_CHECKPOINT or WORLDAAKIT_MODELS.
# Requires PHYSICS_IQ_ENV, COSMOS3_REPO, COSMOS3_ENV,
# COSMOS_WAN_VAE_PATH and COSMOS_AVAE_DIR. Defaults to one GPU.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export COSMOS3_CHECKPOINT="${COSMOS3_EDGE_CHECKPOINT:-${WORLDAAKIT_MODELS:-$(worldaakit paths models)}/Cosmos3-Edge}"
bash "$HERE/download_prompts.sh"
exec bash "$HERE/run.sh" edge
