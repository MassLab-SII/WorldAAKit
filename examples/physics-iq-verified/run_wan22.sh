#!/usr/bin/env bash
# Basic BPP. Set WAN22_CHECKPOINT or WORLDAAKIT_MODELS.
# Requires PHYSICS_IQ_ENV and WAN22_ENV. Defaults to four GPUs.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export WAN22_CHECKPOINT="${WAN22_CHECKPOINT:-${WORLDAAKIT_MODELS:-$(worldaakit paths models)}/Wan2.2-I2V-A14B}"
exec bash "$HERE/run.sh" wan
