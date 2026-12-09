#!/usr/bin/env bash
# Basic BPP. Requires WORLDAAKIT_DATA, PHYSICS_IQ_ENV and SEEDANCE_BASE_URL.
# Set SEEDANCE_API_KEY and CONFIRM_PAID_GENERATION=1; this submits paid API tasks.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run.sh" seedance
