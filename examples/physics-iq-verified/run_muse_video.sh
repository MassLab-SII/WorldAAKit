#!/usr/bin/env bash
# Basic BPP; set the gateway URL, API key and CONFIRM_PAID_GENERATION=1.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/run.sh" muse
