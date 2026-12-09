#!/usr/bin/env bash
# From WorldAAKit/: bash examples/world-in-world/wan-run.sh ar plan
set -euo pipefail
task="${1:-}"
operation="${2:-plan}"
case "$task" in
  ar) required=(WIW_SAM2_HOST) ;;
  ignav) required=() ;;
  aeqa) required=(WIW_GROUNDING_SAM2_HOST WIW_JUDGE_HOST) ;;
  *) echo "usage: $0 {ar|ignav|aeqa} {plan|setup|doctor|run}" >&2; exit 2 ;;
esac
case "$operation" in
  plan|setup|doctor|run) ;;
  *) echo "unknown operation: $operation" >&2; exit 2 ;;
esac
required+=(WIW_WAN_CHECKPOINT WIW_WAN_ENV WIW_MODEL_GPUS WIW_SIM_GPU WIW_DATA_ROOT
           WIW_HABITAT_ENV WIW_VLLM_HOST WIW_OUTPUT_ROOT)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "set $name before using the Wan World-in-World example" >&2
    exit 2
  fi
done
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${WORLDAAKIT_PYTHON:-python}" -m worldaakit.cli suite "$operation" \
  --config "$script_dir/wan-$task.yaml"
