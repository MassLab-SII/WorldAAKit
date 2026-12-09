#!/usr/bin/env bash
# From WorldAAKit/: bash examples/world-in-world/run.sh ar plan
set -euo pipefail

benchmark="${1:-}"
operation="${2:-plan}"
case "$benchmark" in
  ar) required=(WIW_HABITAT_ENV WIW_HABITAT_SOURCE_ROOT WIW_SAM2_HOST) ;;
  ignav) required=(WIW_HABITAT_ENV WIW_HABITAT_SOURCE_ROOT) ;;
  aeqa) required=(WIW_HABITAT_ENV WIW_HABITAT_SOURCE_ROOT WIW_GROUNDING_SAM2_HOST WIW_JUDGE_HOST) ;;
  manipulation) required=(WIW_MANIP_ENV WIW_MANIP_DATA_ROOT WIW_COPPELIASIM_ROOT) ;;
  *) echo "usage: $0 {ar|ignav|aeqa|manipulation} {plan|setup|doctor|run}" >&2; exit 2 ;;
esac
case "$operation" in
  plan|setup|doctor|run) ;;
  *) echo "unknown operation: $operation" >&2; exit 2 ;;
esac
required+=(WIW_COSMOS_CHECKPOINT WIW_COSMOS_ENV WIW_MODEL_GPUS WIW_SIM_GPU
           WIW_DATA_ROOT WIW_VLLM_HOST WIW_OUTPUT_ROOT)
for name in "${required[@]}"; do
  if [[ -z "${!name:-}" ]]; then
    echo "set $name before using the World-in-World example" >&2
    exit 2
  fi
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${WORLDAAKIT_PYTHON:-python}" -m worldaakit.cli suite "$operation" \
  --config "$script_dir/$benchmark.yaml" --test
