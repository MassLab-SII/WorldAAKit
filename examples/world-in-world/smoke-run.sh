#!/usr/bin/env bash
# World-in-World one-episode smoke runner.
#
#   From WorldAAKit/:
#     bash examples/world-in-world/smoke-run.sh ar           plan
#     bash examples/world-in-world/smoke-run.sh aeqa         run
#     bash examples/world-in-world/smoke-run.sh manipulation doctor
#
# Runs one episode per benchmark (Manipulation: one episode pair) to verify setup.
set -euo pipefail

benchmark="${1:-}"
operation="${2:-plan}"

case "$benchmark" in
  ar)            config="wan-a14b-ar-smoke.yaml"
                 required=(WIW_WAN_A14B_CHECKPOINT WIW_WAN_A14B_ENV WIW_MODEL_GPUS_A14B WIW_SAM2_HOST) ;;
  ignav)         config="wan-a14b-ignav-smoke.yaml"
                 required=(WIW_WAN_A14B_CHECKPOINT WIW_WAN_A14B_ENV WIW_MODEL_GPUS_A14B) ;;
  aeqa)          config="wan-a14b-aeqa-smoke.yaml"
                 required=(WIW_WAN_A14B_CHECKPOINT WIW_WAN_A14B_ENV WIW_MODEL_GPUS_A14B
                           WIW_GROUNDING_SAM2_HOST WIW_JUDGE_HOST) ;;
  manipulation)  config="wan-a14b-manipulation.yaml"
                 required=(WIW_WAN_A14B_CHECKPOINT WIW_WAN_A14B_ENV WIW_MODEL_GPUS_A14B
                           WIW_MANIP_DATA_ROOT WIW_MANIP_ENV WIW_COPPELIASIM_ROOT) ;;
  *) echo "usage: $0 {ar|ignav|aeqa|manipulation} {plan|setup|doctor|run}" >&2; exit 2 ;;
esac

case "$operation" in
  plan|setup|doctor|run) ;;
  *) echo "unknown operation: $operation" >&2; exit 2 ;;
esac

required+=(WIW_DATA_ROOT WIW_SIM_GPU WIW_VLLM_HOST WIW_OUTPUT_ROOT)
missing=()
for name in "${required[@]}"; do
  [[ -n "${!name:-}" ]] || missing+=("$name")
done
if (( ${#missing[@]} )); then
  echo "set these before using the ${benchmark} smoke example: ${missing[*]}" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
echo "[smoke] bench=$benchmark op=$operation config=$config" >&2
echo "[smoke] gen_gpus=${WIW_MODEL_GPUS_A14B:-${WIW_MODEL_GPUS:-?}} sim_gpu=${WIW_SIM_GPU} vllm=${WIW_VLLM_HOST}" >&2

# Interpreter order: explicit override -> WorldAAKit controller env -> python3 on PATH.
python_bin="${WORLDAAKIT_PYTHON:-${WIW_PY:-python3}}"
if ! "$python_bin" -c "import worldaakit" >/dev/null 2>&1; then
  echo "python '$python_bin' cannot import worldaakit." >&2
  echo "export WORLDAAKIT_PYTHON=/path/to/python with WorldAAKit installed and retry." >&2
  exit 2
fi
exec "$python_bin" -m worldaakit.cli suite "$operation" \
  --config "$script_dir/$config"
