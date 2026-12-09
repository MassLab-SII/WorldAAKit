#!/usr/bin/env bash
# Download the immutable public prompt asset used by the expanded recipes.
set -Eeuo pipefail
WORLDAAKIT_DATA="${WORLDAAKIT_DATA:-$(worldaakit paths data)}"
export WORLDAAKIT_DATA
directory="$WORLDAAKIT_DATA/physics-iq/prompts"
asset="$directory/nvidia-i2v-prompts.json"
checksum=e9ee348b3f8fb6cf072ddec7f2afae20df278f2e6819d85b287781c325a5ff25
mkdir -p "$directory"
if [[ -f "$asset" ]]; then
  printf '%s  %s\n' "$checksum" "$asset" | sha256sum -c -
  exit 0
fi
temporary="$(mktemp "$directory/prompts.XXXXXXXX.json")"
trap 'rm -f -- "$temporary"' EXIT
curl --fail --location --retry 3 \
  https://raw.githubusercontent.com/NVIDIA/cosmos/c3e4354c96cc8c9c311babc93b51edc6fea43fb9/evaluation/cosmos3/generator/physics_iq/assets/i2v_prompts.json \
  -o "$temporary"
printf '%s  %s\n' "$checksum" "$temporary" | sha256sum -c -
mv -- "$temporary" "$asset"
