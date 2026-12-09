#!/usr/bin/env bash
# Build against the current container libc; never install into system paths.
set -euo pipefail
OUT="${1:?usage: build.sh /persistent/compat-directory}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
CMAKE_BIN="$OUT/build-tools/cmake/data/bin/cmake"
if [[ ! -x "$CMAKE_BIN" ]]; then
  python3 -m pip install --disable-pip-version-check --target "$OUT/build-tools" cmake==3.31.6
fi
export PATH="$(dirname "$CMAKE_BIN"):$PATH"
if [[ ! -d "$OUT/source/.git" ]]; then
  git clone --depth 1 --branch vulkan-sdk-1.4.341.0 \
    https://github.com/KhronosGroup/Vulkan-Profiles.git "$OUT/source"
fi
test "$(git -C "$OUT/source" rev-parse HEAD)" = a400d0b10059b2cc3cd285475593eee79975a5c4
cmake -S "$OUT/source" -B "$OUT/build" -DCMAKE_BUILD_TYPE=Release \
  -DUPDATE_DEPS=ON -DBUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$OUT/install"
cmake --build "$OUT/build" --parallel 8
find "$OUT/build" -name libVkLayer_khronos_profiles.so -exec sha256sum {} \;
