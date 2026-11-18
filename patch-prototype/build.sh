#!/usr/bin/env bash
set -euo pipefail
D="$(cd -- "$(dirname -- "$0")" && pwd)"
L=/home/dax/llama.cpp
mkdir -p "$D/build"
timeout --signal=KILL 180s /usr/bin/c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -I"$L/include" -I"$L/ggml/include" \
  "$D/patch.cpp" -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -lggml-base -o "$D/build/patch"
sha256sum "$D/patch.cpp" "$D/build/patch" > "$D/build/sha256.txt"
echo built
