#!/usr/bin/env bash
# Isolated, optional benchmark dependency. Do not install a serving engine.
set -euo pipefail
cd "$(dirname "$0")"
pin=aca5d9a8a62474035c15d114d40a01abc8c94b51
base=https://raw.githubusercontent.com/snowflakedb/ArcticInference/$pin
src="${T:?set T to the experiment scratch directory}/arctic"
mkdir -p "$src/src" "$src/arctic_inference/suffix_decoding"
for name in CMakeLists.txt bindings.cc suffix_tree.cc int32_map.h suffix_tree.h; do
 if [[ ! -e "$src/src/$name" ]]; then
  curl -fsSL --retry 2 "$base/csrc/suffix_decoding/$name" -o "$src/src/$name"
 fi
done
dest="$src/arctic_inference/suffix_decoding"
if [[ ! -f "$dest/cache.py" ]]; then
 curl -fsSL --retry 2 "$base/arctic_inference/suffix_decoding/cache.py" -o "$dest/cache.py"
fi
sums="$PWD/arctic.sha"
(cd "$src" && sha256sum -c "$sums")
cmake -G Ninja -S "$src/src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="${PY:-$(command -v python3)}" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$dest"
cmake --build "$src/build" --parallel 2
