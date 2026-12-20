#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export T="${T:-$PWD/.work}" ROOT="$PWD" RESULTS="${RESULTS:-$PWD/.work/results}"
mkdir -p "$T" "$RESULTS"
export T="$(realpath "$T")" RESULTS="$(realpath "$RESULTS")"
export Q="$T/qtp10" OUT="$T/qtp10/base/results" S="$T/cache" R10="$T/qtp10/results"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$Q/base:$Q:$T/story:$T/deps"
py=${PY:-python3}
flags=(-std=c++17 -O3 -march=native -fno-fast-math -ffp-contract=off -fPIC -Wall -Wextra)
verify(){
  echo "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611  $T/gutenberg.zip" | sha256sum --quiet -c -
  (cd "$Q"
   echo "b67c1d8fba85c272e3136a01c4fa8a1ffb478c423117d3a13a8d2bdfaa95b5e5  SHA256SUMS" | sha256sum --quiet -c -
   sha256sum --quiet -c SHA256SUMS
   for f in precise.cpp precision.py greedy.py; do cmp "$f" "$ROOT/upstream_qtp10/$f"; done)
  (cd "$T/story"; sha256sum --quiet -c "$ROOT/story.sha256")
}
case "${1:-test}" in
  fetch) bash fetch.sh; verify ;;
  build|test)
    g++ "${flags[@]}" -shared upstream_qtp10/precise.cpp -o "$T/copy.so"
    g++ "${flags[@]}" -shared readout.cpp oracle.cpp -lgmpxx -lgmp -o "$T/readout.so"
    if [[ ${1:-test} = test ]]; then "$py" -m unittest -v test_readout; fi ;;
  freeze|replay|stream)
    verify
    (cd "$Q"
     g++ "${flags[@]}" -shared route.cpp -o base/counts.so
     g++ "${flags[@]}" -shared "$ROOT/upstream_qtp10/precise.cpp" -o base/precise.so
     if [[ $1 = stream ]]; then "$py" "$ROOT/stream.py"; else "$py" "$ROOT/freeze.py" "$1"; fi) ;;
  dev|bench) "$py" bench.py "$1" ;;
  *) exit 2 ;;
esac
