#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROOT="$PWD" T="${T:-$PWD/.work}" OUT03="${OUT03:-$PWD/.work/03}"
mkdir -p "$T" "$OUT03"
export T="$(realpath "$T")" OUT03="$(realpath "$OUT03")" RESULTS="$ROOT/readout02/receipts"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$ROOT:$ROOT/readout03:$ROOT/readout02:$T/story:$T/deps"
py=${PY:-python3}
export TGR_TILES=1
flags=(-std=c++17 -O3 -march=native -fno-fast-math -ffp-contract=off -fPIC -Wall -Wextra -shared)
case "$1" in
  build|test)
    bash run.sh build
    g++ "${flags[@]}" readout03/decoder.cpp oracle.cpp -lgmpxx -lgmp -o "$T/tiles.so"
    if [[ $1 = test ]]; then
      g++ "${flags[@]}" -DPORTABLE readout03/decoder.cpp -lgmpxx -lgmp -o "$T/scalar.so"
      "$py" -m unittest -v test_tiles
    fi ;;
  pilot|freeze|generate|repeat)
    export Q="$T/qtp10" S="$T/cache" R10="$T/qtp10/results" OUT="$T/qtp10/base/results"
    export PYTHONPATH="$PYTHONPATH:$Q/base:$Q"
    (cd "$Q"; "$py" "$ROOT/readout03/online.py" "$1") ;;
  heads|heads-repeat|challenges) "$py" readout03/measure.py "$1" ;;
  quantum) "${QPY:-$py}" readout03/quantum.py ;;
  dev) "$py" readout03/reader.py ;;
  *) exit 2 ;;
esac
