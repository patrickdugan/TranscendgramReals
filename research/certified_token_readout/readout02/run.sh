#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ROOT="$PWD" T="${T:-$PWD/.work}" RESULTS="${RESULTS:-$PWD/.work/02}"
mkdir -p "$T" "$RESULTS"
export T="$(realpath "$T")" RESULTS="$(realpath "$RESULTS")"
export Q="$T/qtp10" OUT="$T/qtp10/base/results" S="$T/cache" R10="$T/qtp10/results"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$ROOT:$Q/base:$Q:$T/story:$T/deps"
py=${PY:-python3}
case "$1" in
  test) bash run.sh test; PYTHONPATH="$ROOT/readout02:$PYTHONPATH" "$py" -m unittest -v test_metric ;;
  bench) "$py" readout02/study.py ;;
  stream) (cd "$Q"; "$py" "$ROOT/readout02/online.py") ;;
  dev) "$py" readout02/geometry.py ;;
  fit|fresh) (cd "$Q"; "$py" "$ROOT/readout02/states.py" "$1") ;;
  phase)
    q=a9899e6d4308117a1ac16a7e4a68a4d123870e67
    if [[ -z "${HYBRID:-}" ]]; then
      HYBRID="$T/source"
      git init -q --bare "$HYBRID"
      git -C "$HYBRID" fetch -q --depth=1 https://github.com/patrickdugan/hybrid-notebook.git "$q"
    fi
    mkdir -p "$T/phase"
    git -C "$HYBRID" archive "$q:research/quantum_token_prediction/phase_mixer" | tar xf - -C "$T/phase"
    PYTHONPATH="$T/phase" "$py" readout02/phase.py ;;
  *) exit 2 ;;
esac
