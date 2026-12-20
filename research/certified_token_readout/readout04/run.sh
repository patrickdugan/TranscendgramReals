#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export W="${W:-$PWD/../.work/04}"
mkdir -p "$W"
export W="$(realpath "$W")"
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$W/hf" PYTHONDONTWRITEBYTECODE=1
py=${PY:-python3}
case "$1" in
 build)
 g++ -O3 -std=c++17 -march=native -ffp-contract=off -fno-fast-math -fopenmp -fPIC -shared -Wall -Wextra head.cpp project.cpp -lgmpxx -lgmp -o "$W/head.so" ;;
 fetch|model|geometry|test|dev|bench|audit|heads|verify|drift|stock|plot)
 shift_arg=$1
 shift
 taskset -c "${CORES:-0-3}" "$py" -u "$shift_arg.py" "$@" ;;
 *) exit 2 ;;
esac
