#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -march=native -ffp-contract=off -fno-fast-math -fopenmp -fPIC -shared -Wall -Wextra packed.cpp -o "${LIB05:-./packed.so}"
