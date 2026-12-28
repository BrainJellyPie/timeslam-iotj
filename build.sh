#!/bin/sh
# Compiles the three C++ kernels next to the Python files that load them.
cd "$(dirname "$0")" || exit 1; set -e; CXX="${CXX:-g++}"
$CXX -O3 -march=native -ffast-math -shared -fPIC kern.cpp -o kern.so
$CXX -O3 -march=native -fopenmp-simd -shared -fPIC base.cpp -o base.so
$CXX -O3 -march=native -ffast-math -shared -fPIC seqrec_c.cpp -o seqrec_c.so
echo "kern.so, base.so, and seqrec_c.so compiled"
