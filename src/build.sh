#!/bin/sh
# fbop, the kernels' standalone verifier and benchmark (README.md); the engine builds its own copies of the ISA objects
# (rt/build.sh). Linux / g++: one TU per ISA with its own -m flags, baseline objects linked first
set -e
cd "$(dirname "$0")"
mkdir -p build
CF="-c -O3 -g -std=c++20 -DNDEBUG"
A2="-mavx2 -mfma -mf16c -mbmi -mbmi2 -mlzcnt -mpopcnt"
A5="$A2 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512cd"
${CXX:-g++} $CF fbop_bench.cpp -o build/fbop_bench.o &
for t in "scalar" "sse42 -msse4.2 -mpopcnt" "avx2 $A2" "avxvnni $A2 -mavxvnni" \
         "avx512 $A5" "avx512vnni $A5 -mavx512vnni -mavx512bf16" \
         "amx $A5 -mavx512vnni -mavx512bf16 -mamx-tile -mamx-int8 -mamx-bf16"; do
    set -- $t; f=$1; shift
    ${CXX:-g++} $CF "$@" isa/$f.cpp -o build/$f.o &
done
wait
${CXX:-g++} -o fbop build/fbop_bench.o build/scalar.o build/sse42.o build/avx2.o build/avxvnni.o \
    build/avx512.o build/avx512vnni.o build/amx.o -lpthread
echo built src/fbop
