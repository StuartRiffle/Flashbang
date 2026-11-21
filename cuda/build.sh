#!/bin/sh
# Linux: nvcc for the kernels, g++ (C++20) for the host bench
set -e
cd "$(dirname "$0")"
mkdir -p build
CUDA=${CUDA:-/usr/local/cuda}
$CUDA/bin/nvcc -c -O3 -std=c++17 -lineinfo -gencode arch=compute_86,code=[sm_86,compute_86] ${ARCH:-} -o build/fbcu.o fbcu.cu
${CXX:-g++} -c -O2 -std=c++20 -DNDEBUG -I$CUDA/include -o build/fbcu_bench.o fbcu_bench.cpp
${CXX:-g++} -o fbcu build/fbcu_bench.o build/fbcu.o -L$CUDA/lib64 -lcudart -lpthread
echo built fbcu
