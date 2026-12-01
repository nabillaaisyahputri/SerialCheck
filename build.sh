#!/usr/bin/env bash
set -e

mkdir -p build

echo "Building Serial CPU inference..."
g++ -O3 -std=c++17 cpp/infer.cpp -o build/serial_infer

echo "Building OpenMP inference..."
g++ -O3 -std=c++17 -fopenmp cpp/infer.cpp -o build/openmp_infer

echo "Building Serial preprocessing..."
g++ -O3 -std=c++17 cpp/preprocess.cpp \
    $(pkg-config --cflags --libs opencv4) \
    -o build/preprocess_serial

echo "Building OpenMP preprocessing..."
g++ -O3 -std=c++17 -fopenmp cpp/preprocess.cpp \
    $(pkg-config --cflags --libs opencv4) \
    -o build/preprocess_openmp

echo "All binaries built successfully."
