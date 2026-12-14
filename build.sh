#!/usr/bin/env bash
set -e

mkdir -p build
g++ -std=c++17 -O2 -Wall -Wextra \
    -INeuronale-Netz \
    Jarvis/main.cpp \
    Neuronale-Netz/netz.cpp \
    -o build/jarvis

./build/jarvis