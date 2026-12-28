# Production CUDA solvers use directed rounding on the host and disable
# contraction on both sides. The FP64 C++17 polygon emulator is separate.
CXX ?= g++
NVCC ?= nvcc
ARCH ?= native
PYTHON ?= python3
ENGINE_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
include $(ENGINE_DIR)flint.mk

HOST_FP := -frounding-math -fno-fast-math -ffp-contract=off
CXXFLAGS := -O3 -std=c++20 $(HOST_FP) -pthread -Wall -Wextra -Werror
NVCCFLAGS := -O3 -std=c++20 -arch=$(ARCH) --fmad=false -Xptxas=-v \
             -Xcompiler=-frounding-math,-fno-fast-math,-ffp-contract=off,-pthread
