NVCC ?= nvcc
CXX ?= g++
ARCH ?= native
FMAD ?= false
MAXRREG ?=
OMP ?= 1
BUILD_DIR ?= ../../build/native

NVCC_FLAGS := -O3 --std=c++17 -arch=$(ARCH) --fmad=$(FMAD) -Xptxas -v
ifneq ($(MAXRREG),)
NVCC_FLAGS += --maxrregcount=$(MAXRREG)
endif
HOST_FLAGS := -x c++ -DRSA2D_CPU_EMULATION -std=c++17 -Wall -Wextra -Werror -ffp-contract=off
CLI_FLAGS := $(HOST_FLAGS) -O3
ifeq ($(OMP),1)
CLI_FLAGS += -fopenmp
endif

SOURCES := rsa2d_native.cu rsa2d_native_core.cuh Makefile
CPU_LIB := $(BUILD_DIR)/librsa2d_native_cpu_emu.so
CPU_CLI := $(BUILD_DIR)/rsa2d_cpu_bench
DEVICE_DIR := $(BUILD_DIR)/$(ARCH)-fmad$(FMAD)-r$(or $(MAXRREG),auto)
GPU_LIB := $(DEVICE_DIR)/librsa2d_native.so
GPU_CLI := $(DEVICE_DIR)/rsa2d_cuda_bench

.PHONY: all cuda cpu verify-cpu verify-cuda clean
all: cuda
cuda: $(GPU_LIB) $(GPU_CLI)
cpu: $(CPU_LIB) $(CPU_CLI)

$(BUILD_DIR) $(DEVICE_DIR):
	mkdir -p $@

$(GPU_LIB): $(SOURCES) | $(DEVICE_DIR)
	$(NVCC) $(NVCC_FLAGS) -shared -Xcompiler -fPIC $< -o $@
$(GPU_CLI): rsa2d_cuda_bench.cu $(SOURCES) | $(DEVICE_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
$(CPU_LIB): $(SOURCES) | $(BUILD_DIR)
	$(CXX) $(HOST_FLAGS) -O2 -shared -fPIC $< -o $@ -lm
$(CPU_CLI): rsa2d_cuda_bench.cu $(SOURCES) | $(BUILD_DIR)
	$(CXX) $(CLI_FLAGS) $< -o $@ -lm

verify-cpu: $(CPU_CLI)
	$(CPU_CLI) --mode verify
	$(CPU_CLI) --mode smoke
verify-cuda: $(GPU_CLI)
	$(GPU_CLI) --mode verify
	$(GPU_CLI) --mode smoke

clean:
	rm -f $(GPU_LIB) $(GPU_CLI) $(CPU_LIB) $(CPU_CLI)
