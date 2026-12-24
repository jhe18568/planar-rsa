include ../toolchain.mk
CXXFLAGS += -march=native
NVCCFLAGS += -DMOAT_CUDA_ARCH_STR=\"$(ARCH)\" -Xcompiler=-Wall,-Wextra
INCLUDES := -I../include -I../orchestrator
HEADERS := moat_r2_kernels.cuh moat_stats.hpp $(RAIN_HEADERS) $(GPU_SCHEDULER)

.PHONY: all cpu gpu cuda test clean
all: cpu test
cpu: moat_r2_cpu test_moat_r2
gpu cuda: moat_r2_gpu

moat_r2_cpu: moat_r2_gpu.cu $(HEADERS) $(BUILD_CONFIG)
	$(CXX) -x c++ $(CXXFLAGS) $(INCLUDES) $< -o $@
moat_r2_gpu: moat_r2_gpu.cu $(HEADERS) $(BUILD_CONFIG)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) $< -o $@
test_moat_r2: test_moat_r2.cpp $(HEADERS) $(BUILD_CONFIG)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

test: cpu
	./test_moat_r2
	$(PYTHON) -B test_disk_cli.py

clean:
	rm -f moat_r2_cpu moat_r2_gpu test_moat_r2
