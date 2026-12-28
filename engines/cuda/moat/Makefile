include ../toolchain.mk
CXXFLAGS += -march=native
NVCCFLAGS += -DMOAT_CUDA_ARCH_STR=\"$(ARCH)\" -Xcompiler=-Wall,-Wextra
INCLUDES := -I../include -I../orchestrator

.PHONY: all cpu gpu cuda test clean
all: cpu test
cpu: moat_r2_cpu test_moat_r2
gpu cuda: moat_r2_gpu

moat_r2_cpu: moat_r2_gpu.cu
	$(CXX) $(DEPFLAGS) -x c++ $(CXXFLAGS) $(INCLUDES) $< -o $@
moat_r2_gpu: moat_r2_gpu.cu
	$(NVCC) $(DEPFLAGS) $(NVCCFLAGS) $(INCLUDES) $< -o $@
test_moat_r2: test_moat_r2.cpp
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) $(INCLUDES) $< -o $@

test: cpu
	./test_moat_r2
	$(PYTHON) -B test_disk_cli.py

clean:
	rm -f $(depfiles)
	rm -f moat_r2_cpu moat_r2_gpu test_moat_r2

PROGRAMS := moat_r2_cpu moat_r2_gpu test_moat_r2
include ../../../mk/dependencies.mk
