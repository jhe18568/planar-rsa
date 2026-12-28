include ../toolchain.mk


.PHONY: all cpu cold-verifier unit-test gpu check-cuda-syntax test test-cpu clean

all: cpu cold-verifier unit-test check-cuda-syntax

cpu: moat_general_cpu

cold-verifier: moat_general_cold_verify

unit-test: test_moat_general

gpu: moat_general_gpu

moat_general_cpu: moat_general_cpu.cpp
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) moat_general_cpu.cpp -o moat_general_cpu

moat_general_cold_verify: moat_general_cold_verify.cpp
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) moat_general_cold_verify.cpp -o moat_general_cold_verify $(FLINT_FLAGS)

test_moat_general: test_moat_general_unit.cpp
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) test_moat_general_unit.cpp -o test_moat_general $(FLINT_FLAGS)

moat_general_gpu: moat_general_gpu.cu
	$(NVCC) $(DEPFLAGS) $(NVCCFLAGS) moat_general_gpu.cu -o moat_general_gpu

check-cuda-syntax: moat_general_gpu.cu
	$(CXX) -O2 -std=c++20 -Wall -Wextra -Werror -DMG_MOCK_CUDA -x c++ \
		$(HOST_FP) -pthread \
		-fsyntax-only moat_general_gpu.cu
	$(CXX) -O2 -std=c++20 -Wall -Wextra -Werror -DMG_MOCK_CUDA -D__CUDA_ARCH__=700 -x c++ \
		$(HOST_FP) -pthread \
		-fsyntax-only moat_general_gpu.cu
	@echo "[OK] moat_general_gpu.cu host and mock device syntax checks passed."

test: test-cpu check-cuda-syntax

test-cpu: cpu cold-verifier unit-test
	$(PYTHON) -B test_moat_general_negative.py

clean:
	rm -f $(depfiles)
	rm -f moat_general_cpu moat_general_cold_verify test_moat_general test_moat_general_unit moat_general_gpu

PROGRAMS := moat_general_cpu moat_general_cold_verify test_moat_general moat_general_gpu
include ../../../mk/dependencies.mk
