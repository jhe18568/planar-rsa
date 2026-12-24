include ../toolchain.mk
LDFLAGS := -lgmp -lmpfr -pthread
NVCCLD    := -lgmp -lmpfr -lpthread
# Older CUDA assemblers support only the driver's parallel optimizer.
PTXAS_PARALLEL = $(shell ptxas --help 2>/dev/null | grep -q -- '--split-compile' && echo -Xptxas=--split-compile=4)

HEADERS := voxel_host_threads.hpp voxel_geometry.cuh exact_fallback_gmp.hpp voxel_strict_kernels.cuh $(RAIN_HEADERS) $(GPU_SCHEDULER) $(BUILD_CONFIG)

.PHONY: all cpu gpu test mock-cuda clean

all: cpu

cpu: cold_verify_cert voxel_strict test_voxel_strict

cold_verify_cert: cold_verify_cert.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) cold_verify_cert.cpp $(LDFLAGS) -o $@

voxel_strict: voxel_strict.cu cold_verify_cert.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -x c++ voxel_strict.cu $(LDFLAGS) -o $@

test_voxel_strict: test_voxel_strict.cpp cold_verify_cert.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) test_voxel_strict.cpp $(LDFLAGS) -o $@

test_union_moments_seams: test_union_moments_seams.cpp voxel_geometry.cuh $(IV_HEADER) $(BUILD_CONFIG)
	$(CXX) $(CXXFLAGS) $< -o $@

gpu: voxel_strict_gpu cold_verify_cert

voxel_strict_gpu: voxel_strict.cu cold_verify_cert.cpp $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(PTXAS_PARALLEL) voxel_strict.cu $(NVCCLD) -o $@

# Mock-CUDA sm_70 compile check: compiles ALL VX_HD device paths under
# __CUDA_ARCH__=700 to guarantee zero x87 long double / STL leaks on Volta!
mock-cuda: test_mock_cuda_sm70
	./test_mock_cuda_sm70

test_mock_cuda_sm70: test_voxel_strict.cpp cold_verify_cert.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -DVOXEL_MOCK_CUDA_SM70 test_voxel_strict.cpp $(LDFLAGS) -o $@

test: cpu test_union_moments_seams
	./test_union_moments_seams
	@tmp=$$(mktemp -d) && TMPDIR="$$tmp" ./test_voxel_strict && rmdir "$$tmp"

clean:
	rm -f cold_verify_cert voxel_strict voxel_strict_gpu test_voxel_strict test_mock_cuda_sm70 test_union_moments_seams
