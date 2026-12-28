include toolchain.mk

.PHONY: cpu gpu test test-cpu test-mock test-device clean moat-cpu voxel-cpu general-cpu \
        moat-gpu voxel-gpu general-gpu flint-verifier

cpu: moat-cpu voxel-cpu general-cpu bin/test_iv_math_host bin/test_multi_gpu bin/test_moat_streams

moat-cpu:
	$(MAKE) -C moat cpu
voxel-cpu:
	$(MAKE) -C voxel cpu
general-cpu:
	$(MAKE) -C moat_general cpu cold-verifier unit-test
flint-verifier: bin/verify_cert_flint

gpu: bin/preflight_cuda moat-gpu voxel-gpu general-gpu
	ln -sf ../moat/moat_r2_gpu bin/moat_r2_gpu
	ln -sf ../voxel/voxel_strict_gpu bin/voxel_strict
	ln -sf ../voxel/cold_verify_cert bin/cold_verify_cert

moat-gpu:
	$(MAKE) -C moat gpu ARCH=$(ARCH)
voxel-gpu:
	$(MAKE) -C voxel gpu ARCH=$(ARCH)
general-gpu:
	$(MAKE) -C moat_general gpu ARCH=$(ARCH)

bin:
	mkdir -p $@
bin/preflight_cuda: orchestrator/preflight_cuda.cu | bin
	$(NVCC) $(DEPFLAGS) $(NVCCFLAGS) $< -o $@
bin/test_iv_math_host: tests/test_iv_math_host.cpp | bin
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) -Iinclude $< -o $@
bin/test_iv_math_cuda_mock: tests/test_iv_math_host.cpp | bin
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) -DIV_TEST_MOCK_CUDA_ARCH -Iinclude $< -o $@
bin/test_multi_gpu: orchestrator/test_multi_gpu.cpp | bin
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) $< -o $@
bin/test_moat_streams: tests/test_moat_streams.cpp | bin
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) $< -o $@
bin/verify_cert_flint: tests/verify_cert_flint.cpp | bin
	$(CXX) $(DEPFLAGS) $(CXXFLAGS) -march=native $< -o $@ $(FLINT_FLAGS)

test: test-cpu test-mock

test-cpu: cpu
	bin/test_iv_math_host --self-test
	bin/test_moat_streams
	bin/test_multi_gpu
	$(MAKE) -C moat test
	$(MAKE) -C moat_general test-cpu
	$(MAKE) -C voxel test

test-mock: bin/test_iv_math_cuda_mock
	@echo "Host-only CUDA branch checks (no device execution)"
	bin/test_iv_math_cuda_mock --self-test
	$(MAKE) -C voxel mock-cuda
	$(MAKE) -C moat_general check-cuda-syntax

# A real GPU and its driver are required only for this explicit target.
test-device: gpu flint-verifier
	$(MAKE) -C voxel voxel_strict
	bin/preflight_cuda --device 0
	REFERENCE_VOXEL="$(CURDIR)/voxel/voxel_strict" $(PYTHON) -B tests/test_cuda_replay.py

clean:
	rm -f $(depfiles)
	$(MAKE) -C moat clean
	$(MAKE) -C moat_general clean
	$(MAKE) -C voxel clean
	rm -f bin/preflight_cuda bin/moat_r2_gpu bin/voxel_strict bin/cold_verify_cert \
	      bin/test_iv_math_host bin/test_iv_math_cuda_mock bin/test_multi_gpu \
	      bin/test_moat_streams bin/verify_cert_flint
	@rmdir --ignore-fail-on-non-empty bin 2>/dev/null || true

PROGRAMS := bin/preflight_cuda bin/test_iv_math_host bin/test_iv_math_cuda_mock \
    bin/test_multi_gpu bin/test_moat_streams bin/verify_cert_flint
include ../../mk/dependencies.mk
