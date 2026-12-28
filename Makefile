CXX ?= g++
PYTHON ?= python3
JOBS ?= 4
ARCH ?= native
export OMP_NUM_THREADS ?= $(JOBS)
export OPENBLAS_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
FLAGS = -std=c++20 -fopenmp -O3 -march=native -Wall -Wextra
FP = -fno-fast-math -ffp-contract=off
.PHONY: all demo test check native-examples native-check reference-check global-clock-check voxel-check fourier-check continuous-check chirality aperture barrier cuda native native-cpu disk-rf-check general-rf-check law-audit-check
all: build/particles build/unions build/atlas build/aperture
# A clean checkout can run the standard CPU solvers without the optional
# adaptive arithmetic libraries. Probe only these dependencies, never a run.
.PHONY: rf-libraries
rf-libraries:
	@printf '%s\n' '#include <gmp.h>' '#include <mpfr.h>' 'int main() {}' | \
	  $(CXX) $(FLAGS) -x c++ - -lmpfr -lgmp -o /dev/null >/dev/null 2>&1 \
	  && echo yes || echo no
build:
	mkdir -p $@
build/particles: engines/particles/spheropolygon_rsa.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/unions: engines/particles/nonconvex_union_rsa.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) $< -o $@
build/atlas: engines/atlas/atlas.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) $< -o $@
build/aperture: engines/aperture/exact_keyhole_rsa.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) $< -o $@
build/chiral: engines/chiral/mixtures.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $< -o $@
build/native_direct_core: examples/native_direct_core.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/native_from_function: examples/native_from_function.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/fourier_collision_demo: examples/fourier_collision_demo.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/test_native_cpp: tests/test_native_cpp.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/test_fourier_collision: tests/test_fourier_collision.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/test_continuous_rsa: tests/test_continuous_rsa.cpp | build/particles
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/test_native_voxel: tests/test_native_voxel.cpp | build
	$(CXX) $(DEPFLAGS) -std=c++20 -O3 -march=native -Wall -Wextra -frounding-math $(FP) -I. $< -pthread -lgmp -lmpfr -o $@
build/naive_serial_rsa: tests/reference/naive_serial_rsa.cpp | build
	$(CXX) $(DEPFLAGS) -std=c++20 -O2 -Wall -Wextra $(FP) $< -o $@
build/test_naive_reference: tests/reference/test_naive_reference.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) $< -o $@
build/global_clock_verify: tests/global_clock_verify.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/global_clock_cold: tests/global_clock_cold.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
native-examples: build/native_direct_core build/native_from_function build/fourier_collision_demo
	./build/native_direct_core
	./build/native_from_function
	./build/fourier_collision_demo
build/test_periodic_pairs: tests/test_periodic_pairs.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/test_event_clock: tests/test_event_clock.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
build/test_certificate_layout: tests/test_certificate_layout.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
native-check: all native-examples build/test_native_cpp build/test_event_clock build/test_periodic_pairs build/test_certificate_layout
	./build/test_periodic_pairs
	./build/test_certificate_layout
	./build/test_event_clock
	./build/test_native_cpp
reference-check: build/naive_serial_rsa build/test_naive_reference build/atlas
	./build/test_naive_reference
global-clock-check: build/atlas build/global_clock_verify build/global_clock_cold
	./build/global_clock_verify
	$(PYTHON) tests/test_global_clock_cli.py
fourier-check: build/test_fourier_collision
	./build/test_fourier_collision
continuous-check: build/test_continuous_rsa
	./build/test_continuous_rsa
voxel-check: build/test_native_voxel
	./build/test_native_voxel
chirality: build/chiral
	./build/chiral rsa geometry/scalene_tri_L.json geometry/scalene_tri_R.json --L 16 --seed 3120000 --tau 64 --threads 1 --out build/mix.json
	$(PYTHON) tests/test_mixture.py
demo: all
	./build/particles run-batch examples/particles.json build/particles.json --workers $(JOBS)
	./build/unions run-batch examples/union.json build/union.json --workers 1
	./build/atlas verify-poses engines/atlas/periodic.json build/periodic.json --workers 1
	./build/aperture run-batch examples/aperture.json build/aperture.json --workers 1
smoke: demo native-check build/general_rf build/disk_rf
	$(PYTHON) tests/check.py
	$(PYTHON) tests/test_interface.py
check: smoke reference-check global-clock-check fourier-check continuous-check voxel-check \
    disk-rf-check general-rf-check law-audit-check
	$(PYTHON) tests/test_dependencies.py
test: check
.PHONY: smoke check-backends check-gpu check-arb benchmark benchmark-check
check-backends: aperture barrier chirality native-cpu
	$(MAKE) -C engines/cuda test
check-gpu: native
	$(MAKE) -C engines/cuda/moat_general cold-verifier
	$(MAKE) -C engines/native_cuda verify-cuda ARCH=$(ARCH)
	$(MAKE) -C engines/cuda test-device ARCH=$(ARCH)
	$(PYTHON) tests/test_gpu.py
check-arb: build/particles
	$(PYTHON) tests/verify_arb_rigor.py
	$(PYTHON) engines/cuda/tests/verify_iv_math_arb.py --workers $(JOBS)

build/disk_rf: engines/disk_rf/disk_rf.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/test_disk_rf: tests/test_disk_rf.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
disk-rf-check: build/disk_rf build/test_disk_rf
	./build/test_disk_rf
build/general_rf: engines/general_rf/general_rf.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/test_general_rf: tests/test_general_rf.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
general-rf-check: build/general_rf build/test_general_rf
	./build/test_general_rf
build/test_law_audit: tests/test_law_audit.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
law-audit-check: build/test_law_audit
	./build/test_law_audit
build/replay: benchmarks/replay.cpp | build
	$(CXX) $(DEPFLAGS) $(FLAGS) $(FP) -I. $< -o $@
benchmark: build/replay build/particles build/atlas
	$(PYTHON) benchmarks/run.py --boxes 128
benchmark-check: build/replay build/particles build/atlas build/general_rf
	$(PYTHON) benchmarks/run.py --quick --output build/benchmark-smoke.json
	$(PYTHON) benchmarks/run.py --adaptive --quick --output build/adaptive-smoke.json
aperture: build/aperture
	$(PYTHON) -B -m pytest -q -p no:cacheprovider tests/test_aperture.py
barrier:
	$(MAKE) -C engines/strict_polygon_barrier test JOBS=$(JOBS)
cuda:
	$(MAKE) -C engines/cuda gpu ARCH=$(ARCH)
native:
	$(MAKE) -C engines/native_cuda cuda ARCH=$(ARCH)
native-cpu:
	$(MAKE) -C engines/native_cuda cpu verify-cpu

PROGRAMS := build/particles build/unions build/atlas build/aperture build/chiral \
    build/native_direct_core build/native_from_function build/fourier_collision_demo \
    build/test_native_cpp build/test_fourier_collision build/test_continuous_rsa \
    build/test_native_voxel build/naive_serial_rsa build/test_naive_reference \
    build/global_clock_verify build/global_clock_cold build/test_event_clock \
    build/test_certificate_layout build/test_periodic_pairs build/replay \
    build/disk_rf build/test_disk_rf build/general_rf build/test_general_rf build/test_law_audit
include mk/dependencies.mk
