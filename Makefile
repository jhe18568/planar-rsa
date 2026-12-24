CXX ?= g++
PYTHON ?= python3
JOBS ?= 4
ARCH ?= native
export OMP_NUM_THREADS ?= $(JOBS)
export OPENBLAS_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
FLAGS = -std=c++20 -fopenmp -O3 -march=native -Wall -Wextra
FP = -fno-fast-math -ffp-contract=off
INPUT_HEADERS = include/rsa_input.hpp include/rsa_particles.hpp include/rsa_atlas.hpp
.PHONY: all demo test check native-examples native-check reference-check global-clock-check voxel-check fourier-check continuous-check chirality aperture barrier cuda native native-cpu
all: build/particles build/unions build/atlas build/aperture
build:
	mkdir -p $@
build/particles: engines/particles/spheropolygon_rsa.cpp engines/particles/spheropolygon_rsa.hpp include/rsa_particles.hpp include/rsa_fourier_collision.hpp include/rsa_input.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
build/unions: engines/particles/nonconvex_union_rsa.cpp | build
	$(CXX) $(FLAGS) $(FP) $< -o $@
build/atlas: engines/atlas/atlas.cpp engines/atlas/atlas.hpp engines/atlas/atlas_global_clock.hpp | build
	$(CXX) $(FLAGS) $(FP) $< -o $@
build/aperture: engines/aperture/exact_keyhole_rsa.cpp | build
	$(CXX) $(FLAGS) $(FP) $< -o $@
build/chiral: engines/chiral/mixtures.cpp | build
	$(CXX) $(FLAGS) $< -o $@
build/native_direct_core: examples/native_direct_core.cpp engines/particles/spheropolygon_rsa.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
build/native_from_function: examples/native_from_function.cpp $(INPUT_HEADERS) engines/particles/spheropolygon_rsa.hpp engines/atlas/atlas.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
build/fourier_collision_demo: examples/fourier_collision_demo.cpp include/rsa_fourier_collision.hpp $(INPUT_HEADERS) engines/particles/spheropolygon_rsa.hpp engines/atlas/atlas.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
build/test_native_cpp: tests/test_native_cpp.cpp include/rsa_fourier_collision.hpp $(INPUT_HEADERS) engines/particles/spheropolygon_rsa.hpp engines/atlas/atlas.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
build/test_fourier_collision: tests/test_fourier_collision.cpp include/rsa_fourier_collision.hpp $(INPUT_HEADERS) engines/particles/spheropolygon_rsa.hpp engines/atlas/atlas.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/test_continuous_rsa: tests/test_continuous_rsa.cpp build/particles include/rsa_fourier_collision.hpp $(INPUT_HEADERS) engines/particles/spheropolygon_rsa.hpp engines/atlas/atlas.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/test_native_voxel: tests/test_native_voxel.cpp include/rsa_input.hpp include/rsa_voxel.hpp engines/cuda/voxel/voxel_strict_kernels.cuh engines/cuda/voxel/voxel_geometry.cuh | build
	$(CXX) -std=c++20 -O3 -march=native -Wall -Wextra -frounding-math $(FP) -I. $< -pthread -lgmp -lmpfr -o $@
build/naive_serial_rsa: tests/reference/naive_serial_rsa.cpp tests/reference/naive_serial_rsa.hpp | build
	$(CXX) -std=c++20 -O2 -Wall -Wextra $(FP) $< -o $@
build/test_naive_reference: tests/reference/test_naive_reference.cpp tests/reference/naive_serial_rsa.hpp | build
	$(CXX) -std=c++20 -O2 -Wall -Wextra $(FP) $< -o $@
build/global_clock_verify: tests/global_clock_verify.cpp tests/global_clock_cert.hpp tests/reference/naive_serial_rsa.hpp engines/atlas/atlas.hpp engines/atlas/atlas_global_clock.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
build/global_clock_cold: tests/global_clock_cold.cpp tests/global_clock_cert.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -lmpfr -lgmp -o $@
native-examples: build/native_direct_core build/native_from_function build/fourier_collision_demo
	./build/native_direct_core
	./build/native_from_function
	./build/fourier_collision_demo
build/test_event_clock: tests/test_event_clock.cpp engines/atlas/atlas.hpp engines/atlas/atlas_global_clock.hpp | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
build/test_certificate_layout: tests/test_certificate_layout.cpp engines/cuda/moat_general/moat_general_cert_io.hpp engines/cuda/moat_general/moat_general_types.cuh | build
	$(CXX) $(FLAGS) $(FP) -I. $< -o $@
native-check: all native-examples build/test_native_cpp build/test_event_clock build/test_certificate_layout
	./build/test_certificate_layout
	./build/test_event_clock
	./build/test_native_cpp
reference-check: build/naive_serial_rsa build/test_naive_reference build/atlas
	./build/test_naive_reference
global-clock-check: build/atlas build/global_clock_verify build/global_clock_cold
	./build/global_clock_verify
	$(PYTHON) -B -c "import json,pathlib,subprocess,tempfile; d=pathlib.Path(tempfile.mkdtemp(prefix='gc-cold-')); cfg=d/'in.json'; out=d/'out.json'; prims=json.loads(pathlib.Path('geometry/arrow.json').read_text())['primitives']; cfg.write_text(json.dumps({'shapes':[{'id':'disk','kind':'union','primitives':[{'kind':'disk','x':0,'y':0,'r':1}],'normalize_area':True},{'id':'dimer','kind':'union','primitives':[{'kind':'disk','x':-0.6,'y':0,'r':1},{'kind':'disk','x':0.6,'y':0,'r':1}],'normalize_area':True},{'id':'arrow','kind':'union','primitives':prims,'normalize_area':True}],'tasks':[{'label':'d','shape_id':'disk','L':12,'seed':101,'tau_prefill':32,'dump_poses':True,'verify_overlap':True,'voxel_finish':True},{'label':'m','shape_id':'dimer','L':12,'seed':101,'tau_prefill':32,'dump_poses':True,'verify_overlap':True,'voxel_finish':True},{'label':'a','shape_id':'arrow','L':12,'seed':101,'tau_prefill':32,'dump_poses':True,'verify_overlap':True,'voxel_finish':True}]})); subprocess.check_call(['./build/atlas','run-batch',str(cfg),str(out),'--workers','1','--strategy','global']); runs=json.loads(out.read_text())['runs']; lines=[]; [lines.extend([f'global {r[\"shape_id\"]} {int(r[\"L\"])} {r[\"seed\"]} {len(r[\"poses\"])}']+[f'{t:.17g} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}' for t,p in zip(r['arrival_taus'],r['poses'])]) for r in runs]; subprocess.run(['./build/global_clock_cold','--control'],input='\n'.join(lines)+'\n',text=True,check=True); import shutil; shutil.rmtree(d)"
fourier-check: build/test_fourier_collision
	./build/test_fourier_collision
continuous-check: build/test_continuous_rsa
	./build/test_continuous_rsa
voxel-check: build/test_native_voxel
	./build/test_native_voxel
chirality: build/chiral
	./build/chiral rsa geometry/scalene_tri_L.json geometry/scalene_tri_R.json --L 16 --seed 3120000 --tau 64 --threads 1 --out build/mix.json
demo: all
	./build/particles run-batch examples/particles.json build/particles.json --workers $(JOBS)
	./build/unions run-batch examples/union.json build/union.json --workers 1
	./build/atlas verify-poses engines/atlas/periodic.json build/periodic.json --workers 1
	./build/aperture run-batch examples/aperture.json build/aperture.json --workers 1
check: demo native-check
	$(PYTHON) tests/check.py
	$(PYTHON) tests/test_interface.py
test: check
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
