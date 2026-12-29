# Planar RSA user guide

[C++ and CUDA](#native-c-and-cuda-programming) · [Batch files](#native-tools) · [Python](#python-interface) · [Shapes](#shape-definitions) · [Results](#reading-the-output) · [Verification](#verification)

Each run starts with an empty periodic square of side length `L`. Choose a particle, run independent boxes at a fixed `L`, then repeat at other sizes. Save the shape, seed range, box length, solver, strategy and source commit with your results.

## Native C++ and CUDA programming

### Calling the solver

Each solver core can be included directly in a user program without `include/` or Python:

1. **Single convex particle CPU core** — `#include "engines/particles/spheropolygon_rsa.hpp"`
   - Native builders in namespace `sphero_rsa`: `build_ellipse_shape(id, ar)`, `build_disk_hull_shape(id, disks)`, `build_arc_spline_shape(id, raw_arcs)`.
   - Run one box via `sphero_rsa::run_single_task(shape, task)` (`SimTask` / `SimResult`).
   - Compile: `g++ -std=c++20 -fopenmp -O3 -fno-fast-math -ffp-contract=off -I. my_run.cpp -o my_run`
   - Complete example: [examples/native_direct_core.cpp](examples/native_direct_core.cpp).

2. **Compound / nonconvex / high-vertex CPU core** — `#include "engines/atlas/atlas.hpp"`
   - Populate `nonconvex_rsa::UnionShape` with `nonconvex_rsa::Primitive` items (`Disk`, `Capsule`, or convex `Poly` up to 64 vertices per piece) and call `sh.compile(normalize_area, 0.0, nonconvex_rsa::TWO_PI)`.
   - Optionally select Stage 2 via `task.voxel_strategy` (default `VoxelStrategy::Standard`; explicit opt-in `GlobalClock`, `IndexedClock`, or `SingleOwnerClock`).
   - Run one box via `nonconvex_rsa::run_single_task(shape, task)` and inspect `res.actual_voxel_strategy`, `res.voxel_strategy_fallback`, and `res.voxel_strategy_fallback_reason`.
   - Compile: same flags as above (requires Boost headers for `<boost/multiprecision/cpp_int.hpp>`).

3. **Dual CPU / CUDA strict voxel core** — `#include "engines/cuda/voxel/voxel_strict_kernels.cuh"`
   - Build `rsa_voxel::Shape2D` directly (`make_disk`, `make_vc8_apex_ogive_c28_s58`, `make_spheropolygon_arc`, `detail_host::compile_primitive_union`, `detail_host::finalize_arc_body`, or `parse_shape_json_string`).
   - Run via `rsa_voxel::run_voxel_strict_rsa(shape, cfg)` (host CPU or CUDA device when compiled with `nvcc`).
   - Compile (CPU host): `g++ -std=c++20 -O3 -frounding-math -fno-fast-math -ffp-contract=off -I. my_voxel.cpp -pthread -lgmp -lmpfr -o my_voxel`
   - Compile (CUDA GPU): `nvcc -std=c++20 -O3 --fmad=false -arch=sm_XX -I. my_voxel.cu -lgmp -lmpfr -lpthread -o my_voxel_gpu`

Always keep `-fno-fast-math -ffp-contract=off` (and `-frounding-math` for interval-arithmetic builds, `--fmad=false` for `nvcc`) so geometric bounds and floating-point parity are preserved.

### Standalone C++ particle-input header (`include/rsa_input.hpp`)

`include/rsa_input.hpp` depends **only on the C++20 standard library** (no OpenMP, Boost, GMP, CUDA, or Python). It handles one-time geometry construction, validation, convex decomposition, capacity checks, approximation reporting, and JSON export. Thin opt-in headers convert `rsa_input::ParticleGeometry` to each core's native struct:

- [include/rsa_particles.hpp](include/rsa_particles.hpp): `to_particles_shape(geom)` / `to_particles_shape_folded(geom)` $\to$ `sphero_rsa::ShapeDef`, `to_particles_fourier_geom(geom)` $\to$ `PolarFourierRsaGeom`, and `run_particles_task(geom, task)` (dispatches both native `ShapeDef` and continuous `PolarFourier` through the single reusable `sphero_rsa::run_rsa_engine`)
- [include/rsa_atlas.hpp](include/rsa_atlas.hpp): `to_atlas_shape(geom)` $\to$ `nonconvex_rsa::UnionShape` (automatically applies exact convex fan splitting when a convex polygon has $N > 64$ vertices), `to_atlas_shape_folded(geom)` for opt-in bit-exact verified $C_4$/$C_2$ folding, and `run_atlas_task(geom, task)` (exposing `AtlasVoxelStrategy` / `task.voxel_strategy`)
- [include/rsa_voxel.hpp](include/rsa_voxel.hpp): `to_voxel_shape2d(geom)` $\to$ `rsa_voxel::Shape2D` (automatically applies exact convex fan splitting for $64 < N \le 248$; throws explicitly if capacity is exceeded or on CPU-only geometries)
- [include/rsa_rf.hpp](include/rsa_rf.hpp): `run_rf_task(geom, cfg)` dispatching `rsa_input::ParticleGeometry` to the circular-arc disk solver (`engines/disk_rf/`) or the shared adaptive-envelope rigid-body solver (`engines/rf/`)
- [include/rsa_fourier_collision.hpp](include/rsa_fourier_collision.hpp): standalone pure-STL continuous polar Fourier collision and conservative 3D voxel exclusion kernels (zero polygon discretization)

#### Available builders in `namespace rsa_input`

| Builder | Input | Resulting geometry | Approximation report |
|---|---|---|---|
| `make_disk(id)` | Analytic unit disk | Exact `Disk` | `exact_input = true` |
| `make_ellipse(id, ar)` | Aspect ratio $\ge 1$ | Exact Perram–Wertheim `Ellipse` | `exact_input = true` |
| `from_polygon(id, verts, r=0)` | Ordered simple contour (CW or CCW, repeated endpoint tolerated) | Convex $\to$ `Polygon` / `Spheropolygon`; nonconvex ($r=0$) $\to$ exact Ear-Clipping + Hertel–Mehlhorn `PrimitiveUnion` (never convex-hulled) | `exact_input = true` |
| `from_disk_hull(id, disks)` | List of `{x, y, r}` disks | Exact `DiskHull` | `exact_input = true` |
| `from_arcs(id, raw_arcs)` | Ordered circular arcs `{cx, cy, r, a0, a1}` | Exact Gauss-map `ArcSpline` | `exact_input = true` |
| `from_var_curv_triangle(id, params)` | `VarCurvTriangleParams` (`vc8_params()`, `w2a_params()`, or edited values) | Exact `ArcSpline` (VC8: 8 raw arcs $\to$ 10 compiled segments) | `exact_input = true` |
| `from_primitives(id, prims)` | `Primitive::disk`, `capsule`, `poly` | Exact `PrimitiveUnion` | `exact_input = true` |
| `from_polar(id, fn, n)` | Arbitrary C++ callable/lambda $r(\varphi) > 0$ | Convex `Polygon` or exact nonconvex `PrimitiveUnion` | Empirical finer-grid (`16x`) check only; `has_certified_bound = false`, `hausdorff_norm_bound = NaN` |
| `from_parametric(id, fn, n)` | Arbitrary C++ callable/lambda $\gamma(t) = (x(t), y(t))$ on $[0, 2\pi)$ | Convex `Polygon` or exact nonconvex `PrimitiveUnion` | Empirical finer-grid (`16x`) check only; `has_certified_bound = false`, `hausdorff_norm_bound = NaN` |
| `from_polar_fourier_continuous(id, a0, modes)` | Exact continuous polar series $r(\varphi) = a_0 + \sum_k (a_k\cos k\varphi + b_k\sin k\varphi) > 0$ | Exact `PolarFourier` (CPU continuous RSA end-to-end; never silently polygonized) | `exact_input = true`, zero curve discretization |
| `from_polar_fourier(id, a0, modes, n, target)` | Finite polar series -> user-chosen discrete approximation | `CurveTarget::Polygon` or convex $C^1$ `CurveTarget::ArcSpline` (biarc) | `has_certified_bound = true` (real-arithmetic geometric Hausdorff upper bound) |
| `from_support_fourier(id, h0, modes, n, target)` | Finite support series $h(\theta)$ ($k \ge 2$, $h + h'' > 0$) | Convex `Polygon` or $C^1$ `ArcSpline` | `has_certified_bound = true` |
| `from_curvature_fourier(id, rho0, modes, n, target)` | Finite radius of curvature $\rho(\theta) > 0$ ($k \ge 2$ for closed-curve closure) | Convex `Polygon` or $C^1$ `ArcSpline` | `has_certified_bound = true` |

Complete runnable example: [examples/native_from_function.cpp](examples/native_from_function.cpp).

#### Boundary accuracy

For a callable, `n` fixes the sampling grid. The extra check at `16*n` points estimates the discrepancy and can miss features between samples. The report sets `has_certified_bound = false`. Compare results at increasing `n` when the contour has narrow features.

For a finite Fourier series, the discrete builders use derivative bounds and area normalization to bound the geometric approximation in real arithmetic. A Hausdorff bound describes the boundary. It does not bound the error in the saturation fraction or the sampling variation across boxes.

For a positive polar series, use `from_polar_fourier_continuous` to avoid contour sampling. `exact_input` describes the supplied geometry. Collision decisions still depend on arithmetic precision.

#### Backend capacity limits and exact fan splitting

Query `geom.fits_particles_cpu()`, `geom.fits_atlas_cpu()`, and `geom.fits_voxel_cuda()` before dispatch. No adapter silently reduces vertex count.

| Backend | Representation limit | Notes on high-vertex convex polygons |
|---|---|---|
| CPU `particles` (`spheropolygon_rsa.hpp`) | `MAX_ARCS = 128` compiled Gauss-map segments | A vertex at $\varphi=0$ splits across $\theta=0$, so a 64-gon compiles to 65 arcs (fits) while a 128-gon needs 129 arcs (does not fit). |
| CPU `atlas` (`atlas.hpp`) | `MAX_POLY_VERTS = 64` per piece | `to_atlas_shape` and `split_convex_polygon_to_primitives` fan-split any strictly convex $N$-gon from vertex 0 into $\lceil (N-2)/62 \rceil$ pieces with zero overlap and zero geometry loss (e.g. $N=256 \to 5$ pieces of $64+64+64+64+8 = 264$ total vertices). |
| CPU / CUDA `voxel_strict` (`voxel_strict_kernels.cuh`) | `MAX_ARCS = 64` (Mode A `ArcSpline`), or `MAX_PRIMS = 160`, `MAX_SINGLE_POLY_VERTS = 64`, `MAX_POLY_VERTS_TOTAL = 256` (Mode B `PrimitiveUnion`) | Exact fan splitting fits convex polygons up to **$N = 248$** (4 pieces, $254 \le 256$ total vertices). **$N = 256$** requires $264 > 256$ total vertices and is explicitly rejected by `to_voxel_shape2d` and `to_shape_json(..., JsonTarget::VoxelStrict)`. For convex curves, check the error report and the compiled segment count. |

#### Decomposition and rotational symmetry

A simple nonconvex polygon is split into convex pieces. The input library compares a decomposition from a visible interior point, where available, with ear clipping followed by convex merging. The pieces preserve the contour. Changing the decomposition can change which cells are eliminated early and thus the trajectory generated by a fixed seed.

The compiled polygon and union adapters can reduce the orientation range when the stored geometry has exact half-turn or quarter-turn symmetry. For a centered disk the orientation is redundant. A noncircular ellipse has period $\pi$. For a continuous polar Fourier curve the harmonic orders determine the period. A manual `theta_period` in a native solver must match a supported symmetry of the input. The Python interface accepts the full turn and normalizes shapes to unit area.

#### Continuous polar Fourier curves

For $r(\varphi)>0$, supply `a0` and triples `[k, a_k, b_k]`. This particle has eightfold symmetry.

```json
{"kind":"polar_fourier","a0":1.0,"modes":[[8,0.06,0.0]]}
```

Use [the C++ example](examples/fourier_collision_demo.cpp) or save the JSON as `curve.json` and run `python3 rsa.py --shape curve.json`. The CPU solver checks positivity, tests overlap and eliminates blocked cells directly on the continuous curve. A trial whose status cannot be resolved stops the box with `undecided_geometry`. CUDA and Atlas require an explicit approximation for this shape.

#### Atlas Stage 2 strategies and fallback

After the initial uniform proposals, [Atlas](engines/atlas/atlas.hpp) samples the surviving cells. Choose a strategy with `--strategy` in the CLI or `task.voxel_strategy` in C++.

| Strategy | C++ enum (`nonconvex_rsa::VoxelStrategy`) | Behavior and intended use |
|---|---|---|
| `standard` (default) | `VoxelStrategy::Standard` | Uniform sampling over active cells. Also used when the requested strategy is unavailable. |
| `global` | `VoxelStrategy::GlobalClock` | A single exponential clock with additional tests for blocked cells. |
| `indexed` | `VoxelStrategy::IndexedClock` | Adds a spatial index for revisiting cells near each accepted particle. |
| `single_owner` | `VoxelStrategy::SingleOwnerClock` | Disables the mixed two-owner corner test. |

- **Certified domain preconditions:** `grid.use_grid`, `grid.nc >= 4`, `!sh.extreme_scale`, `sh.theta_period == 2*pi`, `max_voxel_levels >= 0`, `init_voxel_nt <= 8192`, and $10^{-6} \le r_{\max} \le 10^6$.
- **Automatic fallback and reporting:** Whenever a global-clock strategy is requested outside this certified domain, Atlas automatically executes `standard` without modifying geometry or throwing, and records `requested_voxel_strategy`, `actual_voxel_strategy`, `voxel_strategy_fallback`, and `voxel_strategy_fallback_reason` (e.g. `no_spatial_grid`, `grid_nc_lt_4`, `extreme_scale`, `folded_theta_period`, `negative_max_voxel_levels`, `init_nt_gt_8192`, `r_max_out_of_range`) in `SimResult` and batch JSON. If `voxel_finish == false`, `actual_voxel_strategy` is `"none"`.
- **Native invocation:** Set `task.voxel_strategy = nonconvex_rsa::VoxelStrategy::GlobalClock;` in C++ (with `run_single_task` or `rsa_input::run_atlas_task`), set `"voxel_strategy": "global"` in batch JSON (top-level or per-task), or pass `--strategy global` to `./build/atlas run-batch`.
- **Seeds and trajectories.** Global-clock sampling skips proposals inside regions known to be blocked. It preserves the conditional uniform distribution of accepted poses but changes which random draws are consumed. To reproduce a trajectory, fix the strategy as well as the seed.

#### JSON export and cross-entry parity

`rsa_input::to_shape_json(geom, target)` and `rsa_input::to_batch_json(geom, target, L, seeds, ...)` serialize the exact raw coordinates (`normalize = false`, `emit_verified_theta_period = false` by default) — and `"kind": "polar_fourier"` for continuous Fourier curves — so that direct core calls, C++ input adapters, CLI batch JSON runs, and `rsa.py` pass identical geometry into the same backend and yield identical trajectories for the same seed.

## Verification

Run from the repository root. The default suite needs the CPU build dependencies, GMP and MPFR development headers. On Ubuntu 24.04 install `build-essential libboost-dev libgmp-dev libmpfr-dev python3`.

```sh
make -j3 check
```

The default suite includes `disk-rf-check`, `general-rf-check`, `law-audit-check`, `smoke`, `reference-check`, `global-clock-check`, `continuous-check`, `fourier-check` and `voxel-check`. It also checks that edits to internal headers invalidate the right executables. Run `make smoke` for the examples and public interfaces alone.

| Additional checks | Requirements |
|---|---|
| `make check-backends` runs the aperture, chirality, barrier, polygon, host voxel and local-window solvers, including host emulation of CUDA paths | CMake, Boost.JSON, FLINT 3, NumPy, pytest, Shapely |
| `make check-arb` independently checks the geometry fixtures and interval arithmetic | Python 3.10+, NumPy, python-flint 0.9.0 |
| `make check-gpu GPUS=1` runs device tests, stream replay and independent certificate checks | NVIDIA hardware, CUDA with C++20 support, FLINT 3 |
| `make benchmark` runs the [fixed-stream and complete-box comparisons](benchmarks/README.md) | Linux, GNU time |

The device tests compare certificate bytes across one and four CUDA streams. In the separate CPU and GPU comparison the host uses upward rounding for interval proposals and the device uses nearest rounding. The fixed disk and square fixtures check the rounding bounds on each pose, matching counts and arrival times, and independent verification of both certificates.

To use a local FLINT installation, set `FLINT_PREFIX` to the directory containing `include` and `lib`. For a device comparison, set `GPUS` to the number of available cards. GitHub Actions builds the CUDA binaries on pull requests. Running the device job requires a manual dispatch from main on a CUDA runner.

## Compatibility

Use the documented Python arguments, CLI options and public C++ headers. When reading JSON, look up fields by name and allow additional fields. Build C++ applications from a complete checkout together with the headers they use.

For reproducible results, record the source commit (`git rev-parse HEAD`), input geometry, box size, seeds, backend and compiler settings. Floating-point decisions near contact can depend on the machine.

---

## Native tools

The binaries also run without Python. Build the CPU programs with `make`. A program in any language can write a JSON batch and read a JSON result. This minimal input runs one ellipse in a periodic square.

```json
{
  "shapes": [{"id": "e", "kind": "ellipse", "ar": 1.85}],
  "tasks": [
    {"shape_id": "e", "label": "sample", "L": 16, "seed": 42,
     "tau_prefill": 32, "voxel_finish": true, "verify_overlap": true,
     "dump_poses": true, "tau_milestones": [1, 5, 10]}
  ]
}
```

Save as `input.json` and run `./build/particles run-batch input.json output.json --workers 1`. Add entries to `tasks` to run further boxes. Each entry in `runs` contains `final_accepted`, `final_coverage`, `endpoint_status`, `surviving_voxels` and `overlap_pairs`. Requested coordinates appear in `poses` and the time series in `tau_curve`. The [Atlas input](examples/union.json) uses the same task layout with a list of primitives per particle.

`make demo` runs the CPU JSON examples from [examples](examples). `make cuda` builds the [CUDA tools](engines/cuda) and `make native` builds the [polygon kernels](engines/native_cuda). Both default to the visible architecture. For cross-compilation use `ARCH` with a target recognized by your [CUDA compiler](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch).

| Task | Command or input |
|---|---|
| Direct C++ core, lambda & Fourier demos | `make native-examples` |
| Native C++ parity & validation suite | `make native-check` |
| Standalone naive serial pure RSA oracle | `make reference-check` |
| Atlas global-clock verification & cold certifier | `make global-clock-check` |
| Full-box continuous Fourier RSA acceptance suite | `make continuous-check` |
| Continuous Fourier 256-bit MPFR pair/voxel suite | `make fourier-check` |
| Host strict-voxel parity & GMP/MPFR test | `make voxel-check` |
| Adaptive sampling, geometry and clock tests | `make disk-rf-check general-rf-check law-audit-check` |
| Mixed CPU batch | `./build/particles run-batch examples/particles.json build/particles.json --workers 4` |
| Adaptive CPU batch | `make build/general_rf && ./build/general_rf run-batch examples/particles.json build/general_rf.json --workers 4` |
| Atlas particle batches (standard default / opt-in global clock) | `./build/atlas run-batch examples/union.json build/union.json --workers 2 [--strategy global]` |
| Periodic overlap query | `./build/atlas verify-poses engines/atlas/periodic.json build/periodic.json` |
| Pure and mirror mixtures | `make chirality` with Boost.JSON |
| Polygon insertion | `make barrier` with CMake, GMP and MPFR |
| Multi-device voxel simulation | `engines/cuda/bin/voxel_strict --shape disk --L 16 --seeds 4 --out-dir build/disks` |

The native CUDA voxel solver schedules streams and independent boxes automatically. Use `--streams-per-gpu` (1–16) to set the stream count and `--wave-batch` (2–64) to group boxes per stream when supported. A batch size of 1 disables grouping and 0 restores automatic selection. Use `--no-fsync` only for temporary output. Exit status 2 indicates an incomplete batch. The Python interface reports incomplete boxes and withholds the saturation mean.

---

## Python interface

The Python entry point uses only the standard library and builds the selected C++ solver on first use. On Debian or Ubuntu install `python3`, `build-essential` and `libboost-dev`. Adaptive sampling also requires `libgmp-dev` and `libmpfr-dev`.

```sh
python3 rsa.py --shape disk
python3 rsa.py --shape disk --backend rf --boxes 8 --seed 21
python3 rsa.py --shape ellipse --aspect 1.85 --boxes 8 --seed 21
python3 rsa.py --shape geometry/dimer.json --poses --times 1 5 10 -o run.json
python3 rsa.py --shape geometry/arrow.json --backend rf --L 12 --boxes 4 --seed 42 --times 1 10
python3 rsa.py --shape vc8 --backend cuda
```

### Automatic selection

`solve()` and `rsa.py` default to `backend="auto"`. The result's `backend` field records the selected CPU sampler. The choice is made once per batch before any proposal. It is independent of the seed, observed coverage, requested time points and stopping outcome. No box is raced against another solver or retried to replace an incomplete run.

| Unit-area geometry | CPU choice with GMP and MPFR available |
|---|---|
| Disk, one-disk hull or ellipse with aspect ratio exactly 1 | `rf` |
| Other ellipse | `rf` at $L \ge 20$, otherwise `cpu` |
| Convex circular-arc spline | `rf` at $L \ge 32$, otherwise `cpu` |
| Convex hull of several disks | `cpu` |
| Union consisting only of disks | `rf` for two or more disks, `cpu` for one |
| Polygon, rounded polygon or other union | `rf` at $L \ge 12$, otherwise `cpu` |
| Continuous polar Fourier curve | `rf` |
| C-shaped tube or rectangular frame | `cpu` |

These are performance heuristics based on single-core measurements. The fastest choice can vary with the machine and contour. The solver preserves the input geometry. A clean installation without the optional arithmetic libraries uses `cpu`. A specific Atlas strategy requires the standard CPU engine. An explicit active-cell limit requires `rf` and is never silently dropped. CUDA is opt-in.

For reproducibility, set `backend="cpu"` or `backend="rf"` explicitly and record the source commit, strategy and seed. The native C++ and batch entry points keep their own algorithms. Selecting a different sampler can change the trajectory for the same seed.

### Coverage curves

`times` selects observations without changing the prefill, spatial random stream or stopping rule. The returned `time_basis` identifies the clock.

- `proposal_density` applies to standard CPU particle runs, including Fourier curves. At $t$ the observation follows $\mathrm{round}(tL^2)$ original proposals. The voxel stage reconstructs the number of skipped proposals using a separate random stream.
- `poisson_time` applies to [adaptive CPU sampling](docs/adaptive.md), Atlas unions and aperture shapes. Proposals arrive at rate $L^2$ per unit time.

For a common time basis across shapes, specify `backend="rf"` where supported. A completed box retains its saturated coverage at later times. An incomplete box reports only observations supported by its simulated history.

CUDA needs a compatible NVIDIA toolkit, a C++20 host compiler and the GMP and MPFR development libraries. To use several GPUs, pass `--gpus N` with `--backend cuda`. For an explicit compilation target, set the `ARCH` environment variable before the first build.

In Python, call `solve` from the checkout or add the checkout to your Python path.

```python
from rsa import solve

r = solve("geometry/arrow.json", L=12, boxes=1, seed=42, poses=True, times=[1, 10])
print(r["backend"], r["time_basis"], r["runs"][0]["accepted"])
print(r["runs"][0]["poses"][0])  # x, y, angle in radians
print(r["runs"][0]["curve"])     # time, coverage
```

| Command line | Python argument | Meaning and default |
|---|---|---|
| `--shape` | `shape` | `disk` (default), `square`, `ellipse`, `vc8`, or a path to one particle JSON. Python also accepts a dictionary. |
| `--aspect` | `aspect` | Major to minor axis ratio of the ellipse preset, default 1.85. |
| `--L` | `L` | Side of the periodic square, default 16. Each particle is scaled to unit area. |
| `--boxes` | `boxes` | Number of independent runs, default 4. |
| `--seed` | `seed` | First seed, default 1. Subsequent boxes increment the seed by one. |
| `--backend` | `backend` | `auto` (default), `cpu`, `rf` (adaptive CPU sampling), or `cuda`. |
| `--jobs` | `jobs` | CPU concurrency, up to 4 boxes. |
| `--gpus` | `gpus` | Number of visible GPUs to use, default 1 (`backend='cuda'` only). |
| `--strategy` | `strategy` | Atlas Stage 2 voxel strategy: `standard` (default), `global`, `indexed`, or `single_owner`. Non-standard strategies select CPU Atlas in `auto` and require a `union` shape. |
| `--max-active-cells` | `max_active_cells` | Active-cell cap for non-disk shapes. In `auto` this selects `rf`. Raises `ValueError` on `cpu`, `cuda`, or centered disks. |
| `--poses` | `poses=True` | Include the accepted poses in each box (`cpu` and `rf`). |
| `--times 1 5 10` | `times=[1, 5, 10]` | Sample coverage at the given values of the reported `time_basis`. |
| `-o run.json` | — | Save the full report in a new file and print a summary. By default the full JSON goes to standard output. |

## Shape definitions

The CPU column covers both `cpu` and `rf` for the shapes below, except for the C-shaped tube and rectangular frame, which require `cpu`.

Supply one object, or a single-shape wrapper such as [vc8.json](geometry/vc8.json). Position and orientation are sampled uniformly. Use a box large enough that periodic images are unambiguous. All lengths in the output refer to the normalized particle.

| Shape | Fields | Backend |
|---|---|---|
| Disk | `{"kind":"disk"}` | CPU, CUDA |
| Ellipse | `{"kind":"ellipse","ar":1.85}` | CPU |
| Convex polygon | `kind: polygon` and `vertices` in strictly counterclockwise order. See [triangle](geometry/triangle.json). | CPU, CUDA |
| Rounded convex polygon | `kind: spheropolygon`, `vertices` and `radius` | CPU, CUDA |
| Convex hull of disks | `kind: disk_hull` with `disks` listing `[cx, cy, radius]` | CPU, CUDA |
| Convex circular-arc boundary | `kind: arc_spline`, `arcs` listing `[cx, cy, radius, start, end]` with ordered normal angles in radians. See [VC8](geometry/vc8.json). | CPU, CUDA |
| Continuous polar Fourier | `{"kind":"polar_fourier","a0":1.0,"modes":[[8,0.06,0.0]],"normalize_area":true}` (`modes` lists `[k, cos_coeff, sin_coeff]`, $r(\varphi) > 0$) | CPU |
| Compound particle | `kind: union` and `primitives`. See [arrow](geometry/arrow.json). | CPU, CUDA |
| C-shaped circular tube | `{"kind":"continuous_c_arc","rho":3.5,"q":1.005}`. Here rho is the centerline radius divided by tube radius and q is gap divided by thickness. | CPU |
| Rectangular C frame | `{"kind":"square_c_frame","w":1.005}` | CPU |

For a union, each primitive is a disk (`x,y,r`), capsule (`x0,y0,x1,y1,r`) or convex polygon (`kind: poly`, `vertices`, optional rounding `r`). Use a convex decomposition for a concave outline. The vertices of a piece must be distinct, ordered counterclockwise and omit the repeated endpoint. Shape Studio users should export **shape.json**. The editable **recipe.json** stores design layers. Curves represented by polygons are solved for the exported geometry.

## Reproducing an incomplete batch

```sh
python3 rsa.py --backend rf --shape square --L 32 --seed 1221 --boxes 1 --max-active-cells 10000
```

This deliberately small cell budget exercises the resource limit. The command returns exit code 2. Inspect `runs[0].status`, `remaining_cells` and `fallback_reason`. When any box is incomplete both batch statistics are null. Keep the same seeds when changing the budget. For normal use, omit the limit.

## Reading the output

For `python3 rsa.py --shape disk --boxes 1` with adaptive sampling available, one example result is

```json
{
  "shape": "disk",
  "backend": "rf",
  "L": 16,
  "boxes": 1,
  "complete": true,
  "mean_coverage": 0.5390625,
  "standard_error": null,
  "runs": [
    {"seed": 1, "accepted": 138, "coverage": 0.5390625,
     "status": "exact_arc_saturated", "remaining_cells": 0,
     "engine_path": "disk_exact_arc", "complete": true}
  ]
}
```

- `coverage` is the accepted area divided by the box area. For unit area it is `accepted / L²`.
- When all boxes finish, `mean_coverage` is their mean and `standard_error` is the sample standard deviation divided by the square root of the box count. The standard error is null for a single box. If any box is incomplete, both statistics are null.
- `voxel_eliminated_fp64`, `exact_arc_saturated`, and `exact_envelope_saturated` mean no unresolved placement cells remain under the selected CPU solver. `STRICT_SATURATED` (from `voxel_strict --strict-cert`) additionally certifies the full partition with exact interval + GMP/MPFR arithmetic. If any box is incomplete or triggers a fallback (`envelope_incomplete`, `voxel_incomplete`, `undecided_geometry`, etc.), `complete` is false, both aggregate estimates are null and the CLI exits with code 2. Per-box results remain available.
- `unresolved_event_time` indicates that the clock could not advance to a finite later time. The returned coverage is partial.
- `poses` lists `[x, y, angle]` in acceptance order. `curve` lists `[time, coverage]` using the selected clock. Angles are in radians.
- For CPU Atlas runs, each box also reports `requested_strategy`, `actual_strategy`, `strategy_fallback`, and (when a fallback occurred) `strategy_fallback_reason` (or `requested_voxel_strategy` / `actual_voxel_strategy` / `voxel_strategy_fallback` / `voxel_strategy_fallback_reason` in native Atlas JSON).
- A seed identifies a run for a fixed engine and sampling protocol. Different backends or Stage 2 strategies may generate different trajectories from the same underlying pure-RSA distribution.
