# Planar RSA benchmarks

These measurements cover two different calculations. A fixed sequence of proposals tests individual acceptance decisions. Complete periodic boxes measure the cost of reaching the solver's stopping condition.

## Adaptive CPU sampling

The standard and adaptive CPU paths below use the same particle definitions and periodic box sizes. A seed fixes a trajectory within a sampling method. Different methods can use the same random words for different operations. The benchmark checks every box for completion and overlaps, compares the counts across repeats of each method, and checks that enabling the Poisson clock leaves adaptive counts unchanged.

The table reports milliseconds per box on an AMD Ryzen 9 9950X. Each invocation runs 16 independent boxes with seeds 1200–1215 on one logical CPU. Two runs of three passes each rotate the order of the three methods. The same seeds are reused for timing. The entries are medians of all six batch times divided by 16. Peak resident memory is the maximum across passes. Timing includes process startup, simulation, overlap checks and JSON output. Compilation and separate saturation audits are outside the timer. The host was shared, so small timing differences may reflect load.

| Particle | L | Standard (ms) | Adaptive (ms) | Adaptive with clock (ms) | Standard / adaptive | Peak MiB (standard / adaptive) |
|---|---:|---:|---:|---:|---:|---:|
| Disk | 256 | 575.60 | 27.93 | 46.13 | 20.61× | 7.04 / 13.07 |
| Square | 32 | 213.97 | 126.97 | 119.13 | 1.69× | 12.96 / 11.13 |
| Ellipse (1.85) | 32 | 81.48 | 64.73 | 75.87 | 1.26× | 5.91 / 12.98 |
| VC8 | 32 | 200.47 | 182.14 | 170.17 | 1.10× | 5.78 / 12.96 |
| Concave arrow | 32 | 231.26 | 107.02 | 136.37 | 2.16× | 7.97 / 13.71 |
| Threefold Fourier curve | 12 | 461.81 | 341.74 | 333.40 | 1.35× | 5.25 / 6.50 |

The Fourier case uses $r(\varphi)=1+0.18\cos(3\varphi)$, normalized to unit area. The [first run](results/adaptive-9950x.json) and the [repeat](results/adaptive-9950x-repeat.json) include per-seed counts, timings, compiler details, the source commit and binary hashes. To reproduce the measurements from a clean checkout, install the [build prerequisites](../USAGE.md#verification) and GNU time, then run

```sh
make -j3 build/particles build/atlas build/general_rf
python3 benchmarks/run.py --adaptive --boxes 16 --output build/adaptive.json
python3 benchmarks/compare.py benchmarks/results/adaptive-9950x.json build/adaptive.json
```

Use `--quick` for a small smoke test. For the same CPU placement as the two reports on this machine, prefix the measurement command with `taskset -c 4` or `taskset -c 14`. Choose an available logical CPU on other systems.

## Standard complete boxes

Each particle has unit area. Each batch starts with empty boxes and uses consecutive seeds beginning at 1200. The geometries are the unit-area disk, the [concave arrow](../geometry/arrow.json) and the [VC8 arc spline](../geometry/vc8.json). Times are medians of three separate runs of each batch. The wall time includes process startup, input, simulation, overlap checks and output. Builds and the Python driver are outside the timer.

All runs in the standard CPU and CUDA tables require zero overlapping pairs, zero remaining cells and an endpoint of `voxel_eliminated_fp64`. The separate `--strict-cert` tests check finite-box saturation certificates. Worker and device comparisons require identical accepted counts for each seed within a backend. The CPU and CUDA implementations can use different proposal sequences.

### AMD Ryzen 9 9950X

The CPU driver processes independent boxes concurrently. The disk and VC8 use `particles`. The arrow uses `atlas`. Each row covers 128 boxes. RSS is the largest resident memory recorded by GNU time for a four-worker run.

| Particle | Box side | 1 worker (s) | 2 workers (s) | 4 workers (s) | Speedup, 1 to 4 | RSS (MiB) | Mean coverage ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disk | 16 | 0.116 | 0.060 | 0.032 | 3.59× | 6.0 | 0.54660 ± 0.00098 |
| Disk | 32 | 0.377 | 0.195 | 0.101 | 3.73× | 5.5 | 0.54718 ± 0.00050 |
| Arrow | 16 | 3.714 | 1.892 | 1.210 | 3.07× | 9.0 | 0.51556 ± 0.00086 |
| Arrow | 32 | 20.450 | 9.806 | 5.834 | 3.51× | 16.6 | 0.51480 ± 0.00045 |
| VC8 | 16 | 4.012 | 1.998 | 1.090 | 3.68× | 6.2 | 0.60269 ± 0.00081 |
| VC8 | 32 | 20.564 | 10.691 | 5.400 | 3.81× | 8.9 | 0.60174 ± 0.00047 |

Coverage is the fraction of a finite periodic box occupied by particles. The standard error (SE) is the sample standard deviation across 128 boxes divided by the square root of 128. Repeating a batch with the same seeds does not increase the sample size.

[CPU measurements, compiler and counts by seed](results/ryzen-9950x.json)

### Tesla V100-SXM2, 32 GB per device

One Xeon Platinum 8163 host ran both configurations with one stream and four host threads per device. Each box stays on one card. The total number of boxes stays fixed when moving from one to eight cards. All eight cards completed work in every multi-GPU run. The final row repeats the disk calculation at a larger batch size.

| Particle | Box side | Boxes | 1 GPU (s) | 8 GPUs (s) | Speedup, 1 to 8 | Peak per GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Disk | 16 | 128 | 1.543 | 3.156 | 0.49× | 824 |
| Disk | 32 | 128 | 2.604 | 3.251 | 0.80× | 830 |
| Arrow | 16 | 128 | 18.615 | 5.256 | 3.54× | 830 |
| Arrow | 32 | 128 | 30.374 | 6.867 | 4.42× | 830 |
| VC8 | 16 | 128 | 138.189 | 23.888 | 5.78× | 830 |
| VC8 | 32 | 128 | 210.201 | 32.161 | 6.54× | 830 |
| Disk | 32 | 2,048 | 28.486 | 6.559 | 4.34× | 830 |

For the disk at side 32, eight GPUs took longer than one for 128 boxes. With 2,048 boxes the same comparison gave 4.34× speedup. Across the three large batches each GPU completed 251–262 boxes. The first 128 counts also match the smaller run. At side 32 the eight-GPU VC8 run was 6.54× faster than the one-GPU run. For all six 128-box cases, the four-worker CPU solver finished sooner than either GPU configuration.

Device memory is the largest reading on any card in the eight-GPU runs, sampled every 200 ms by `nvidia-smi`. It includes the CUDA context and can miss short allocations. The result files also give host RSS, per-device work counts and the solver's internal batch time. Speedup uses the end-to-end wall times, including device initialization.

[128-box measurements](results/v100.json) · [2,048-box measurements](results/v100-large.json)

## Individual decisions

The [serial implementation](../tests/reference/README.md) checks periodic images with independent long-double geometry. The two Atlas paths use the same cell list. For rotating shapes the eager path constructs a template for every proposal. The production search constructs it on demand. Both reuse a single template for disks. Each method reads the same generated poses in order. All 8,704 decisions matched, with no undecided contact.

| Particle | Proposals | Accepted | Serial (ms) | Atlas eager (ms) | Atlas on demand (ms) |
|---|---:|---:|---:|---:|---:|
| Disk | 8192 | 130 | 597.341 | 0.345 | 0.123 |
| Arrow | 512 | 75 | 5889.770 | 0.078 | 0.065 |

These are finite prefixes in boxes of side 16. The clock starts after creating the geometry and proposal sequence, with an empty box each time. Each short Atlas measurement averages 128 replays. The serial reference uses an exhaustive search for validation. Its timing does not estimate the speed of another optimized solver.

## Reproduce

Use a clean checkout, GNU time and the [build dependencies](../USAGE.md#verification). The source revision, compiler and hardware are recorded in each result file. The comparison checks the decision digests and the ordered counts, independently of timings. A discrepancy on a different system is worth investigating even if the means agree.

```sh
make -j3 check
make benchmark
python3 benchmarks/compare.py benchmarks/results/ryzen-9950x.json build/benchmark.json
```

For the GPU tables use a dedicated host with all eight GPUs visible. The reference build used CUDA 12.8 and `sm_70`. A single-card installation can run with `--gpus 1`.

```sh
make -C engines/cuda/voxel gpu ARCH=sm_70
python3 benchmarks/run.py --gpus 8 --boxes 128 --output build/v100.json
python3 benchmarks/run.py --gpus 8 --shape disk --L 32 --boxes 2048 --output build/v100-large.json
python3 benchmarks/compare.py benchmarks/results/v100.json build/v100.json
python3 benchmarks/compare.py benchmarks/results/v100-large.json build/v100-large.json
```

For a short installation check run `make benchmark-check`. To report an independent reproduction or a research application, [share the revision, commands and results](https://github.com/jhe18568/planar-rsa/issues/new?template=reproduction.yml).
