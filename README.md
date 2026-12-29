# Planar RSA

Random sequential adsorption of rigid particles in two dimensions. The C++ and CUDA solvers place particles in a periodic square and report the number accepted, the covered area fraction, and the stopping condition. The CPU solver can also return the accepted poses in order and a coverage curve.

[Input and output guide](USAGE.md) · [Benchmarks](benchmarks/README.md) · [C++ examples](examples) · [Physics note](docs/planar-rsa.pdf) · [Shape Studio](#shape-studio)

![A concave particle, the first 20 accepted particles and the final packing in a periodic square](examples/adsorption.svg)

One realization of the [arrow](geometry/arrow.json) in a square of side 12, using `--backend cpu --seed 42`. Each particle has unit area. The final configuration contains 73 particles and covers 73/144 of the square.

## Run the example

On Linux, install a C++20 compiler with OpenMP, GNU Make, Boost headers and Python 3.9 or later. The Python interface uses the standard library and compiles the selected solver on first use. Install the GMP and MPFR development packages to enable all CPU algorithms.

```sh
git clone https://github.com/jhe18568/planar-rsa.git
cd planar-rsa
python3 rsa.py --shape disk --L 32 --boxes 8
python3 rsa.py --shape geometry/arrow.json --backend cpu --L 12 --boxes 1 --seed 42 --poses -o arrow-run.json
```

For independent boxes, pass a shape directly to Python. Here the vertices of a convex polygon are listed counterclockwise.

```python
from rsa import solve

triangle = {"kind": "polygon", "vertices": [[0, 0], [2, 0], [0.6, 1]]}
result = solve(triangle, L=20, boxes=8, seed=42)
if result["complete"]:
    print(result["backend"], result["mean_coverage"], result["standard_error"])
else:
    print([box["status"] for box in result["runs"]])
```

The standard error measures variation across finite boxes. To study finite-size effects, repeat the calculation at different box lengths.

## Choosing a sampler

Python and the command line default to `auto`. The solver uses the particle geometry and box size to choose a CPU algorithm before the first proposal. Disks use circular-arc clipping when GMP and MPFR are available. For rotating shapes, the adaptive sampler can eliminate a region of positions and angles blocked by several particles together. Small boxes and some convex shapes can run faster with standard sampling.

```python
from rsa import solve

result = solve("square", L=32, boxes=4, seed=42, times=[1, 10])
print(result["backend"], result["time_basis"], result["mean_coverage"])
```

The result records the chosen sampler. To reproduce a trajectory, fix the seed and specify `backend="cpu"` or `backend="rf"`. Request CUDA explicitly with `backend="cuda"`. See the [selection rules and clocks](USAGE.md#automatic-selection) and [sampling law](docs/adaptive.md).

## Use the solvers directly

Write a [batch file](examples/particles.json) from any language or include the C++ headers in your own program.

```sh
make build/particles
./build/particles run-batch examples/particles.json build/output.json --workers 4
```

| Particle geometry | Entry point |
|---|---|
| Disks, ellipses, rounded convex polygons, disk hulls and circular arcs | [Convex solver](engines/particles/spheropolygon_rsa.hpp) · [C++ example](examples/native_direct_core.cpp) |
| Finite unions of disks, capsules and convex pieces, including concave and disconnected particles | [Atlas solver](engines/atlas/atlas.hpp) · [Compound inputs](examples/union.json) |
| Positive polar Fourier series evaluated as continuous curves | [Fourier collision tests](include/rsa_fourier_collision.hpp) · [C++ example](examples/fourier_collision_demo.cpp) |
| Sampled contours and parametric curves | [Geometry builders](include/rsa_input.hpp) · [C++ example](examples/native_from_function.cpp) |
| GPU-supported circular arcs and unions of convex pieces | [CUDA solver](engines/cuda/voxel) · [Input limits](USAGE.md#backend-capacity-limits-and-exact-fan-splitting) |

For example, the CPU solver accepts $r(\\varphi)=1+0.06\\cos(8\\varphi)$ directly. The mode triplet contains the harmonic order, cosine coefficient and sine coefficient. The solver normalizes the particle to unit area.

```python
from rsa import solve

particle = {"kind": "polar_fourier", "a0": 1.0, "modes": [[8, 0.06, 0.0]]}
result = solve(particle, L=10, boxes=4, seed=42)
print(result["complete"], result["mean_coverage"])
```

For CUDA, install a compatible NVIDIA toolkit and the GMP and MPFR development libraries. The solver batches independent boxes automatically on each GPU. See [GPU timings by batch size](benchmarks/README.md#tesla-v100-sxm2-32-gb-per-device).

```sh
python3 rsa.py --shape vc8 --backend cuda --gpus 1 --boxes 8
```

See the [programming guide](USAGE.md) for shape definitions, build options, precision limits and [output fields](USAGE.md#reading-the-output).

## How the method works

Each proposal draws a position and orientation uniformly. A particle stays at its proposed pose if its interior avoids all accepted particles. Accepted particles never move.

Let $F$ be the set of allowed poses and let $B(q)$ contain all poses that overlap a particle at $q$. The next accepted pose is uniform on $F$. Its acceptance updates the available region by

$$
F \\longleftarrow F \\setminus B(q).
$$

The solver subdivides position and orientation space into cells. It can skip a cell once it establishes that every pose in that cell is blocked. It samples the surviving cells in proportion to their volume and checks each proposed pose against nearby particles. This preserves the conditional distribution of accepted poses.

For CPU runs, the final overlap check builds a spatial index from the accepted poses. It checks pairs close enough to touch, including neighbors across periodic boundaries.

Run [`make check`](USAGE.md#verification) to verify the interfaces, geometry and event clocks and to replay individual decisions against the [serial reference](tests/reference/README.md). See the [benchmark instructions](benchmarks/README.md) to reproduce the measurements.

The method builds on [Zhang and Torquato (2013)](https://doi.org/10.1103/PhysRevE.88.053312), [Zhang (2018)](https://doi.org/10.1103/PhysRevE.97.043311) and [Cieśla, Kubala and Zhang (2019)](https://doi.org/10.1103/PhysRevE.100.062901).

## Shape Studio

[Download the offline editor](https://github.com/jhe18568/planar-rsa/releases/latest/download/Planar-RSA-Studio.html) · [Download its source](https://github.com/jhe18568/planar-rsa/releases/latest/download/Planar-RSA-Studio-source.zip)

Open the HTML file in a desktop browser to draw a particle and run one box. **Save shape** exports the geometry for `python3 rsa.py --shape particle.shape.json`.

## Citation and license

[Software citation](CITATION.cff) · [Saturation and shape effects](docs/planar-rsa.pdf) · [LaTeX source](docs/planar-rsa.tex) · [Research preprint](https://doi.org/10.5281/zenodo.25323427) · [Proofs](https://github.com/jhe18568/rsa-local-decisions)

Released under the [Apache License 2.0](LICENSE).
