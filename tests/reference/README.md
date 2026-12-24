# Naive Serial Reference RSA Oracle (`tests/reference/`)

Minimal, zero-pruning, single-threaded pure RSA reference oracle used as an independent acceptance baseline for planar RSA solvers and optimizations.

## Semantics and boundaries

- **Pure RSA process:** Fixed geometry in a 2D periodic square $[0, L)^2$, starting from an empty box, processing uniform independent $(x, y, \theta)$ proposals strictly in arrival order with irreversible adsorption.
- **Zero pruning, zero skipping:** Every proposal is tested sequentially in original order against **all** previously accepted particles and **all** required periodic images $(s_x, s_y) \in [-\mathrm{lim}, \mathrm{lim}]^2$ (including self-images when $L \le 2 r_{\max}$). Every rejection is counted honestly. There is no voxel elimination, no spatial cell-list pruning, no speculative parallelism, and no rejection skipping.
- **Finite prefixes never claim saturation:** After a finite proposal tape finishes, the oracle always reports `"saturated": false` and `"stop_reason": "finite_prefix_stop"`.
- **Explicit proposal tapes and timestamp preservation:** Proposals are read from an explicit TSV/CSV tape (`idx [timestamp] x y theta`) so verification is completely decoupled from RNG implementations. When timestamps are present, both the decision log and accepted pose stream preserve original timestamps and proposal indices verbatim.
- **Honest `UNDECIDED` handling:** Pairwise collision checks run in `long double` (80-bit extended precision on x86-64) and return a 3-valued verdict (`DISJOINT`, `OVERLAP`, `UNDECIDED`). Whenever clearance lies inside $[-\varepsilon_{\text{guard}}, +\varepsilon_{\text{guard}}]$ (default `1e-11`), the oracle never guesses; by default it stops immediately and reports `UNDECIDED`.

## Independent geometry coverage

| Geometry class | Examples | Collision implementation | Independence status |
| --- | --- | --- | --- |
| Disk (`disk`) | Unit-area disk | `long double` Euclidean center distance | Independent oracle (`independent_exact_ld`) |
| Union of disks (`disk_union`) | `dimer` | All primitive-pair Euclidean distances | Independent oracle (`independent_exact_ld`) |
| Union of capsules (`capsule_union`) | `c_ring16` (nonconvex) | `long double` segment intersection + 4 endpoint-to-segment distances | Independent oracle (`independent_exact_ld`) |
| Union of convex polygons (`poly_union`) | `arrow`, `f4` (nonconvex) | `long double` point-in-polygon + edge-edge intersection + Sutherland–Hodgman interior witness + brute-force vertex-to-edge distance (does not share SAT/GJK/rotating-calipers code) | Independent oracle (`independent_exact_ld`) |
| Curved arc splines / ellipses (`vc8`, `ellipse`) | `particles` / `voxel_strict` | Not covered by this standalone `long double` kernel; geometric certification is handled by the dedicated exact/interval suites (`test_fourier_collision`, `verify_arb_rigor.py`, `voxel_strict`) | Outside independent geometry scope |

> **Note on distribution-equivalent sampling schemes:** Optimizations that preserve the exact proposal stream (such as spatial cell lists or order-preserving reductions) are verified proposal-by-proposal with `--diff`. Algorithms that change the sampling schedule by skipping certified-blocked regions (such as Stage 2 active-voxel or global-clock resampling) require a measure-preservation proof and fixed-rain replay equivalence (`tests/global_clock_verify.cpp`), not just mean-coverage comparison.

## Replaying proposals

Run from the repository root.

```sh
make reference-check
./build/naive_serial_rsa --shape arrow --L 16 --gen-tape build/ref_arrow_tape.tsv \
  --n-proposals 2000 --seed 42 --with-timestamps \
  --out-decisions build/ref_arrow_dec.tsv \
  --out-accepted build/ref_arrow_acc.tsv \
  --out-summary build/ref_arrow_sum.json
```

To compare another implementation, feed it the saved proposal tape and write its decisions to `build/cand_arrow_dec.tsv` using the same columns as the reference.

```sh
./build/naive_serial_rsa --diff build/ref_arrow_dec.tsv build/cand_arrow_dec.tsv
```

An exit code of 0 means all decisions and blockers agree. Exit code 2 identifies the first disagreement, including the pose, the proposal index and both verdicts.
