# Serial RSA reference

This single-threaded solver reads proposed poses in arrival order and reports the acceptance decision for each one.

## What the reference checks

The initial box is empty. For each proposed position and orientation, the solver checks the accepted particles and their relevant periodic images, including self-images in small boxes. Accepted particles stay fixed. The decision log and accepted poses retain the input indices and timestamps.

Pair tests use `long double`. By default the solver stops and reports `UNDECIDED` when the clearance is within `1e-11` of contact. The `--eps-guard` option sets this threshold. Replaying a finite proposal sequence reports `saturated: false` and `stop_reason: finite_prefix_stop` on normal completion.

## Independent geometry coverage

| Geometry class | Examples | Collision implementation | Independence status |
| --- | --- | --- | --- |
| Disk (`disk`) | Unit-area disk | `long double` Euclidean center distance | Independent oracle (`independent_exact_ld`) |
| Union of disks (`disk_union`) | `dimer` | All primitive-pair Euclidean distances | Independent oracle (`independent_exact_ld`) |
| Union of capsules (`capsule_union`) | `c_ring16` (nonconvex) | `long double` segment intersection + 4 endpoint-to-segment distances | Independent oracle (`independent_exact_ld`) |
| Union of convex polygons (`poly_union`) | `arrow`, `f4` (nonconvex) | `long double` point-in-polygon + edge-edge intersection + Sutherland–Hodgman interior witness + brute-force vertex-to-edge distance (does not share SAT/GJK/rotating-calipers code) | Independent oracle (`independent_exact_ld`) |
| Curved arc splines / ellipses (`vc8`, `ellipse`) | `particles` / `voxel_strict` | Not covered by this standalone `long double` kernel; geometric certification is handled by the dedicated exact/interval suites (`test_fourier_collision`, `verify_arb_rigor.py`, `voxel_strict`) | Outside independent geometry scope |

Use `--diff` for two implementations processing the same sequence of proposals. For algorithms that sample only the surviving cells, see the [clock and sampling tests](../global_clock_verify.cpp).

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

Exit code 0 means the proposal indices and decisions agree in order and the two files have the same number of records. Exit code 2 indicates a mismatch. The command does not compare blocker identities.
