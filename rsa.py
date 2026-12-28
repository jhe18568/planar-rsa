#!/usr/bin/env python3
"""Planar random sequential adsorption in a periodic, square box."""

import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

API_VERSION = 1
ROOT = Path(__file__).resolve().parent
CUDA = ROOT / "engines" / "cuda" / "voxel"
SQUARE = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _matrix(rows, width, min_rows=1):
    if (not isinstance(rows, list) or len(rows) < min_rows or
            any(not isinstance(r, list) or len(r) != width or
                not all(_number(x) for x in r) for r in rows)):
        raise ValueError(f"expected at least {min_rows} rows of {width} finite numbers")
    return rows


def _convex(vertices, limit=None):
    vs = _matrix(vertices, 2, 3)
    if limit and len(vs) > limit:
        raise ValueError(f"this backend allows at most {limit} vertices per piece")
    # All other vertices must lie to the left of each counterclockwise edge.
    for i, (x, y) in enumerate(vs):
        j = (i + 1) % len(vs)
        dx, dy = vs[j][0] - x, vs[j][1] - y
        if any(dx * (v-y) <= dy * (u-x) for k, (u, v) in enumerate(vs)
               if k != i and k != j):
            raise ValueError("use distinct strictly convex vertices in counterclockwise "
                             "order; represent concave shapes with a union of pieces")


def _geometry(shape, aspect, gpu):
    if aspect is not None and shape != "ellipse":
        raise ValueError("aspect applies to the ellipse preset only")
    if shape == "disk":
        obj = {"kind": "disk"}
    elif shape == "square":
        obj = {"kind": "polygon", "vertices": SQUARE}
    elif shape == "ellipse":
        obj = {"kind": "ellipse", "ar": 1.85 if aspect is None else aspect}
    elif isinstance(shape, dict):
        obj = dict(shape)
    else:
        path = ROOT/"geometry/vc8.json" if shape == "vc8" else Path(shape)
        if not path.is_file():
            raise ValueError("choose disk, square, ellipse, vc8, or a shape JSON file")
        obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and "shapes" in obj:
        if "tasks" in obj or not isinstance(obj["shapes"], list) or len(obj["shapes"]) != 1:
            raise ValueError("supply one shape without batch tasks (see geometry/)")
        obj = obj["shapes"][0]
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object describing one particle")
    obj = dict(obj)
    kind = obj.setdefault("kind", "union" if "primitives" in obj else "")
    if obj.get("schema") == "rsa_shape_recipe/v1":
        raise ValueError("export shape.json from Shape Studio; recipe.json stores editable layers")
    if kind not in ("disk", "ellipse", "polygon", "spheropolygon", "disk_hull",
                    "arc_spline", "polar_fourier", "continuous_c_arc", "square_c_frame", "union"):
        raise ValueError(f"unsupported shape kind {kind!r}")
    obj.setdefault("id", shape if shape in ("disk", "ellipse", "square") else kind)
    if not isinstance(obj["id"], str) or not obj["id"]:
        raise ValueError("shape id must be a nonempty string")
    has_period = "theta_period" in obj
    period = obj.get("theta_period", math.tau)
    if (not _number(period) or period != math.tau
            or obj.get("normalize_area", True) is not True):
        raise ValueError("solve() uses exact full rotations (2*pi) and unit area")
    if not has_period:
        obj.pop("theta_period", None)
    if gpu and kind in ("ellipse", "polar_fourier", "continuous_c_arc", "square_c_frame"):
        raise ValueError(f"{kind} requires the CPU backend")
    engine = "particles"
    if kind == "disk" and not gpu:
        obj.update(kind="disk_hull", disks=[[0, 0, 1]])
    elif kind == "ellipse":
        if not _number(obj.get("ar")) or obj["ar"] < 1:
            raise ValueError("ellipse aspect ratio must be at least one")
    elif kind in ("polygon", "spheropolygon"):
        _convex(obj.get("vertices"), 64 if gpu else None)
        if kind == "spheropolygon" and (not _number(obj.get("radius")) or obj["radius"] < 0):
            raise ValueError("spheropolygon needs a nonnegative radius")
    elif kind == "disk_hull":
        if any(r < 0 for x, y, r in _matrix(obj.get("disks"), 3)):
            raise ValueError("disk radii cannot be negative")
    elif kind == "arc_spline":
        for x, y, r, a, b in _matrix(obj.get("arcs"), 5):
            if r < 0 or b <= a:
                raise ValueError("each arc needs a nonnegative radius and increasing angles")
    elif kind == "polar_fourier":
        a0 = obj.get("a0", obj.get("r0"))
        if not _number(a0) or a0 <= 0:
            raise ValueError("polar_fourier requires a positive finite a0")
        modes = obj.get("modes", [])
        if not isinstance(modes, list):
            raise ValueError("polar_fourier modes must be a list of [k, a_k, b_k]")
        for m in modes:
            if (not isinstance(m, list) or len(m) != 3 or
                    type(m[0]) is not int or m[0] < 1 or
                    not _number(m[1]) or not _number(m[2])):
                raise ValueError("each polar_fourier mode must be [int k >= 1, cos_coeff, sin_coeff]")
    elif kind == "union":
        engine = "atlas"
        if not isinstance(obj.get("primitives"), list) or not obj["primitives"]:
            raise ValueError("provide at least one primitive")
        for p in obj["primitives"]:
            if not isinstance(p, dict):
                raise ValueError("each primitive must be an object")
            part = p.get("kind")
            if part in ("poly", "spheropolygon"):
                _convex(p.get("vertices"), 64)
                keys = []
            elif part == "disk":
                keys = ["x", "y", "r"]
            elif part == "capsule":
                keys = ["x0", "y0", "x1", "y1", "r"]
            else:
                raise ValueError("expected a disk, capsule or convex poly primitive")
            if (not all(_number(p.get(k)) for k in keys) or not _number(p.get("r", 0))
                    or p.get("r", 0) < 0 or (keys and p["r"] == 0)):
                raise ValueError(f"check coordinates and radius of {part} primitive")
    elif kind in ("continuous_c_arc", "square_c_frame"):
        engine = "aperture"
    return obj, engine


def _run(args):
    try:
        proc = subprocess.run([str(a) for a in args], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"could not run {args[0]}. Check build prerequisites.") from exc
    if proc.returncode:
        message = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(message[-2000:] or f"{args[0]} exited with code {proc.returncode}")
    return proc.stdout


def _cpu(shape, engine, L, boxes, seed, jobs, poses, times, strategy, tmp):
    exe = ROOT / "build" / engine
    _run(["make", "-s", f"build/{engine}"])
    spec, out = tmp/"input.json", tmp/"output.json"
    payload = {"shapes": [shape]}
    spec.write_text(json.dumps(payload, allow_nan=False))
    _run([exe, "inspect-shapes", spec, out])
    meta = json.loads(out.read_text())["shapes"][0]
    if not math.isclose(meta["area"], 1, rel_tol=1e-7):
        raise ValueError("geometry was not normalized to unit area")
    if L <= 4 * meta["r_max"]:
        raise ValueError("box too small for nearest-image geometry; increase L")
    payload["tasks"] = [
        dict(label=str(i), shape_id=shape["id"], L=L, seed=i,
             tau_prefill=max([32., *times]),
             tau_milestones=times, dump_poses=poses, verify_overlap=True, voxel_finish=True,
             **({"voxel_strategy": strategy} if engine == "atlas" else {}))
        for i in range(seed, seed+boxes)]
    spec.write_text(json.dumps(payload, allow_nan=False))
    _run([exe, "run-batch", spec, out, "--workers", min(4, boxes, jobs)])
    return json.loads(out.read_text())["results" if engine == "aperture" else "runs"]


def _voxel(exe, shape, L, boxes, seed, gpus, tmp):
    spec = tmp/"particle.json"
    spec.write_text(json.dumps(shape, allow_nan=False))
    args = [exe, "--shape-json", spec, "--L", L, "--seeds", boxes,
            "--seed-base", seed, "--gpus", gpus, "--tau-prefill", 32]
    info = _run(args + ["--inspect"])
    radius = float(info.split("r_max=")[1].split()[0])
    if L <= 4 * radius:
        raise ValueError("box too small for nearest-image geometry; increase L")
    _run(args + ["--out-dir", tmp/"output"])
    return [json.loads(p.read_text()) for p in (tmp/"output/shards").glob("*.json")]


def _summarize(rows, shape_id, L, boxes, seed, backend, poses, times):
    rows.sort(key=lambda r: r["seed"])
    if [r["seed"] for r in rows] != list(range(seed, seed+boxes)):
        raise RuntimeError("missing or duplicate simulation results")
    runs = []
    for row in rows:
        if row["overlap_pairs"] or row["L"] != L:
            raise RuntimeError(f"invalid box for seed {row['seed']}")
        count, coverage = row["final_accepted"], row["final_coverage"]
        if not 0 <= coverage <= 1 or not math.isclose(coverage, count/(L*L), abs_tol=1e-7):
            raise RuntimeError("unexpected coverage for a unit-area particle")
        rec = dict(seed=row["seed"], accepted=count, coverage=coverage,
                   status=row["endpoint_status"], remaining_cells=row["surviving_voxels"])
        if "actual_voxel_strategy" in row:
            rec["requested_strategy"] = row.get("requested_voxel_strategy", "standard")
            rec["actual_strategy"] = row["actual_voxel_strategy"]
            rec["strategy_fallback"] = bool(row.get("voxel_strategy_fallback", False))
            if row.get("voxel_strategy_fallback_reason"):
                rec["strategy_fallback_reason"] = row["voxel_strategy_fallback_reason"]
        if row.get("undecided_trials") or row.get("undecided_pairs"):
            rec["undecided_trials"] = row.get("undecided_trials", 0)
            rec["undecided_pairs"] = row.get("undecided_pairs", 0)
        if poses:
            rec["poses"] = row["poses"]
            if len(rec["poses"]) != count:
                raise RuntimeError("wrong number of particle poses")
        if times:
            rec["curve"] = row["tau_curve"]
        runs.append(rec)
    values = [r["coverage"] for r in runs]
    complete = all(r["status"] in ("voxel_eliminated_fp64", "STRICT_SATURATED")
                   and r["remaining_cells"] == 0
                   and r.get("undecided_trials", 0) == 0
                   and r.get("undecided_pairs", 0) == 0 for r in runs)
    return dict(shape=shape_id, backend=backend, L=L, boxes=boxes, complete=complete,
                mean_coverage=statistics.fmean(values) if complete else None,
                standard_error=statistics.stdev(values)/math.sqrt(boxes)
                if complete and boxes > 1 else None, runs=runs)


STRATEGIES = ("standard", "global", "indexed", "single_owner")


def solve(shape="disk", *, L=16, boxes=4, seed=1, aspect=None, backend="cpu",
          jobs=4, gpus=1, poses=False, times=(), strategy="standard"):
    """Simulate independent unit-area RSA boxes. See USAGE.md for inputs and output fields."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be cpu or cuda")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if not _number(L) or L <= 0:
        raise ValueError("L must be positive and finite")
    if any(type(j) is not int or j < 1 for j in (jobs, boxes, gpus)):
        raise ValueError("boxes, jobs and gpus must be positive integers")
    if type(seed) is not int or seed < 0 or seed + boxes > 2**53:
        raise ValueError("choose nonnegative seeds below 2^53")
    if not isinstance(times, (list, tuple)) or any(not _number(t) or t <= 0 for t in times):
        raise ValueError("times must be positive and finite")
    times = sorted(set(times))
    if backend == "cuda" and (poses or times):
        raise ValueError("use the CPU backend for poses and custom time points")
    if backend == "cuda" and strategy != "standard":
        raise ValueError("voxel strategies other than 'standard' require backend='cpu'")
    if backend == "cpu" and gpus != 1:
        raise ValueError("specify backend='cuda' for multiple GPUs")
    obj, engine = _geometry(shape, aspect, backend == "cuda")
    if strategy != "standard" and engine != "atlas":
        raise ValueError("voxel strategies other than 'standard' apply only to CPU Atlas union shapes")
    with tempfile.TemporaryDirectory(prefix="planar-rsa-") as run:
        if backend == "cpu":
            rows = _cpu(obj, engine, L, boxes, seed, jobs, poses, times, strategy, Path(run))
        else:
            _run(["make", "-s", "-C", CUDA, "voxel_strict_gpu"])
            rows = _voxel(CUDA/"voxel_strict_gpu", obj, L, boxes, seed, gpus, Path(run))
    return _summarize(rows, obj["id"], L, boxes, seed, backend, poses, times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--api-version", action="version", version=str(API_VERSION))
    p.add_argument("--shape", default="disk", help="disk, square, ellipse, vc8 or a JSON file")
    p.add_argument("--aspect", type=float, help="major/minor axis ratio for ellipse")
    p.add_argument("--L", "--box", dest="L", type=float, default=16, help="periodic box side")
    p.add_argument("--boxes", type=int, default=4, help="number of independent boxes")
    p.add_argument("--seed", type=int, default=1, help="first seed")
    p.add_argument("--jobs", type=int, default=4, help="concurrent CPU boxes, up to four")
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--gpus", type=int, default=1, help="number of CUDA devices")
    p.add_argument("--strategy", choices=list(STRATEGIES), default="standard",
                   help="Atlas Stage 2 voxel strategy (standard default; global/indexed/single_owner opt-in for CPU union shapes)")
    p.add_argument("--poses", action="store_true", help="include [x,y,angle] for each accepted particle")
    p.add_argument("--times", type=float, nargs="+", help="return coverage at these proposal densities")
    p.add_argument("-o", "--output", type=Path, help="save the full JSON report to a file")
    a = vars(p.parse_args())
    dest = a.pop("output")
    a["times"] = a["times"] or []
    try:
        if dest and dest.exists():
            raise ValueError(f"output already exists: {dest}")
        result = solve(**a)
        data = json.dumps(result, indent=2, allow_nan=False)
        if dest:
            with dest.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
            print(json.dumps({k:v for k,v in result.items() if k!="runs"}))
        else:
            print(data)
        return 0 if result["complete"] else 2
    except (OSError, ValueError, RuntimeError, KeyError, OverflowError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
