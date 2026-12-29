"""Repeatable fixed-stream and complete-box benchmarks. Run from the project root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rsa

SEED = 1200


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def measured(command, directory):
    # GNU time measures one executable, including its buffers but not this driver.
    rss = directory / "rss"
    start = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-f", "%M", "-o", rss, *map(str, command)],
                          text=True, capture_output=True)
    elapsed = time.perf_counter() - start
    if proc.returncode:
        raise RuntimeError(f"{command[0]} failed: {proc.stderr[-1500:]}")
    return proc.stdout, elapsed, int(rss.read_text())


def replay(directory, method, shape, side, n):
    stdout, _, rss = measured(["build/replay", method, shape, side, n, SEED], directory)
    seconds, decisions = stdout.splitlines()
    if len(decisions) != n or set(decisions) - set("01"):
        raise ValueError("incomplete replay")
    return decisions, float(seconds), rss, None


def measured_gpu(command, directory, workers):
    # Sample device-wide usage on a dedicated machine. The peaks include the
    # driver and CUDA contexts. Short-lived allocations can fall between samples.
    log = directory / "vram.csv"
    with log.open("w") as stream:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
             "--loop-ms=200"], stdout=stream)
        try:
            _, elapsed, rss = measured(command, directory)
        finally:
            monitor.terminate()
            monitor.wait()
    peaks = [0] * workers
    for line in log.read_text().splitlines():
        index, used = map(int, line.split(","))
        if 0 <= index < workers:
            peaks[index] = max(peaks[index], used)
    if not all(peaks):
        raise RuntimeError("no device memory samples, increase the batch size")
    progress = json.loads((directory / "out/progress.json").read_text())
    cards = sorted(progress["gpus"], key=lambda g: g["gpu_id"])
    if ([g["gpu_id"] for g in cards] != list(range(workers))
            or any(g["total_failures"] or g["hardware_errors"] or g["status"] != "active"
                   or not g["total_completed"] for g in cards)):
        raise ValueError("missing, idle or failed device")
    details = dict(boxes_by_device=[g["total_completed"] for g in cards],
                   batch_s=progress["telemetry"]["cluster_wall_ms"] / 1000,
                   sampled_device_mib=peaks)
    return elapsed, rss, details


def boxes(directory, method, shape, side, n, workers):
    gpu = method == "cuda"
    source = "geometry/arrow.json" if shape == "arrow" else shape
    if shape == "threefold":
        source = dict(kind="polar_fourier", id=shape, a0=1.0, modes=[[3, 0.18, 0.0]])
    particle, engine = rsa._geometry(source, None, gpu)
    spec, result = directory / "input.json", directory / "out"
    if gpu:
        spec.write_text(json.dumps(particle))
        command = [rsa.CUDA / "voxel_strict_gpu", "--shape-json", spec, "--L", side,
                   "--seeds", n, "--seed-base", SEED, "--gpus", workers,
                   "--tau-prefill", 32, "--threads", 1, "--no-fsync", "--out-dir", result]
        elapsed, rss, details = measured_gpu(command, directory, workers)
    else:
        tasks = [dict(label=str(i), seed=i, L=side, shape_id=particle["id"],
                      tau_prefill=32, verify_overlap=True, voxel_finish=True)
                 for i in range(SEED, SEED + n)]
        spec.write_text(json.dumps(dict(shapes=[particle], tasks=tasks)))
        if method in ("adaptive", "adaptive-clock"):
            engine = "general_rf"
        command = [f"build/{engine}", "run-batch", spec, result, "--workers", workers]
        if method == "adaptive-clock":
            command.append("--clock")
        _, elapsed, rss = measured(command, directory)
        details = None
    rows = ([json.loads(p.read_text()) for p in (result / "shards").glob("*.json")]
            if gpu else json.loads(result.read_text())["runs"])
    if method in ("adaptive", "adaptive-clock"):
        rows.sort(key=lambda row: row["seed"])
        if [row["seed"] for row in rows] != list(range(SEED, SEED + n)):
            raise ValueError("missing or duplicate boxes")
        for row in rows:
            if (not row["complete"] or row["needs_fallback"] or row["L"] != side
                    or row["overlap_pairs"] or row["undecided_pairs"] or row["remaining_live_cells"]
                    or row["endpoint_status"] not in ("exact_envelope_saturated", "exact_arc_saturated")
                    or abs(row["final_coverage"] - row["final_accepted"] / side**2) > 1e-12):
                raise ValueError(f"incomplete or invalid box for seed {row['seed']}")
            if method == "adaptive-clock" and not (row["final_tau"] > 0 and
                    row["total_wait_trials"] >= row["final_accepted"] and not row["clock_fp64_overflow"]):
                raise ValueError(f"unusable clock for seed {row['seed']}")
        return [r["final_accepted"] for r in rows], elapsed, rss, None
    data = rsa._summarize(rows, particle["id"], side, n, SEED, method, False, [])
    if gpu and (sum(details["boxes_by_device"]) != n or any(r["kernel_ms"] <= 0 for r in rows)):
        raise ValueError("missing box or kernel execution")
    expected = "voxel_eliminated_fp64"
    if not data["complete"] or any(r["status"] != expected for r in data["runs"]):
        raise ValueError("unexpected endpoint or unresolved box")
    return [r["accepted"] for r in data["runs"]], elapsed, rss, details


def group(results, stage, shape, side, n, methods, repeats):
    reference = None
    for method, workers in methods:
        seconds, rss, device = [], [], []
        for _ in range(repeats):
            with tempfile.TemporaryDirectory() as tmp:
                args = (Path(tmp), method, shape, side, n)
                values, dt, peak, extra = replay(*args) if stage == "prefix" else boxes(*args, workers)
            if reference is None:
                reference = values
            if values != reference:
                index = next(i for i in range(n) if values[i] != reference[i])
                raise ValueError(f"{method}, {shape}, L={side}: {stage} mismatch at index {index}")
            seconds.append(dt)
            rss.append(peak)
            if extra:
                device.append(extra)
        row = dict(stage=stage, shape=shape, L=side, method=method, workers=workers,
                   n=n, seconds=seconds, peak_rss_kib=rss)
        if device:
            row["device"] = device
        if stage == "prefix":
            row.update(accepted=reference.count("1"),
                       decisions_sha256=hashlib.sha256(reference.encode()).hexdigest())
        else:
            row.update(accepted=reference, mean_coverage=statistics.mean(reference) / side**2)
        print(f"{stage:6} {shape:6} L={side} {method:6} x{workers} "
              f"{statistics.median(seconds):.6f} s {max(rss)} KiB", flush=True)
        results.append(row)


def adaptive_suite(report, n, repeats, quick):
    """Compare solver paths from one checkout on the same CPU."""
    from math import isfinite
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    report["cpu_core"] = core
    report["binaries"] = {
        name: hashlib.sha256((ROOT / "build" / name).read_bytes()).hexdigest()
        for name in ("particles", "atlas", "general_rf")
    }
    cases = (("disk", 256), ("square", 32), ("ellipse", 32), ("vc8", 32),
             ("arrow", 32), ("threefold", 12))
    methods = ["cpu", "adaptive", "adaptive-clock"]
    for shape, length in cases:
        side = 12 if quick else length
        by_method = {}
        for i in range(repeats):
            # Rotate run order. Timings include startup, output and overlap checks.
            for method in methods[i:] + methods[:i]:
                with tempfile.TemporaryDirectory() as tmp:
                    counts, sec, peak, _ = boxes(Path(tmp), method, shape, side, n, 1)
                if not (sec > 0 and isfinite(sec)):
                    raise ValueError("invalid elapsed time")
                row = by_method.setdefault(method, dict(
                    stage="boxes", shape=shape, L=side, method=method, workers=1,
                    n=n, accepted=counts, seconds=[], peak_rss_kib=[],
                    mean_coverage=statistics.mean(counts) / side**2))
                if row["accepted"] != counts:
                    raise ValueError(f"{shape} {method}: counts changed between repetitions")
                row["seconds"].append(sec)
                row["peak_rss_kib"].append(peak)
        if by_method["adaptive"]["accepted"] != by_method["adaptive-clock"]["accepted"]:
            raise ValueError(f"{shape}: enabling the clock changed the accepted counts")
        for method in methods:
            row = by_method[method]
            print(f"{shape:10} {method:15} {1000 * statistics.median(row['seconds']) / n:.3f} ms/box",
                  flush=True)
            report["results"].append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true",
                        help="compare standard and adaptive CPU sampling on six shapes")
    parser.add_argument("--quick", action="store_true", help="small correctness run")
    parser.add_argument("--gpus", type=int, metavar="N", help="compare 1 and N CUDA devices")
    parser.add_argument("--output", type=Path, default=Path("build/benchmark.json"))
    parser.add_argument("--boxes", type=int, help="override number of independent boxes per batch")
    parser.add_argument("--shape", choices=("disk", "arrow", "vc8"), help="restrict complete boxes")
    parser.add_argument("--L", type=int, choices=(12, 16, 32), help="restrict the box side")
    args = parser.parse_args()
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), platform.machine())
    rows = []
    report = dict(cpu=cpu, logical_cpus=len(os.sched_getaffinity(0)), system=platform.platform(),
                  compiler=output(os.environ.get("CXX", "g++"), "--version").splitlines()[0],
                  python=platform.python_version(), seed=SEED, quick=args.quick, results=rows)
    if (ROOT / ".git").exists():
        report["revision"] = output("git", "rev-parse", "HEAD")
        report["modified"] = bool(output("git", "status", "--porcelain"))
    n, repeats = (2, 1) if args.quick else (8, 3)
    if args.adaptive:
        if args.gpus is not None or args.L or args.shape:
            parser.error("--adaptive uses its own CPU cases")
        if args.boxes is not None and args.boxes < 1:
            parser.error("need at least one box")
        adaptive_suite(report, args.boxes or (2 if args.quick else 32), repeats, args.quick)
    else:
        if args.gpus is not None:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            if args.gpus < 1:
                parser.error("provide a positive GPU count")
            report["devices"] = output("nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                       "--format=csv,noheader").splitlines()
            report["nvcc"] = output("nvcc", "--version").splitlines()[-2]
            if len(report["devices"]) < args.gpus:
                raise RuntimeError("fewer devices than requested")
            methods = [("cuda", i) for i in sorted({1, args.gpus})]
            n = max(4 * args.gpus, 16) if args.quick else max(128, 4 * args.gpus)
        else:
            for shape, count in (("disk", 8192), ("arrow", 512)):
                group(rows, "prefix", shape, 16, 128 if args.quick else count,
                      [("serial", 1), ("eager", 1), ("atlas", 1)], repeats)
            methods = [("cpu", i) for i in ((1, 2) if args.quick else (1, 2, 4))]
        if args.boxes is not None:
            if args.boxes < max(size for _, size in methods):
                parser.error("need at least one box per worker or device")
            n = args.boxes
        shapes = (args.shape,) if args.shape else ("disk", "arrow", "vc8")
        sides = (args.L,) if args.L else ((12,) if args.quick else (16, 32))
        for shape in shapes:
            for side in sides:
                group(rows, "boxes", shape, side, n, methods, repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
