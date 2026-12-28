"""Replay the measured 100k CUDA moat digest and compare fresh one-/four-stream runs."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
from subprocess import run
from tempfile import TemporaryDirectory


ENGINE = Path(__file__).resolve().parents[1]
BIN = ENGINE / "bin"
HEADER = struct.Struct("<8sIIIIdQIIQQQQQd")
# MoatRng v3 (Philox-4x32-10, -ffp-contract=off / --fmad=false) 100k reference SHA-256.
# Standard v2 (SplitMix64) SHA-256 was d2301a197f7e03bbdf17cb1e23aeacd743a76132937119e0f74cc7c4db0ed4bc.
MOAT_SHA = "8ad8fdc2378a74024c8f61181a3b8f1be956a5435532a93c30337185f221e9e4"


def verify_cert_independent(cert: Path, shape: str, side: int, seed: int):
    flint_bin = Path(os.environ.get("RSACERT2_VERIFIER", str(BIN / "verify_cert_flint")))
    if os.access(flint_bin, os.X_OK):
        run([str(flint_bin), str(cert), "--shape", shape, "--L", str(side), "--seed", str(seed)], check=True)
        return
    if shape == "disk":
        from verify_disk_cert_flint import verify
        verify(cert, side, seed)
    else:
        run([str(BIN / "cold_verify_cert"), str(cert), "--shape", shape], check=True)


def compare_host(device, host, shape):
    # In this L=16 fixture all spatial rescalings are exact powers of two.
    # Host strict proposals use FE_UPWARD, CUDA uses round-to-nearest.
    for seed, (_, raw, counters) in device.items():
        _, other, host_counters = host[seed]
        if counters != host_counters or len(raw) != len(other):
            raise ValueError(f"host/device history mismatch for {shape}, seed {seed}")
        poses = struct.Struct("<dddiI")
        for i, (a, b) in enumerate(zip(poses.iter_unpack(raw), poses.iter_unpack(other))):
            if i < counters[0]:
                match = a == b  # prefill has no in-cell offset
            else:
                # x,y have one rounded addition. For the angular coordinate
                # t = s - 1, 0 <= s <= 2, also allow rounding of the subtraction.
                match = (a[3:] == b[3:]
                         and all(y in (x, math.nextafter(x, math.inf)) for x, y in zip(a[:2], b[:2]))
                         and 0 <= b[2] - a[2] <= math.ulp(1.) + math.ulp(.5))
            if not match:
                raise ValueError(f"host/device pose mismatch for {shape}, seed {seed}, index {i}")


def voxel_run(root, shape, streams, reference=None):
    host = streams == "host"
    output = root / f"{shape}-{('reference' if reference else streams)}"
    if host:
        reference = ENGINE / "voxel" / "voxel_strict"
    workers = ["--workers", "1"] if reference else ["--gpus", "1", "--streams-per-gpu", str(streams)]
    run([reference or BIN / "voxel_strict", "--shape", shape, "--L", "16", "--seeds", "4",
         "--seed-base", "1000", "--tau-prefill", "32", "--strict-cert",
         *workers, "--out-dir", output], check=True)
    digests = {}
    for shard in (output / "shards").glob("*.json"):
        result = json.loads(shard.read_text())
        seed = result["seed"]
        cert = output / "certs" / (shard.stem + ".rsa_cert")
        raw = cert.read_bytes()
        digest = sha256(raw).hexdigest()
        if (result["endpoint_status"] != "STRICT_SATURATED" or not result["zero_tolerance_verified"]
                or (not host and result["kernel_ms"] <= 0) or result["overlap_pairs"] or result["surviving_voxels"]
                or digest != result["cert_sha256"]):
            raise ValueError(f"Invalid voxel result for {shape}, seed {seed}")
        if streams == 4 or host:
            verify_cert_independent(cert, shape, 16, seed)
        # A valid Farkas witness can vary by an ULP across host/device pruning.
        # Compare the serialized CertPose array independently across versions.
        pose_start = HEADER.size + HEADER.unpack_from(raw)[4]
        pose_end = pose_start + 32 * result["final_accepted"]
        counters = tuple(result[key] for key in ("prefill_accepted", "final_accepted",
                                                   "gross_proposals", "final_level", "tau_last"))
        digests[seed] = (digest, raw[pose_start:pose_end], counters)
    if set(digests) != set(range(1000, 1004)):
        raise ValueError(f"Incomplete seed set for {shape}")
    return digests


if __name__ == "__main__":
    with TemporaryDirectory(dir=ENGINE) as directory:
        root = Path(directory)
        report = root / "moat.json"
        run([BIN / "moat_r2_gpu", "--r-in", "3", "--r-out", "9.5", "--t1", "24",
             "--n-realizations", "100000", "--seed-base", "3803250688", "--gpus", "1",
             "--checkpoint-dir", root / "moat", "--out", report], check=True)
        result = json.loads(report.read_text())
        if (result["records_sha256"] != MOAT_SHA
                or result["params"].get("seed_base_hex") != "0x00000000e2b10000"
                or result["stats"].get("n_rng_overflow_samples") != 0
                or result["telemetry"]["sum_single_gpu_kernel_ms"] <= 0):
            raise ValueError(f"CUDA moat replay failed, got {result['records_sha256']}")
        for shape in ("disk", "unit_square"):
            single = voxel_run(root, shape, 1)
            if single != voxel_run(root, shape, 4):
                raise ValueError(f"Different one-/four-stream certificate bytes for {shape}")
            compare_host(single, voxel_run(root, shape, "host"), shape)
            reference = os.environ.get("REFERENCE_VOXEL")
            if reference:
                old = voxel_run(root, shape, 1, reference)
                if any(old[seed][1] != single[seed][1] for seed in single):
                    raise ValueError(f"Different old/new packing bytes for {shape}")
    print("PASS CUDA moat 100k, disk and square one-/four-stream replay, host pose checks and FLINT certificates")
