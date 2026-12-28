"""Device-only regressions for the Python entry point and the general solver."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rsa


def check_device():
    count = int(os.environ.get("GPUS", 1))
    if count < 1:
        raise ValueError("GPUS must be positive")
    for shape in ("disk", "vc8", ROOT / "geometry/arrow.json"):
        params = dict(backend="cuda", L=12, boxes=max(count, 4), seed=101)
        one = rsa.solve(shape, **params)
        if not one["complete"] or any(r["status"] != "voxel_eliminated_fp64" for r in one["runs"]):
            raise ValueError(f"incomplete CUDA result for {shape}")
        if count > 1 and rsa.solve(shape, gpus=count, **params) != one:
            raise ValueError(f"different results across GPU counts for {shape}")
        print(shape, [r["accepted"] for r in one["runs"]])

    general = ROOT / "engines/cuda/moat_general"
    with TemporaryDirectory() as directory:
        cert = Path(directory) / "disk.mgcrt"
        report = cert.with_suffix(".json")
        subprocess.run([general / "moat_general_gpu", "--shape", "disk", "--gpus", "1",
                        "--slots", "8", "--n-samples", "8", "--export-certs", cert,
                        "--export-max", "8"], check=True)
        subprocess.run([general / "moat_general_cold_verify", cert, "--threads", "2",
                        "--out-json", report], check=True)
        data = json.loads(report.read_text())
        if data["failed"] or data["passed"] != 8 or data["records"] != 8:
            raise ValueError("incomplete independent GPU certificate check")


if __name__ == "__main__":
    check_device()
