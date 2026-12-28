"""Check real Atlas output with the independent certificate reader."""
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    disk = {"kind": "disk", "x": 0, "y": 0, "r": 1}
    primitives = {
        "disk": [disk],
        "dimer": [dict(disk, x=x) for x in (-.6, .6)],
        "arrow": json.loads(Path("geometry/arrow.json").read_text())["primitives"],
    }
    shapes = [dict(id=k, kind="union", primitives=v, normalize_area=True)
              for k, v in primitives.items()]
    tasks = [dict(label=k, shape_id=k, L=12, seed=101, tau_prefill=32,
                  dump_poses=True, verify_overlap=True, voxel_finish=True)
             for k in primitives]
    with tempfile.TemporaryDirectory() as directory:
        cfg = Path(directory) / "in.json"
        out = cfg.with_name("out.json")
        cfg.write_text(json.dumps(dict(shapes=shapes, tasks=tasks)))
        subprocess.run(["./build/atlas", "run-batch", cfg, out,
                        "--workers", "1", "--strategy", "global"], check=True)
        runs = json.loads(out.read_text())["runs"]
    if sorted(r["shape_id"] for r in runs) != sorted(primitives):
        raise ValueError("missing or duplicate shape")
    lines = []
    for r in runs:
        poses = r["poses"]
        if (r["actual_voxel_strategy"] != "global" or r["L"] != 12 or r["seed"] != 101
                or not poses or len(poses) != len(r["arrival_taus"])
                or len(poses) != r["final_accepted"]):
            raise ValueError(f"bad global clock output for {r['shape_id']}")
        lines.append(f"global {r['shape_id']} 12 101 {len(poses)}")
        lines.extend(f"{t:.17g} {x:.17g} {y:.17g} {a:.17g}"
                     for t, (x, y, a) in zip(r["arrival_taus"], poses))
    subprocess.run(["./build/global_clock_cold", "--control"], check=True,
                   input="\n".join(lines) + "\n", text=True)


if __name__ == "__main__":
    main()
