"""Exercise transitive .d edges after a build, without touching source files."""
from pathlib import Path
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def expect(target, *args, dirty):
    rc = subprocess.run(["make", "--no-print-directory", "-q", *args, target],
                        cwd=ROOT, env=dict(os.environ, MAKEFLAGS="")).returncode
    if rc != int(dirty):
        raise RuntimeError(f"unexpected make status {rc}: {args} {target}, expected {int(dirty)}")


def main():
    affected = {
        "build/atlas": "engines/atlas/detail/primitive_contact.hpp",
        "build/particles": "include/rsa_input/polygon.hpp",
        "build/test_native_voxel": "engines/cuda/voxel/detail/geometry_math.cuh",
    }
    for target, header in affected.items():
        expect(target, dirty=False)
        # Preserve the spelling chosen by the compiler, including any ../ in it.
        paths = [s for s in (ROOT / (target + ".d")).read_text().split()
                 if s.endswith(".hpp") or s.endswith(".cuh")]
        match = next((s for s in paths if (ROOT / s).resolve() == ROOT / header), None)
        if not match:
            raise RuntimeError(f"{header} missing from {target}.d")
        expect(target, "-W", match, dirty=True)
        expect("build/unions", "-W", match, dirty=False)
    print("PASS transitive dependencies and unrelated targets")


if __name__ == "__main__":
    main()
