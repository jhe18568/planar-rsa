"""Validate the three arms of the native chirality example."""
import json
import math
from pathlib import Path


def main():
    result = json.loads(Path("build/mix.json").read_text())
    arms = result["arms"]
    if set(arms) != {"L", "R", "M"} or arms["L"]["n_R"] or arms["R"]["n_L"]:
        raise ValueError("invalid pure or mixed arm")
    for arm in arms.values():
        if (arm["ov"] or arm["surv"] or arm["stop"] != "ZERO_VOXELS"
                or arm["n"] != arm["n_L"] + arm["n_R"]
                or not math.isclose(arm["theta"], arm["n"] * result["area"] / result["L"]**2)):
            raise ValueError(f"invalid endpoint: {arm}")


if __name__ == "__main__":
    main()
