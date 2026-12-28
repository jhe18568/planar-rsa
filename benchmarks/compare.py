"""Compare deterministic outputs. Timings and resource use depend on the machine."""
import argparse
import json
from pathlib import Path


def outcomes(path):
    data = json.loads(path.read_text())
    results = {}
    for row in data["results"]:
        key = (row["stage"], row["shape"], row["L"], row["method"], row["workers"],
               data["seed"], row["n"])
        if key in results:
            raise ValueError(f"duplicate case {key}")
        if row["stage"] == "prefix":
            results[key] = row["accepted"], row["decisions_sha256"]
        elif row["stage"] == "boxes":
            counts = row["accepted"]
            if (len(counts) != row["n"] or
                    sum(counts) / (len(counts) * row["L"]**2) != row["mean_coverage"]):
                raise ValueError(f"invalid box statistics for {key}")
            results[key] = counts
        else:
            raise ValueError(f"unknown measurement {key}")
    if not results:
        raise ValueError("empty report")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    expected, actual = outcomes(args.reference), outcomes(args.candidate)
    if expected.keys() != actual.keys():
        raise SystemExit(f"Different case sets: {expected.keys() ^ actual.keys()}")
    for key, values in expected.items():
        if values == actual[key]:
            continue
        if key[0] == "prefix":
            raise SystemExit(f"Different decisions for {key}")
        i = next(i for i, value in enumerate(values) if value != actual[key][i])
        raise SystemExit(f"Different count for {key}, seed {key[5] + i}: "
                         f"{values[i]} vs {actual[key][i]}")
    print(f"Matched {len(actual)} cases")


if __name__ == "__main__":
    main()
