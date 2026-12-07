"""Compare the three full-training-set REVE seeds on the original and cropped PhysioNet-MI windows."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read_runs(root):
    rows = []
    for window, directory in [("0s4s", "physio_mixup_last_ft10"), ("1s4s", "physio_mixup_last_ft10_1s4s")]:
        for seed in range(3):
            run = root / directory / f"seed{seed}"
            m = json.loads((run / "plots/summary.json").read_text())["metrics_T1"]
            if [m[s]["n"] for s in ("train", "val", "test")] != [6300, 1734, 1803]:
                raise ValueError(f"{run}: unexpected cohort")
            rows.append(
                {"window": window, "seed": seed, "val": m["val"]["balanced_acc"], "test": m["test"]["balanced_acc"]}
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Teacher directory or archived per_seed.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.input.is_file():
        with args.input.open() as f:
            rows = list(csv.DictReader(f))
    else:
        rows = read_runs(args.input)
    values = {(r["window"], int(r["seed"])): (float(r["val"]), float(r["test"])) for r in rows}
    if set(values) != {(w, s) for w in ("0s4s", "1s4s") for s in range(3)} or len(rows) != len(values):
        raise ValueError("Expected three different seeds on both windows")
    lines = [
        "# Full REVE balanced accuracy at the validation-selected checkpoint",
        "",
        "| Seed | Validation 0–4 s | Validation 1–4 s | Test 0–4 s | Test 1–4 s | Paired test change |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    scores = []
    for seed in range(3):
        v0, t0 = values["0s4s", seed]
        v1, t1 = values["1s4s", seed]
        scores.append((v0, v1, t0, t1, t1 - t0))
        lines.append(f"| {seed} | " + " | ".join(f"{n:.4f}" for n in scores[-1]) + " |")
    lines.append("| Mean ± SD | " + " | ".join(f"{mean(col):.4f} ± {stdev(col):.4f}" for col in zip(*scores)) + " |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.md").write_text("\n".join(lines) + "\n")
    with (args.out / "per_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
