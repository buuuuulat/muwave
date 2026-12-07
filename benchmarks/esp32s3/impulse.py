"""Compare the response to an edge impulse and an impulse shifted one sample inward."""

import argparse
import csv
import json
from pathlib import Path

import torch

from muwave.data import load_montage
from muwave.models.students import load_student


@torch.inference_mode()
def measure(run):
    model = load_student(run)
    cfg = json.loads((run / "config.json").read_text())
    samples = cfg.get("n_times", 800)
    montage = load_montage()
    for edge, shifted in ((0, 1), (samples - 1, samples - 2)):
        signals = torch.zeros(2, len(montage), samples)
        signals[0, 0, edge] = signals[1, 0, shifted] = 8.0
        logits = model(signals, montage)
        yield cfg["model"], edge, shifted, float((logits[0] - logits[1]).abs().max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("build/esp32s3/streaming-impulse-sensitivity.csv"))
    args = parser.parse_args()
    rows = [row for run in args.runs for row in measure(run)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("model", "edge_sample", "shifted_sample", "max_abs_pytorch_logit_change"))
        writer.writerows(rows)
