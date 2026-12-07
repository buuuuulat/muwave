"""Rebuild batch and streaming CSVs from recorded device logs and validation scores."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

from summarize_streaming import summarize


def read_scores(path):
    scores = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            variant = row["variant"]
            score = float(row["val_balanced_acc"])
            if variant in scores or not 0 <= score <= 1:
                raise ValueError(f"{path}: invalid or duplicate validation score for {variant}")
            scores[variant] = score
    if not scores:
        raise ValueError(f"No validation scores in {path}")
    return scores


def batch_rows(log, scores, *, fp32):
    lines = log.read_text().splitlines()
    if not lines or lines[-1] != "benchmark,PASS":
        raise ValueError(f"Incomplete or failed benchmark in {log}")
    protocol = None
    timings, checks, buffers = defaultdict(dict), defaultdict(set), {}
    for line in lines:
        kind, *fields = line.split(",")
        if kind == "protocol":
            protocol = tuple(map(int, fields))
        elif kind == "buffers":
            variant, *items = fields
            buffers[variant] = dict(item.split("=") for item in items)
        elif kind == "check":
            variant, trial, *items = fields
            check = dict(item.split("=") for item in items)
            error = float(check["max_abs" if fp32 else "reference_max_abs"])
            tolerance = 0.01 if variant.endswith("-bf16") else 0.0001
            if (trial in checks[variant] or check["class_match" if fp32 else "reference_match"] != "1"
                    or not 0 <= error <= tolerance):
                raise ValueError(f"Invalid reference check for {variant}/{trial}")
            checks[variant].add(trial)
        elif kind == "timing":
            variant, trial, repeat, micros, logit = fields
            key = trial, int(repeat)
            if key in timings[variant] or int(micros) <= 0 or not math.isfinite(float(logit)):
                raise ValueError(f"Invalid timing for {variant}/{key}")
            timings[variant][key] = int(micros) / 1000

    if protocol is None or protocol[0] != len(scores) or set(timings) != scores.keys():
        raise ValueError(f"Unexpected models or missing protocol in {log}")
    _, trials, repeats = protocol
    reference_trials = checks[next(iter(timings))]
    expected = {(trial, rep) for trial in reference_trials for rep in range(repeats)}
    rows = []
    for variant, measurements in timings.items():
        if (len(reference_trials) != trials or checks[variant] != reference_trials
                or measurements.keys() != expected or repeats < 2):
            raise ValueError(f"Incomplete measurements for {variant}")
        model, precision = (variant, "fp32") if fp32 else variant.rsplit("-", 1)
        values = measurements.values()
        rows.append({"model": model, "precision": precision, "runs": len(values),
                         "median_ms": round(median(values), 6),
                         "p95_ms": round(quantiles(values, n=100, method="inclusive")[94], 6),
                         "min_ms": min(values), "max_ms": max(values),
                         "internal_buffer_bytes": int(buffers[variant]["internal_bytes"]),
                         "psram_input_bytes": int(buffers[variant]["psram_bytes"]),
                         "validation_ba_percent": round(100 * scores[variant], 6)})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("docs/results/esp32s3"))
    parser.add_argument("--out", type=Path, default=Path("build/esp32s3/report"))
    args = parser.parse_args()
    if args.out.resolve() == args.archive.resolve():
        parser.error("--out must differ from the input archive directory")
    rows = batch_rows(args.archive / "fp32-uart.log", read_scores(args.archive / "fp32-validation.csv"), fp32=True)
    rows += batch_rows(args.archive / "precision-uart.log",
                       read_scores(args.archive / "precision-validation.csv"), fp32=False)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        timings = Path(temp) / "timings.csv"
        stream_summary = Path(temp) / "streaming-summary.csv"
        write_csv(timings, rows)
        write_csv(stream_summary, summarize(args.archive / "streaming-uart.log", timings))
        timings.replace(args.out / timings.name)
        stream_summary.replace(args.out / stream_summary.name)


if __name__ == "__main__":
    main()
