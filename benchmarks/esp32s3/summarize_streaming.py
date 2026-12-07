"""Validate the full streamed replay and combine its post-sample latency with archived batch timings."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def p95(data):
    return statistics.quantiles(data, n=100, method="inclusive")[94]


def summarize(log, batch_csv):
    with batch_csv.open() as f:
        batch = {r["model"]: r for r in csv.DictReader(f) if r["precision"] == "fp32"}
    lines = log.read_text().splitlines()
    if not lines or lines[-1] != "benchmark,PASS":
        raise ValueError("Incomplete or failed board run")
    checks, windows = defaultdict(dict), defaultdict(dict)
    buffers = {}
    columns = []
    models = trials = repeats = 0
    for line in lines:
        kind, *parts = line.split(",")
        if kind == "protocol":
            models, trials, repeats = map(int, parts)
        elif kind == "columns":
            columns = parts
        elif kind == "buffers":
            buffers[parts[0]] = {k: int(v) for k, v in (p.split("=") for p in parts[1:])}
        elif kind == "check":
            model, key, batch_error, torch_error, match, steps = parts
            if key in checks[model] or match != "1" or int(steps) != 25:
                raise ValueError(f"Invalid alignment check for {model} {key}")
            checks[model][key] = float(batch_error), float(torch_error)
        elif kind == "window":
            r = dict(zip(columns, parts, strict=True))
            m, key = r["model"], (r["key"], int(r["rep"]))
            if key in windows[m]:
                raise ValueError(f"Duplicate window {m} {key}")
            windows[m][key] = r
    if not models or models != len(batch) or set(windows) != set(batch) or trials != 4 or repeats != 25:
        raise ValueError("Unexpected models or protocol counts")

    result = []
    reference_keys = set(checks[next(iter(windows))])
    for model, records in windows.items():
        edges = {"impulse_first", "impulse_last"}
        check = checks[model]
        trials_seen = set(check) - edges
        if not edges <= check.keys() or set(check) != reference_keys or len(trials_seen) != trials:
            raise ValueError(f"Missing input or boundary check for {model}")
        if set(records) != {(t, r) for t in trials_seen for r in range(-1, repeats)}:
            raise ValueError(f"Incomplete warm-up or timed replay for {model}")
        if not all(0 <= error <= 1e-4 for pair in check.values() for error in pair):
            raise ValueError(f"Invalid reference error for {model}")
        timed = [r for (_, repeat), r in records.items() if repeat >= 0]
        for r in records.values():
            logits = [float(r[f"logit{i}"]) for i in range(4)]
            if not all(map(math.isfinite, logits)) or max(range(4), key=logits.__getitem__) != int(r["class"]):
                raise ValueError(f"Invalid class or logits for {model}")
            if int(r["received"]) != 800 or r["class_match"] != "1" or int(r["response_us"]) < 0:
                raise ValueError(f"Invalid window for {model}")
            if int(r["sequence_gaps"]) or int(r["queue_drops"]):
                raise ValueError(f"Lost samples for {model}")
            if not all(0 <= float(r[field]) <= 1e-4 for field in ("batch_max_abs", "torch_max_abs")):
                raise ValueError(f"Logit check failed for {model}")
        vals = [int(r["response_us"]) for r in timed]
        result.append(dict(
            model=model, windows=len(timed), samples=sum(int(r["received"]) for r in timed),
            batch_median_ms=float(batch[model]["median_ms"]), batch_p95_ms=float(batch[model]["p95_ms"]),
            response_median_ms=statistics.median(vals)/1000, response_p95_ms=p95(vals)/1000,
            response_max_ms=max(vals)/1000, over_50_ms=sum(v > 50000 for v in vals),
            max_start_lag_us=max(int(r["start_lag_us"]) for r in timed),
            max_next_deadline_overrun_us=max(int(r["next_deadline_overrun_us"]) for r in timed),
            max_release_lag_us=max(int(r["release_lag_us"]) for r in timed),
            queue_drops=sum(int(r["queue_drops"]) for r in timed),
            sequence_gaps=sum(int(r["sequence_gaps"]) for r in timed),
            stream_batch_max_abs=max(float(r["batch_max_abs"]) for r in timed),
            stream_torch_max_abs=max(float(r["torch_max_abs"]) for r in timed),
            class_matches=sum(int(r["class_match"]) for r in timed),
            impulse_batch_max_abs=max(check[e][0] for e in edges),
            impulse_torch_max_abs=max(check[e][1] for e in edges),
            **buffers[model],
        ))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uart_log", type=Path)
    parser.add_argument("batch_csv", type=Path)
    parser.add_argument("out_csv", type=Path)
    args = parser.parse_args()
    rows = summarize(args.uart_log, args.batch_csv)
    with args.out_csv.open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['model']} p95 {r['response_p95_ms']:.3f} ms; {r['over_50_ms']}/{r['windows']} over 50 ms")
