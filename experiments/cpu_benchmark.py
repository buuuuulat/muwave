"""Run serial, load-gated CPU benchmarks of the five PhysioNet-MI checkpoints on macOS."""

import csv
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("MUWAVE_RESEARCH_RESULTS", ROOT / "runs/research")) / "cpu_benchmark"
MODELS = {
    "EEGNet-17k KD": "runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0",
    "EEGNet-4k KD": "runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2",
    "EEGNet-8,2": "runs/students_v2/eegnet-4k_pos-none_hard/seed0",
    "MiniREVE-68k KD": "runs/students_v2/reve-68k_pos-reve_kd1/seed0",
    "REVE-Base": "data/teachers/physio_mixup_last_ft10/seed0",
}
THREADS = (1, 4)
METRICS = ("median_ms", "p95_ms", "mean_ms", "baseline_mb", "batch1_peak_mb", "peak_mb", "delta_mb", "batch64_trials_s")
STABILITY = ("median_ms", "p95_ms", "mean_ms", "delta_mb", "batch64_trials_s")


def load():
    output = subprocess.check_output(["uptime"], text=True).strip()
    return float(output.rsplit(":", 1)[1].split()[0]), output


def quiet():
    while True:
        value, line = load()
        if value < 2:
            return line
        print("Waiting for one-minute load < 2:", line, flush=True)
        time.sleep(20)


def peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def worker(name, threads, paced):
    import torch  # noqa: PLC0415 -- the worker measures a torch-only RSS baseline first

    baseline = peak_rss()
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_one_shot as one  # noqa: PLC0415 -- measure the RSS baseline before evaluator imports
    import numpy as np  # noqa: PLC0415 -- keep the same measured import sequence

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model, _, is_reve = one.load_model(ROOT / MODELS[name], 800)
    model.float().eval()
    montage = one.load_montage()
    x = torch.randn(1, 64, 800)

    def positions(n):
        return montage.expand(n, -1, -1) if is_reve else montage

    def timed(batch, n):
        pos = positions(len(batch))
        elapsed = []
        chunk_start = time.perf_counter()
        for _ in range(n):
            if paced and time.perf_counter() - chunk_start >= 1:
                time.sleep(4)
                quiet()
                chunk_start = time.perf_counter()
            start = time.perf_counter()
            model(batch, pos)
            elapsed.append(time.perf_counter() - start)
        return np.array(elapsed)

    with torch.inference_mode():
        pos = positions(1)
        for _ in range(50):
            scores = model(x, pos)
        if scores.shape != (1, 4) or not torch.isfinite(scores).all():
            raise ValueError(f"{name}: invalid classification output")
        before = quiet()
        ms = timed(x, 200 if is_reve else 1000) * 1000
        end_single = peak_rss()
        throughput = None
        if threads == 4:
            throughput = 64 / np.median(timed(torch.randn(64, 64, 800), 20))
        end = peak_rss()
        after_load, after = load()

    sizes = {}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp) / "weights.pt"
        state = model.state_dict()
        for precision in ("fp32", "fp16"):
            if precision == "fp16":
                for key, value in state.items():
                    if value.is_floating_point():
                        state[key] = value.half()
            torch.save(state, path)
            sizes[precision + "_bytes"] = path.stat().st_size
    return dict(
        model=name,
        threads=threads,
        parameters=sum(p.numel() for p in model.parameters()),
        **sizes,
        median_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        mean_ms=float(ms.mean()),
        baseline_mb=baseline / 1e6,
        batch1_peak_mb=end_single / 1e6,
        peak_mb=end / 1e6,
        delta_mb=(end - baseline) / 1e6,
        batch64_trials_s=throughput,
        uptime_before=before,
        uptime_after=after,
        post_load=after_load,
        torch=str(torch.__version__),
    )


def measure(name, threads, repeat, attempts, log, scratch):
    previous = [a for a in attempts if (a["model"], a["threads"], a["repeat"]) == (name, threads, repeat)]
    while not previous or previous[-1]["post_load"] >= 2:
        start = quiet()
        print(name, threads, repeat, start, flush=True)
        env = dict(
            os.environ,
            TMPDIR=str(scratch),
            XDG_CACHE_HOME=str(scratch),
            MPLCONFIGDIR=str(scratch),
            PYTHONDONTWRITEBYTECODE="1",
            VECLIB_MAXIMUM_THREADS=str(threads),
            OMP_NUM_THREADS=str(threads),
        )
        output = scratch / "worker.json"
        subprocess.run(
            [sys.executable, __file__, name, str(threads), str(int(bool(previous))), str(output)], env=env, check=True
        )
        row = json.loads(output.read_text())
        row.update(repeat=repeat, uptime_launch=start, paced_retry=bool(previous))
        previous.append(row)
        attempts.append(row)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{row['median_ms']:.3f} ms, {row['uptime_after']}", flush=True)
    return previous[-1]


def needs_third(repeats):
    for threads in THREADS:
        a, b = repeats[threads]
        for metric in STABILITY:
            if a[metric] is not None and max(a[metric], b[metric]) > 1.10 * min(a[metric], b[metric]):
                return True
    return False


def write_results(results, info):
    rows = []
    display = [
        (
            "| Model | Threads | Run | Median ms | p95 ms | Mean ms | Baseline MB | Peak MB | "
            "Peak − baseline MB | Batch 64 trials/s |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    sizes = ["| Model | Parameters | FP32 bytes | FP16 bytes |", "|---|---:|---:|---:|"]
    for name, repeats in results.items():
        first = repeats[1][0]
        sizes.append(f"| {name} | {first['parameters']} | {first['fp32_bytes']} | {first['fp16_bytes']} |")
        for threads, runs in repeats.items():
            row = {k: runs[0][k] for k in ("model", "threads", "parameters", "fp32_bytes", "fp16_bytes")}
            for result in runs:
                for k in ("parameters", "fp32_bytes", "fp16_bytes"):
                    if first[k] != result[k]:
                        raise ValueError(f"{name}: inconsistent {k}")
                for metric in METRICS:
                    row[f"{metric}_r{result['repeat']}"] = result[metric]
                rate = result["batch64_trials_s"]
                display.append(
                    f"| {name} | {threads} | {result['repeat']} | {result['median_ms']:.3f} | "
                    f"{result['p95_ms']:.3f} | {result['mean_ms']:.3f} | {result['baseline_mb']:.1f} | "
                    f"{result['peak_mb']:.1f} | {result['delta_mb']:.1f} | "
                    + (f"{rate:.1f} |" if rate is not None else " |")
                )
            row["batch64_trials_s"] = statistics.mean(r["batch64_trials_s"] for r in runs) if threads == 4 else None
            rows.append(row)
    (OUT / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    report = f"""# CPU inference cost

{info["cpu"]}, {info["ram_bytes"] / 2**30:g} GiB RAM, macOS {info["macos"]}.
Python {info["python"]}, PyTorch {info["torch"]}.
Run from the repository root on an idle Mac. The runner resumes completed measurements from its local journal.

```bash
uv run muwave research cpu
```

Each repeat and thread setting uses a fresh process. PyTorch intra-op, OpenMP and Accelerate thread
limits are all set to 1 or 4. Each model runs in evaluation and inference mode using float32 CPU tensors.
Inputs are seeded Gaussian trials of shape (1, 64, 800) and the evaluator's electrode coordinates.
After 50 warm-up calls, the clock covers individual forwards (1,000 calls per student, 200 for REVE-Base).
At four threads, throughput is 64 divided by the median of 20 batch-64 forward times.
The CSV also provides the arithmetic mean of the per-repeat throughput rates.

Peak RSS uses decimal MB. Baseline is measured just after importing torch. The final peak includes evaluator
imports, checkpoint loading and all forwards, including batch 64 at four threads. Weight serialization follows
the final RSS measurement. The CSV also records peak RSS through batch one. The serialized PyTorch state
dictionaries include buffers. Floating tensors are converted to half for FP16 and integer buffers retain their dtype.

{chr(10).join(sizes)}

{chr(10).join(display)}

The one-minute uptime load must be below 2 at launch, after warm-up and immediately after timing.
A high final reading triggers a fresh process with pauses outside the measured calls. `attempts.jsonl`
retains all readings and metrics, including attempts that exceed the limit. A third repeat at both thread counts
is required if either thread setting differs by more than 10% between the first two valid repeats, relative
to the smaller observation, on median, p95, mean latency, peak RSS increase or batch throughput.
All {info["valid_processes"]} load-qualified repeats are reported. {info["high_load_attempts"]} additional attempts
exceeded the post-run load limit. {info["paced_valid_processes"]} reported repeats used pauses on retry.
Pauses can affect processor frequency and cache state between calls. Checkpoint paths are listed in `environment.json`.
"""
    (OUT / "README.md").write_text(report)
    path = OUT / "benchmark.csv"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def main():
    if sys.platform != "darwin":
        raise RuntimeError("This benchmark uses the macOS RSS unit and uptime format")
    cpu = (
        os.environ.get("BENCH_CPU")
        or subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    )
    ram = os.environ.get("BENCH_RAM_BYTES") or subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "attempts.jsonl"
    attempts = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    results = {}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for name in MODELS:
            runs = {
                threads: [measure(name, threads, r, attempts, log, Path(tmp)) for r in (1, 2)] for threads in THREADS
            }
            if needs_third(runs):
                for threads in THREADS:
                    runs[threads].append(measure(name, threads, 3, attempts, log, Path(tmp)))
            results[name] = runs
    info = {
        "cpu": cpu,
        "ram_bytes": int(ram),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": attempts[-1]["torch"],
        "precision": "float32",
        "device": "cpu",
        "input_shape": [1, 64, 800],
        "threads": THREADS,
        "warmup": 50,
        "timed_students": 1000,
        "timed_reve": 200,
        "throughput_batch": 64,
        "throughput_calls": 20,
        "load_limit_exclusive": 2,
        "load_window_minutes": 1,
        "valid_processes": sum(a["post_load"] < 2 for a in attempts),
        "high_load_attempts": sum(a["post_load"] >= 2 for a in attempts),
        "paced_valid_processes": sum(a["post_load"] < 2 and a["paced_retry"] for a in attempts),
        "repeat_counts": {name: len(runs[1]) for name, runs in results.items()},
        "checkpoints": MODELS,
    }
    write_results(results, info)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        result = worker(sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])))
        Path(sys.argv[4]).write_text(json.dumps(result))
    else:
        main()
