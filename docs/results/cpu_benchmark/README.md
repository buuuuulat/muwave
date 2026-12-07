# CPU inference cost

Apple M3 Pro, 18 GiB RAM, macOS 27.2.1, Python 3.13.18, PyTorch 2.10.0.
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

| Model | Parameters | FP32 bytes | FP16 bytes |
|---|---:|---:|---:|
| EEGNet-17k KD | 16228 | 73819 | 40923 |
| EEGNet-4k KD | 3796 | 23387 | 15387 |
| EEGNet-8,2 | 4164 | 23972 | 15396 |
| MiniREVE-68k KD | 68484 | 288869 | 151781 |
| REVE-Base | 69192196 | 276830753 | 138446369 |

| Model | Threads | Run | Median ms | p95 ms | Mean ms | Baseline MB | Peak MB | Peak − baseline MB | Batch 64 trials/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EEGNet-17k KD | 1 | 1 | 1.905 | 2.242 | 1.958 | 202.8 | 236.0 | 33.2 |  |
| EEGNet-17k KD | 1 | 2 | 2.118 | 2.571 | 2.162 | 202.9 | 236.6 | 33.6 |  |
| EEGNet-17k KD | 1 | 3 | 1.942 | 2.276 | 1.981 | 202.8 | 236.0 | 33.2 |  |
| EEGNet-17k KD | 4 | 1 | 2.483 | 2.908 | 2.539 | 202.7 | 2026.9 | 1824.2 | 677.5 |
| EEGNet-17k KD | 4 | 2 | 2.410 | 2.706 | 2.447 | 203.1 | 2027.6 | 1824.5 | 662.7 |
| EEGNet-17k KD | 4 | 3 | 2.412 | 2.853 | 2.483 | 202.9 | 2027.4 | 1824.5 | 657.5 |
| EEGNet-4k KD | 1 | 1 | 1.486 | 1.678 | 1.525 | 202.9 | 232.0 | 29.1 |  |
| EEGNet-4k KD | 1 | 2 | 1.476 | 1.683 | 1.510 | 203.0 | 232.1 | 29.1 |  |
| EEGNet-4k KD | 4 | 1 | 1.484 | 1.610 | 1.507 | 202.6 | 1791.6 | 1589.0 | 1007.2 |
| EEGNet-4k KD | 4 | 2 | 1.474 | 1.699 | 1.512 | 202.9 | 1792.0 | 1589.0 | 991.4 |
| EEGNet-8,2 | 1 | 1 | 1.501 | 1.831 | 1.530 | 202.9 | 231.8 | 28.9 |  |
| EEGNet-8,2 | 1 | 2 | 1.473 | 1.735 | 1.512 | 202.9 | 231.8 | 29.0 |  |
| EEGNet-8,2 | 4 | 1 | 1.466 | 1.790 | 1.511 | 202.7 | 1791.6 | 1588.9 | 1002.1 |
| EEGNet-8,2 | 4 | 2 | 1.475 | 1.677 | 1.514 | 202.7 | 1791.6 | 1588.9 | 965.7 |
| MiniREVE-68k KD | 1 | 1 | 2.007 | 2.034 | 2.008 | 202.9 | 209.6 | 6.6 |  |
| MiniREVE-68k KD | 1 | 2 | 2.007 | 2.033 | 2.007 | 203.2 | 209.8 | 6.7 |  |
| MiniREVE-68k KD | 4 | 1 | 1.240 | 1.312 | 1.256 | 202.9 | 256.6 | 53.7 | 1532.0 |
| MiniREVE-68k KD | 4 | 2 | 1.236 | 1.283 | 1.242 | 203.0 | 256.8 | 53.8 | 1563.7 |
| REVE-Base | 1 | 1 | 58.548 | 67.708 | 59.732 | 202.9 | 951.1 | 748.2 |  |
| REVE-Base | 1 | 2 | 55.769 | 66.234 | 56.858 | 202.7 | 951.0 | 748.3 |  |
| REVE-Base | 4 | 1 | 45.684 | 57.252 | 47.169 | 202.9 | 1360.9 | 1158.0 | 28.9 |
| REVE-Base | 4 | 2 | 45.459 | 53.155 | 46.666 | 203.0 | 1437.3 | 1234.3 | 28.9 |

The one-minute uptime load must be below 2 at launch, after warm-up and immediately after timing.
A high final reading triggers a fresh process with pauses outside the measured calls. `attempts.jsonl`
retains all readings and metrics, including attempts that exceed the limit. A third repeat at both thread counts
is required if either thread setting differs by more than 10% between the first two valid repeats, relative
to the smaller observation, on median, p95, mean latency, peak RSS increase or batch throughput.
All 22 load-qualified repeats are reported. 7 additional attempts
exceeded the post-run load limit. 7 reported repeats used pauses on retry.
Pauses can affect processor frequency and cache state between calls. Checkpoint paths are listed in `environment.json`.
