# Research report and participant evaluations

From the repository root, render 11 figures in English as PDF and PNG and write eight CSV tables.

```sh
uv run muwave research report --out build/research
```

The report reads the release measurements from `docs/results`. It runs offline after installing the MuWave environment and uses Matplotlib's bundled font. The full project command `uv run muwave report` also builds this section under `build/report/research/`, using the bootstrap intervals and ESP32-S3 summaries it just computed. For a standalone render, `--derived DIR` reads these inputs from a previous full report.

| Output | Input under `docs/results/` |
|---|---|
| Parameter/accuracy trade-off, filter and target ablation, validation and training curves | `students_v2/summary.csv` and `research_inputs/` |
| Balanced accuracy by participant, before and after adaptation | `per_subject_kd/`, `adabn/`, teacher metrics |
| CPU inference and memory | `cpu_benchmark/benchmark.csv` |
| Mac and ESP32 latency, streaming response by model and individual window, precision | CPU benchmark, `esp32s3/timings.csv`, `streaming-summary.csv`, `streaming-uart.log` |
| Eight CSV tables in `tables/` | Main accuracy, ablations, calibration, CPU, streaming, head-only adaptation, AdaBN, participant distributions. Head-only includes REVE seed 0 from `one_shot_0s4s_mps/summary.csv`. |

`main.csv` and `ablation.csv` use pooled trial-level balanced accuracy, averaged over the three training seeds. The main table's percentile intervals come from 10,000 paired participant resamples (NumPy seed 0). All seeds and models share the same sampled participants in each draw. Per-class hit and trial counts in `diagnostics/v2_counts.csv` suffice to recompute each draw. The original analysis did not save its random draws. For EEGNet-17k with knowledge distillation (KD) versus EEGNet-8,2, the regenerated interval is [2.19, 5.83] percentage points, compared with the historical rounded [2.2, 5.9]. For EEGNet-4k KD the corresponding intervals are [1.36, 4.68] and [1.3, 4.7]. Mean differences agree at the reported precision. The baseline in both contrasts is EEGNet-8,2.

The full-test participant distribution and the late-run adaptation series average within each participant before aggregation. The head-only and AdaBN settings are selected on validation. The `adapt_ba` figure displays the largest **observed** test mean across the archived adaptation variants for each configuration. The REVE reference line uses the full test split.

## Repeating the measurements

For the additional model evaluations, sync the pinned REVE environment. Restore the prepared 0–4 s MuWave splits, `runs/students_v2` and the full-data REVE checkpoint `data/teachers/physio_mixup_last_ft10/seed0` with its Hydra config and plots summary. These commands evaluate existing checkpoints. Only the CPU benchmark requires macOS.

```sh
uv sync --project reve_eeg --locked
uv run muwave research one-shot
uv run muwave research adabn
uv run muwave research per-subject
uv run muwave research cpu
uv run muwave research report --research-results runs/research --out build/research-new
```

`one-shot` evaluates 15 student checkpoints on CPU. By default it verifies the episode manifests and compares validation and test predictions for two checkpoints with their archived SHA-256 digests. For retrained weights, pass `--reference DIR` pointing to the NPZ predictions from an independent one-shot run on the same weights and episodes. Use `--analysis-only` to recompute the four derived tables from an existing evaluation. The optional Hugging Face `one-shot` group restores all 30 original prediction archives. [Artifact guide](../docs/artifacts.md)

AdaBN reads the one-shot per-participant table and per-checkpoint learning rates. `per-subject` handles older student archives containing only unkeyed logits by recomputing the logits on CPU in split-key order. The CPU runner measures five models in fresh processes and retains the load and timing of each attempt. Use the same software, machine and checkpoints when resuming an interrupted timing journal. Each evaluation accepts `--out` for the shared parent directory (default `runs/research`).

To regenerate the four compact supplemental tables from the original full 0–4 s runs, execute `uv run muwave research collect --out build/research_inputs`. It reads the 42 student checkpoints' metrics, six training histories, three full-data teacher summaries and test labels/teacher probabilities from the prepared dataset. `scripts/diagnostics_bootstrap.py` reproduces the main table contrasts from the archived participant counts. For a fresh render with these inputs, provide a copy of the archive via `--archive` and update its `research_inputs/` directory along with `students_v2/summary.csv`.
