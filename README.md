# MuWave

Distilling the REVE EEG foundation model (69M parameters) into tiny students on PhysioNet-MI.

- `EXPERIMENTS.md`: setup, commands for every experiment, results.
- `src/muwave/models/students.py`: all students (EEGNet, MiniREVE) and their position-encoding variants.
- `src/muwave/train.py`: training and distillation sweeps; `src/muwave/summarize.py`: results table over seeds.
- `src/muwave/data.py`, `metrics.py`, `plots.py`: data loading and checks, metrics, diagnostics plots.
- `scripts/`: building the dataset folder (`preprocess_physionet_mi.py`, then `build_dataset.py`), the paper's
  figures (`plot_main_figure.py`), and what the trained students look at (`plot_pooling_attention.py`,
  `check_input_reliance.py`).
- [ESP32-S3 inference benchmark](benchmarks/esp32s3/) for the selected EEGNet-4k and EEGNet-17k checkpoints,
  including FP32, BF16, INT8 and packed INT4 builds. The [experiment archive](docs/results/esp32s3/) contains raw device timings and full-validation precision comparisons. The [200 Hz streaming comparison](docs/results/esp32s3/streaming.md) reports p95 from the scheduled final sample to the ready class (3.669 ms for 4k, 49.537 ms for 17k).

For the **equal-length 0–4 s versus 1–5 s comparison**, see the [full REVE and supervised EEGNet protocol](EXPERIMENTS.md#2026-11-25--equal-length-windows-for-full-reve-and-supervised-eegnet). One server launcher prepares both datasets, trains each model on three seeds and writes the paired report. The experiment log also records the separate repeat of REVE seed 2 on the 1–5 s window.

For the **1–4 s** experiment, follow the two GPU stages in
[EXPERIMENTS.md](EXPERIMENTS.md#2026-11-21--retraining-on-14-s-after-the-cue). The first prepares the EDFs, trains
the cross-fitted teachers and packages the results. Start the second after reviewing the teachers.

For the original **0–4 s** students, training reads only `data/physionet_mi/` (trials and teacher labels, 1.9 GB). `data/source/` holds what
it is built from and `data/teachers/` the archived teacher runs; neither is needed on the training machine.

```bash
uv sync
uv run python -m muwave.train --smoke --exp smoke   # quick check of the whole pipeline
uv run python -m muwave.train --exp students_v1     # the full sweep, see EXPERIMENTS.md
```

### One-shot evaluation on the Mac (0–4 s)

Run from the project root using the existing REVE Python environment. This command loads the
two distilled EEGNets and one fine-tuned REVE from local checkpoints. The seed in each selected
configuration had the highest archived validation balanced accuracy.

```bash
reve_eeg/.venv/bin/python scripts/eval_one_shot.py --device mps \
  --runs runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0 \
         runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2 \
         data/teachers/physio_mixup_last_ft10/seed0 \
  --out runs/one_shot_0s4s_mps
```

MPS runs the frozen encoder on the Apple GPU at batch size 8. Cached features and the one-step
head update stay on CPU. Use `--device cpu` for an all-CPU run. Rebuild the two English figures
in PNG and vector PDF from a completed run with:

```bash
.venv/bin/python scripts/plot_one_shot.py runs/one_shot_0s4s_mps \
  --labels EEGNet-17k EEGNet-4k REVE-Base
```

The evaluator reads `data/physionet_mi`. For each participant, it draws one labelled trial per
class from R04/R06 and measures balanced accuracy on all R08/R10/R12/R14 trials of that same
participant. Each of the 20 draws starts from the original linear head. By default, one SGD step
updates its weights and bias. Earlier layers stay frozen in evaluation mode and their outputs are
computed once per trial and checkpoint. Validation selects a learning rate for each model from
0.0001, 0.001 and 0.01, using mean adapted accuracy over 19 people. Test uses the selected rate
on 20 other people. All checkpoints share the support draws and query trials.

`summary.csv` reports mean participant balanced accuracy before/after adaptation (fractions)
and the paired gain in percentage points. Results include the episode keys, predictions by draw,
per-participant scores, validation grid and run configuration. Use a new output path for a new
evaluation. `--help` lists the sampling, adaptation and device settings.
The [published summary and figures](docs/results/one_shot_0s4s_mps/) accompany the experiment log.

### Adaptation of the last layer or the entire model

Use the same three 0–4 s checkpoints and Mac environment as above. Extend the 20-draw head-only
reference, run the paired five-draw comparison and rebuild the figures:

```bash
reve_eeg/.venv/bin/python scripts/eval_one_shot.py --device mps \
  --runs runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0 \
         runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2 \
         data/teachers/physio_mixup_last_ft10/seed0 \
  --rates 0.0001 0.001 0.01 0.03 0.1 --out runs/one_shot_0s4s_mps_wide_head
bash scripts/physionet_few_shot.sh
reve_eeg/.venv/bin/python scripts/eval_few_shot.py --device mps --shots 6 \
  --runs runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0 \
         runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2 \
         data/teachers/physio_mixup_last_ft10/seed0 \
  --out runs/few_shot_0s4s_mps/6shot
.venv/bin/python scripts/plot_few_shot.py runs/few_shot_0s4s_mps \
  --wide-head runs/one_shot_0s4s_mps_wide_head \
  --labels EEGNet-17k EEGNet-4k REVE-Base --out runs/few_shot_0s4s_mps/figures
```

The shell script evaluates one labelled trial per class and automatically extends to two and
three per class if the recorded stopping threshold is unmet. It saves each completed participant
under `runs/few_shot_0s4s_mps/{1,2,3}shot/`; rerunning resumes the same protocol. Use the optional
arguments `OUTPUT_ROOT cpu` for a separate CPU run. The [study report](docs/results/few_shot_0s4s_mps/)
records the selection rule, conditions and interpretation.
The separate 6-shot run uses the largest balanced calibration set available for every participant
under the same early/later run split (24 trials per person).
