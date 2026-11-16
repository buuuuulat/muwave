# Experiment log

Task: PhysioNet-MI (4 classes of motor imagery, 64 channels, 4 s at 200 Hz; 70/19/20 subjects train/val/test).
Goal: distill REVE-Base (69M parameters) into students that are 1000x to 15000x smaller and compare them.
Metric: balanced accuracy, test reported at the best-val checkpoint, mean ± std (sample std) over 3 seeds.

Teacher reference points (`reve_eeg/EXPERIMENTS.md`, test balanced accuracy):

| | test |
|---|---|
| REVE-Base, one model fine-tuned on the whole train split | 0.650 ± 0.002 |
| ensemble of the 15 cross-fitting teachers (5 folds x 3 seeds) | 0.677 |

## Setup

```bash
uv sync                 # add --extra prep on the machine that preprocesses the raw data (needs mne)

# data
D=data/downstream/PhysioNet-MI
mkdir -p $D/raw
curl -L -C - -o $D/eegmmidb.zip https://www.physionet.org/content/eegmmidb/get-zip/1.0.0/
unzip -q $D/eegmmidb.zip -d $D/unzipped
mv "$(dirname "$(find $D/unzipped -type d -name S001 | head -1)")"/* $D/raw/
rm -rf $D/unzipped $D/eegmmidb.zip

# preprocessing: same pipeline and same trial keys as the REVE fork, so the soft labels join by key
uv run --extra prep python scripts/preprocess_physionet_mi.py --raw $D/raw --out $D/processed
```

**Teacher soft labels are not produced in this repo and must be copied by hand** to
`data/downstream/PhysioNet-MI/soft_labels_ens3/` (3 files, under 1 MB):

| file | arrays |
|---|---|
| `train_oof.npz` | `ids` (LMDB keys, e.g. `S001R04-1`), `labels`, `probs` [N, 4]; unused extras: `logits`, `groups` |
| `val_ensemble.npz`, `test_ensemble.npz` | `ids`, `labels`, `probs`; unused extras: `logits`, `teacher_logits` |

Only `train_oof.npz` is needed for training; val/test are used to report how closely a student follows the teacher.
Rows are joined with the dataset by `ids`, and the loader fails if a trial has no label or the labels disagree.

These labels are the average over the three cross-fitting seeds: every train trial has one out-of-fold prediction
per seed, and the mean of the three is less noisy than any of them. They were built from the cross-fitting
outputs of the REVE fork with:

```bash
R=reve_eeg/runs/cross-fitting/runs/cross_fitting   # physio_cf5_mixup_last_ft10_seed{0,1,2}
uv run python scripts/merge_soft_labels.py $R/physio_cf5_mixup_last_ft10_seed{0,1,2} \
  --out data/downstream/PhysioNet-MI/soft_labels_ens3
```

| labels | train OOF acc | train OOF NLL | test ensemble bal. acc |
|---|---|---|---|
| seed 0 / 1 / 2 alone | 0.652 / 0.630 / 0.644 | 0.913 / 0.949 / 0.914 | 0.662 / 0.676 / 0.666 |
| **mean of 3 seeds (`soft_labels_ens3`)** | **0.671** | **0.861** | **0.677** |

`data/downstream/PhysioNet-MI/soft_labels/` holds the labels of seed 1 alone; pass `--soft-labels` to use them.

Check the installation before a long sweep (every configuration, 2 epochs on 256 trials per split, one seed):

```bash
uv run python -m muwave.train --smoke --exp smoke
```

## Students

All in `src/muwave/models/students.py`; `uv run python -m muwave.models.students` prints the table below.
Every student takes the same input as the teacher (64 channels x 800 samples, uV / 100) plus the electrode
coordinates (`src/muwave/montage.json`, from the REVE position bank).

| name | architecture | parameters by position mode |
|---|---|---|
| `eegnet-4k` | EEGNet-8,2 (the paper's default) | none 4,164 · mlp 3,796 |
| `eegnet-17k` | EEGNet-16,4 | none 18,084 · mlp 16,228 |
| `eegnet-68k` | EEGNet-44,4 | none 69,436 · mlp 64,108 |
| `reve-4k` | MiniREVE dim 10, depth 2, 2 heads | none 4,474 · mlp 4,964 · reve 4,554 |
| `reve-17k` | MiniREVE dim 22, depth 2, 2 heads | none 16,174 · mlp 17,060 · reve 16,350 |
| `reve-68k` | MiniREVE dim 32, depth 5, 4 heads | none 68,228 · mlp 69,444 · reve 68,484 |

**EEGNet** (Lawhern et al., 2018) as published: temporal convolution, depthwise spatial convolution with max-norm 1,
separable convolution, linear head with max-norm 0.25, dropout 0.25. Kernels follow the paper's 0.5 s rule, which
at 200 Hz gives 100 and 25 samples (64 and 16 at the paper's 128 Hz). The larger sizes only widen `F1` and `D`.

- `pos=none`: the original, one free spatial weight per channel index.
- `pos=mlp`: the spatial weight of a channel is `MLP(x, y, z)` (3 -> 32 -> F1·D), so a spatial filter is a smooth
  map over the scalp and the model no longer depends on the channel order or count.

An additive positional embedding is not an option for EEGNet: everything before the spatial convolution is linear
in the channels, so the embedding becomes a per-filter constant that BatchNorm removes (verified numerically).

**MiniREVE** is REVE with a smaller width and depth and nothing else changed: 1 s patches with 0.1 s overlap
(4 patches x 64 channels = 256 tokens), linear patch embedding, bias-free pre-RMSNorm transformer with GEGLU
(ratio 2.66), attention pooling with a learned query, linear head.

- `pos=reve`: REVE's own encoding, `LayerNorm(Fourier4D(x, y, z, t) + MLP(x, y, z, t))`.
- `pos=mlp`: a plain MLP (4 -> 32 -> dim) on coordinates scaled to O(1).
- `pos=none`: no encoding. The model sees an unordered bag of patches, so this is the lower bound.

Two deviations from REVE, both forced by the size:

- REVE truncates its list of Fourier frequencies when it is longer than `dim / 2`, which at a small `dim` drops
  the left-right axis entirely. MiniREVE sorts the frequencies from low to high before truncating. At
  `dim = 32` the feature set is exactly REVE's with `freqs = 2` (checked against the REVE code).
- No position noise during training.

The 200-sample linear patch embedding costs `200 · dim` parameters: 44% of `reve-4k`, 9% of `reve-68k`.

## Training recipe

`src/muwave/train.py`, identical for every student:

- loss: cross-entropy against `alpha · teacher_probs + (1 - alpha) · one_hot(label)`. `alpha = 0` (`hard`) is the
  supervised baseline, `alpha = 0.5` (`kd0.5`) the usual distillation mix, `alpha = 1` (`kd1`) the teacher alone.
- AdamW, lr 1e-3, weight decay 0.01 on matrices, batch 64, 100 epochs, 5 warmup epochs then cosine decay,
  gradient clipping at 1.0, fp32, no augmentation (`--mixup` is available).
- checkpoint: best val balanced accuracy; test is only reported.
- every epoch: metrics on a fixed 2,000-trial train subset (eval mode), val and test, for the learning curves.

At start the log must show `train 6300 trials, 70 subjects`, `val 1734 trials, 19 subjects`,
`test 1803 trials, 20 subjects` and `teacher (train_oof.npz): acc 0.671, NLL 0.861`. The loader also checks
that no subject is in two splits.

Devices: `cuda` (default when available) or `cpu`. Do not use `mps`: with torch 2.15 EEGNet's forward pass is
wrong there for batches of 32+ trials (outputs differ from CPU by 0.4), so it silently does not learn.
The dataset lives on the GPU (2 GB); `eegnet-68k` needs a few more GB for activations.

Output of one run, `runs/<exp>/<model>_pos-<pos>_<target>/seed<s>/`: `config.json`, `train.log`, `history.csv`,
`metrics.json` (checkpoint metrics on train/val/test, temperature fitted on val, agreement with the teacher),
`model_best.pt`, `predictions.npz`, `plots/learning_curves.png`, `plots/calibration.png`.
Overfitting shows as train accuracy and confidence going up while val NLL rises.

## 2026-11-16 · `students_v1`: 6 students x position modes x 3 targets, 3 seeds

15 model/position configurations x 3 targets x 3 seeds = 135 runs, one after another on one GPU.

```bash
mkdir -p logs
uv run python -m muwave.train --exp students_v1 \
  --models eegnet-4k eegnet-17k eegnet-68k reve-4k reve-17k reve-68k \
  --pos none mlp reve --alpha 0 0.5 1 --seeds 0 1 2 \
  2>&1 | tee logs/students_v1.log
```

- These values are the defaults, so `uv run python -m muwave.train --exp students_v1` is the same sweep.
  `--pos reve` is skipped for EEGNet.
- Finished runs are skipped: after an interruption, run the same command again. `--overwrite` retrains.
- Seeds are the outer loop, so the whole table exists (with one seed) after a third of the sweep.
- To split the sweep over two GPUs, run the command twice with the same `--exp` and disjoint `--models`
  (and `CUDA_VISIBLE_DEVICES`).
- The table below is printed at the end and saved to `runs/students_v1/summary.md` (also `summary.csv`,
  `summary.png`). Rebuild it at any time: `uv run python -m muwave.summarize runs/students_v1`.

**Results: not run yet.** Paste `runs/students_v1/summary.md` here.

Sanity checks done while writing the code (Mac, 1 seed, 12 epochs, `kd0.5`; not results):

- `reve-17k` on the full data: test 0.578 (`pos=reve`), 0.581 (`pos=mlp`), 0.271 (`pos=none`, chance level as
  expected for a bag of patches).
- `eegnet-4k` on 2,048 train trials of all 70 subjects, CPU: val accuracy 0.52 (`pos=none`), 0.50 (`pos=mlp`).

| model | pos | target | params | seeds | test bal. acc | val bal. acc | train acc | test NLL | T | teacher agr. | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |

Questions this sweep answers:

- Does distillation help at all (`kd0.5`, `kd1` vs `hard`), and does the gain depend on size or architecture?
- EEGNet vs MiniREVE at the same parameter count.
- Do positions matter: `mlp` vs `none` for EEGNet; `reve` vs `mlp` vs `none` for MiniREVE?
- How far the best student is from the teacher (0.650) and from the ensemble (0.677).

## TODO

- [ ] Run `students_v1`, fill in the table, pick the best student.
- [ ] If the students overfit (train acc far above val): `--mixup`, more dropout, fewer epochs.
- [ ] If MiniREVE loses to EEGNet at 4k: the linear embedding of 1 s raw patches is the first suspect, try
      shorter patches or a small convolutional stem.
- [ ] If a small transformer wins: make it causal, so a sliding window only processes the new patches.
