# Experiment log

Distilling REVE-Base (69M parameters) into students of 4k to 68k parameters on PhysioNet-MI
(4 classes of motor imagery, 64 channels, 4 s at 200 Hz, 70/19/20 subjects train/val/test).
Metric: balanced accuracy on test at the best-val checkpoint, mean ± sample std over 3 seeds.

Teachers on test: one fine-tuned REVE-Base 0.650 ± 0.002, ensemble of the 15 cross-fitting teachers 0.677.

## Setup

The training machine needs the code and one data folder, `data/physionet_mi/` (1.9 GB, described in its
`README.md`). It is built on the Mac, see [Rebuilding the data](#rebuilding-the-data).

```bash
rsync -avP data/physionet_mi <server>:<path-to>/muwave/data/    # on the Mac
uv sync                                                         # on the server
uv run python -m muwave.train --smoke --exp smoke               # every configuration, 2 epochs on 256 trials
```

## Students

`src/muwave/models/students.py`; `uv run python -m muwave.models.students` prints the exact parameter counts.

| name | architecture | parameters |
|---|---|---|
| `eegnet-4k` / `-17k` / `-68k` | EEGNet-8,2 (the paper's) / 16,4 / 44,4 | 4.2k / 18k / 69k |
| `reve-4k` / `-17k` / `-68k` | MiniREVE: dim 10, depth 2 / dim 22, depth 2 / dim 32, depth 5 | 4.6k / 16k / 68k |

Position modes (`--pos`):

- `none`: EEGNet as published (free spatial weights per channel); MiniREVE without any encoding, which makes it
  an unordered bag of patches and the lower bound.
- `mlp`: EEGNet's spatial filter weights are generated from the electrode coordinates, `w = MLP(x, y, z)`;
  MiniREVE adds `MLP(x, y, z, t)` to the tokens.
- `reve` (MiniREVE only): REVE's own `LayerNorm(Fourier4D + MLP)`.

## Training

`src/muwave/train.py`, the same recipe for every student:

- loss: cross-entropy against `alpha · teacher + (1 - alpha) · one_hot(label)`; targets `hard` (alpha 0, the
  baseline without distillation), `kd0.5`, `kd1` (teacher labels only).
- AdamW, lr 1e-3, weight decay 0.01, batch 64, 100 epochs (5 warmup, then cosine), gradient clipping 1.0.
- checkpoint at the best val balanced accuracy; test is only reported.
- device `cuda` or `cpu`. Not `mps`: EEGNet's outputs are wrong there for batches of 32+ trials (torch 2.15).

Each run writes `runs/<exp>/<model>_pos-<pos>_<target>/seed<s>/`: `config.json`, `train.log`, `history.csv`,
`metrics.json`, `model_best.pt`, `predictions.npz`, `plots/{learning_curves,calibration}.png`.

## 2026-11-16 · `students_v1`

6 students x position modes x 3 targets x 3 seeds = 135 runs, one after another on one GPU.

```bash
mkdir -p logs
uv run python -m muwave.train --exp students_v1 \
  --models eegnet-4k eegnet-17k eegnet-68k reve-4k reve-17k reve-68k \
  --pos none mlp reve --alpha 0 0.5 1 --seeds 0 1 2 \
  2>&1 | tee logs/students_v1.log
```

- Interrupted? Run the same command again: finished runs are skipped.
- Two GPUs: run it twice with the same `--exp` and disjoint `--models`.
- The table is printed at the end and saved as `runs/students_v1/summary.md` (plus `.csv`, `.png`);
  `uv run python -m muwave.summarize runs/students_v1` rebuilds it at any time.

**Results: not run yet.** Paste `runs/students_v1/summary.md` here.

Sanity checks on the Mac (1 seed, 12 epochs, `kd0.5`; not results): `reve-17k` reaches test 0.58 with `pos=reve`
or `mlp` and stays at chance (0.27) with `pos=none`; `eegnet-4k` reaches val 0.52 on a third of the train split.

## TODO

- [ ] Run `students_v1`, fill in the table, pick the best student.
- [ ] If the students overfit: `--mixup`, more dropout, fewer epochs.
- [ ] If MiniREVE loses at 4k: its linear embedding of 1 s raw patches takes 44% of the parameters; try shorter
      patches or a small convolutional stem.
- [ ] If a small transformer wins: make it causal, so a sliding window only processes the new patches.

## Rebuilding the data

Only needed to recreate `data/physionet_mi/` from scratch. Everything it is built from lives in `data/source/`:

| folder | content | made by |
|---|---|---|
| `data/source/raw/` | PhysioNet eegmmidb EDF files | download below |
| `data/source/processed/` | LMDB of preprocessed trials | `scripts/preprocess_physionet_mi.py` |
| `data/source/teacher_labels/seed{0,1,2}/` | soft labels of the three cross-fitting runs | REVE fork, `dt_cross_fitting.py` |

```bash
S=data/source
curl -L -C - -o $S/eegmmidb.zip https://www.physionet.org/content/eegmmidb/get-zip/1.0.0/
unzip -q $S/eegmmidb.zip -d $S/unzipped
mkdir -p $S/raw && mv "$(dirname "$(find $S/unzipped -type d -name S001 | head -1)")"/* $S/raw/
rm -rf $S/unzipped $S/eegmmidb.zip

uv run --extra prep python scripts/preprocess_physionet_mi.py --raw $S/raw --out $S/processed
uv run --extra prep python scripts/build_dataset.py   # trials + teacher labels (mean of seeds) -> data/physionet_mi/
```

`data/teachers/` is an archive of the teacher runs (checkpoints, logs, plots); no code reads it.
