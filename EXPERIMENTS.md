# Experiment log

Distilling REVE-Base (69M parameters) into students of 4k to 68k parameters on PhysioNet-MI
(4 classes of motor imagery, 64 channels, 4 s at 200 Hz, 70/19/20 subjects train/val/test).
Metric: balanced accuracy on test at the best-val checkpoint, mean ± sample std over 3 seeds.

Teachers on test: one fine-tuned REVE-Base 0.650 ± 0.002, ensemble of the 15 cross-fitting teachers 0.677.

> **Caveat (2026-11-20).** On this dataset every student, EEGNet included, decides almost entirely from the
> first second of the trial and the electrodes around the eyes, most likely eye movements toward the cue. Read
> all accuracies below with that in mind: see [What the students look at](#2026-11-20--what-the-students-look-at).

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

Stopped after seeds 0-1 of EEGNet and seed 0 of MiniREVE (1.7 min per EEGNet run, 4 min per MiniREVE run).
Test balanced accuracy, mean over the finished seeds:

| student | pos | params | hard | kd0.5 | kd1 | seeds |
|---|---|---|---|---|---|---|
| `eegnet-4k` | none | 4.2k | 0.598 | 0.613 | 0.616 | 2 |
| `eegnet-4k` | mlp | 3.8k | 0.610 | 0.623 | 0.618 | 2 |
| `eegnet-17k` | none | 18k | 0.604 | 0.632 | **0.644** | 2 |
| `eegnet-17k` | mlp | 16k | 0.623 | 0.637 | 0.634 | 2 |
| `eegnet-68k` | none | 69k | 0.601 | 0.640 | 0.632 | 2 |
| `eegnet-68k` | mlp | 64k | 0.621 | 0.639 | 0.640 | 2 / 1 / 1 |
| `reve-4k` | mlp / reve | 5k | 0.530 / 0.569 | 0.580 / 0.584 | 0.592 / 0.582 | 1 |
| `reve-17k` | mlp / reve | 17k | 0.557 / 0.570 | 0.581 / 0.585 | 0.589 / 0.584 | 1 |
| `reve-68k` | mlp / reve | 68k | 0.540 / 0.556 | 0.570 / 0.587 | 0.584 / 0.600 | 1 |
| `reve-*` | none | | 0.25-0.27 | 0.25-0.27 | 0.26-0.27 | 1 |

The seed std is at most 0.013. 95% CIs below come from a paired bootstrap over the 20 test subjects:

- **EEGNet beats MiniREVE at every size.** `eegnet-17k mlp kd0.5` beats `reve-68k reve kd1` by +0.037
  [+0.013, +0.060]. MiniREVE's val peaks at epochs 10-20, then hard targets push train accuracy to 1.0
  (overfitting). With `kd1` it plateaus at val 0.52-0.53.
- **Distillation helps.** At 17k, KD vs hard: +0.041 [+0.022, +0.062] with `pos=none` and +0.014
  [+0.004, +0.023] with `mlp`. `kd1` caps train accuracy at the teacher's out-of-fold 0.67, so it cannot overfit.
  `kd0.5` and `kd1` are within noise of each other.
- **17k is enough.** 17k beats 4k by +0.014 [+0.003, +0.024]; 68k is no better than 17k (+0.004 [-0.022, +0.023]).
- **Positions.** EEGNet `mlp` vs `none` is within noise once KD is used (−0.008 [−0.026, +0.011] at 17k).
  `mlp` is ahead without KD and at 4k, where it also saves 9% of the parameters. MiniREVE needs an encoding
  (`none` = chance); `reve` vs `mlp` is +0.016 [−0.001, +0.031].
- **Gap to the teachers.** The best students reach 0.64, about 0.01 below one REVE-Base (0.650, 4000x more
  parameters) and 0.04 below the 15-teacher ensemble (0.677; +0.040 [+0.021, +0.060] over `eegnet-17k mlp kd0.5`).
- **Val vs test.** Test is 0.05 above val for every configuration, because the val subjects are harder. The
  ranking agrees (Spearman 0.77 over the EEGNet configurations, 0.95 over all), so val is a valid selector.
  Its top configurations are within 0.01 of each other, though, which is noise.

The CIs above use test, so `students_v1` is exploratory. The configurations for `students_v2` are picked
by val alone, with one rule: the smallest configuration within 0.005 of the best val balanced accuracy.

- EEGNet: the best val is `eegnet-68k mlp hard` with 0.586. Within 0.005 of it are `eegnet-68k mlp kd0.5`
  and `eegnet-17k mlp kd0.5` (0.584), so the rule picks **`eegnet-17k mlp kd0.5`**.
- 4k: four configurations sit within 0.005 at val 0.556-0.561, and v2 covers both position modes.
- MiniREVE: **`reve-4k mlp kd1`** and **`reve-68k reve kd1`** tie at val 0.540 with one seed each, so both go to
  v2.

The recipe stays as it is. EEGNet's val plateaus by epoch 60-80 of the cosine schedule, and the best epochs are
46-85, so 100 epochs is fine. MiniREVE's best epochs are early (10-38), but the checkpoint already captures that.
Its gap is the architecture, not the schedule (see TODO).

## 2026-11-16 · `students_v2`: the selected students, 3 seeds from scratch

These are the configurations for the paper's main table, picked on `students_v1` val by the rule above:

| run | role |
|---|---|
| `eegnet-17k mlp kd0.5` | the best student |
| `eegnet-4k mlp kd0.5` | the smallest good student |
| the same two with `hard` | gain from distillation |
| the same two with `pos=none` (`hard`, `kd0.5`) | gain from the position MLP; `eegnet-4k none hard` is EEGNet-8,2 as published |
| `reve-4k mlp kd1`, `reve-68k reve kd1` | the best small transformers (tied on val) |
| `reve-{4k,17k,68k}`, `mlp` and `reve`, `kd1` | MiniREVE does not gain from size (v1: 0.58-0.60 at every size) |

That is 14 configurations x 3 seeds = 42 runs, about 2 h on one GPU. Same recipe and code as `students_v1`.

```bash
uv run python -m muwave.train --exp students_v2 --models eegnet-4k eegnet-17k --pos none mlp \
  --alpha 0 0.5 --seeds 0 1 2 2>&1 | tee logs/students_v2.log
uv run python -m muwave.train --exp students_v2 --models reve-4k reve-17k reve-68k --pos mlp reve \
  --alpha 1 --seeds 0 1 2 2>&1 | tee -a logs/students_v2.log
uv run python -m muwave.summarize runs/students_v2
uv run python scripts/plot_main_figure.py runs/students_v2   # main_figure (lines) and main_dotplot (rows), .png/.pdf
```

**Results** (2026-11-17). Test balanced accuracy, mean ± std over 3 seeds; val in brackets:

| student | params | `hard` | `kd0.5` |
|---|---|---|---|
| `eegnet-4k` `pos=none` (EEGNet-8,2) | 4.2k | 0.596 ± 0.004 (0.539) | 0.616 ± 0.009 (0.556) |
| `eegnet-4k` `pos=mlp` | 3.8k | 0.619 ± 0.004 (0.556) | 0.626 ± 0.004 (0.561) |
| `eegnet-17k` `pos=none` | 18k | 0.603 ± 0.006 (0.561) | 0.633 ± 0.006 (0.581) |
| `eegnet-17k` `pos=mlp` | 16k | 0.627 ± 0.003 (0.569) | **0.636 ± 0.005** (0.581) |

| student, `kd1` | params | `pos=mlp` | `pos=reve` |
|---|---|---|---|
| `reve-4k` | 5k | 0.585 ± 0.013 (0.535) | 0.591 ± 0.013 (0.540) |
| `reve-17k` | 17k | 0.587 ± 0.005 (0.536) | 0.587 ± 0.005 (0.541) |
| `reve-68k` | 68k | 0.578 ± 0.006 (0.532) | 0.600 ± 0.006 (0.544) |

Teachers: REVE-Base 0.650 ± 0.002, 15-teacher ensemble 0.677. The 95% CIs are a paired bootstrap over the
20 test subjects:

- **Main result.** `eegnet-17k mlp kd0.5` beats EEGNet-8,2 as published (`eegnet-4k none hard`) by +0.040
  [+0.022, +0.059]. At the same size, `eegnet-4k mlp kd0.5` beats it by +0.030 [+0.013, +0.047] with 9% fewer
  parameters. The best student is 0.014 below one REVE-Base, which has 4000x more parameters, and
  +0.042 [+0.023, +0.061] below the ensemble.
- **Distillation and the position MLP do the same job.** Each alone helps:
  - KD with `pos=none`: +0.020 [+0.008, +0.034] at 4k, +0.030 [+0.016, +0.045] at 17k;
  - MLP with `hard`: +0.023 [+0.004, +0.043] at 4k, +0.024 [+0.004, +0.049] at 17k.

  Together they add little: KD on top of the MLP gives +0.007 to +0.008, and the MLP on top of KD gives
  +0.002 to +0.010, both CIs touching 0. Both regularize the spatial filter: with `hard` targets at 17k, the
  MLP lowers train accuracy from 0.78 to 0.71.
- **Size.** 17k vs 4k is +0.010 [+0.000, +0.018] (`mlp kd0.5`). 17k is the best, and 4k gives up only 0.01.
- **MiniREVE does not scale.** With KD it stays at 0.58-0.60 at every size: 68k vs 4k is −0.007 [−0.016, +0.002]
  with `mlp` and +0.008 [−0.000, +0.016] with `reve`. Its best, `reve-68k reve kd1` (0.600), only matches
  EEGNet-8,2 without KD (difference −0.004 [−0.029, +0.021]). EEGNet beats it at the same size and best
  recipe: +0.034 [+0.016, +0.051] at 4k. REVE's encoding beats the MLP only at 68k: +0.022 [+0.014, +0.030].
- **Reproducible.** The same configurations retrained from scratch match `students_v1` within 0.01; for
  example, `eegnet-17k mlp kd0.5` gave 0.637 in v1 and 0.636 in v2.

## 2026-11-20 · What the students look at

No training: the `students_v2` checkpoints on the test split (CPU, a few minutes).

```bash
uv run python scripts/plot_pooling_attention.py runs/students_v2   # -> runs/students_v2/pooling_attention.png
uv run python scripts/check_input_reliance.py runs/students_v2     # prints the two tables below
```

**MiniREVE's attention pooling.** The best MiniREVE, `reve-68k reve kd1`, effectively uses 16-36 of its 256
tokens. 89-93% of the pooling weight sits on the first 1 s patch, on F7, FT7, T9, F8, FT8 and T10. The map is
the same on all three seeds (correlation 0.93-0.98). The smaller MiniREVEs are more diffuse and differ between
seeds (39-241 tokens used), with the same electrodes and patch wherever they do concentrate.

**Occlusion.** Pooling weights are read after the transformer has mixed the tokens, so the direct test is to
swap a part of every test trial with the same part of a random other test trial. Test balanced accuracy, mean
over 3 seeds (chance 0.25):

| run | intact | 0-1 s swapped | 1-4 s swapped | 11 rim electrodes swapped | 11 motor electrodes swapped |
|---|---|---|---|---|---|
| `eegnet-4k none hard` (EEGNet-8,2) | 0.596 | 0.264 | 0.577 | 0.320 | 0.564 |
| `eegnet-4k none kd0.5` | 0.616 | 0.260 | 0.597 | 0.310 | 0.593 |
| `eegnet-4k mlp hard` | 0.619 | 0.261 | 0.590 | 0.272 | 0.435 |
| `eegnet-4k mlp kd0.5` | 0.626 | 0.259 | 0.603 | 0.285 | 0.425 |
| `eegnet-17k none hard` | 0.603 | 0.272 | 0.555 | 0.348 | 0.530 |
| `eegnet-17k none kd0.5` | 0.633 | 0.268 | 0.591 | 0.336 | 0.568 |
| `eegnet-17k mlp hard` | 0.627 | 0.266 | 0.598 | 0.333 | 0.585 |
| `eegnet-17k mlp kd0.5` (the best student) | 0.636 | 0.262 | 0.599 | 0.334 | 0.587 |
| `reve-4k mlp kd1` | 0.585 | 0.244 | 0.583 | 0.333 | 0.584 |
| `reve-4k reve kd1` | 0.591 | 0.246 | 0.583 | 0.306 | 0.589 |
| `reve-17k mlp kd1` | 0.587 | 0.242 | 0.584 | 0.334 | 0.582 |
| `reve-17k reve kd1` | 0.587 | 0.251 | 0.593 | 0.304 | 0.590 |
| `reve-68k mlp kd1` | 0.578 | 0.239 | 0.576 | 0.325 | 0.576 |
| `reve-68k reve kd1` | 0.600 | 0.244 | 0.588 | 0.290 | 0.598 |

Rim: FP1, Fpz, FP2, AF7, AF8, F7, F8, FT7, FT8, T9, T10. Motor: FC3, FC4, C5, C3, C1, Cz, C2, C4, C6, CP3, CP4.

**The raw trials.** F8 − F7, mean over the test trials of a class, in µV. Trials start at the cue (`tmin=0`):

| class | 0-1 s | 1-4 s |
|---|---|---|
| left fist | −20.4 | +2.2 |
| right fist | +18.8 | −1.8 |
| both fists | +0.5 | −0.1 |
| both feet | +0.3 | +0.4 |

The sign of that one number in the first second separates left from right fist with accuracy 0.762.

- **Every model follows the first second.** With the first second swapped, all 14 configurations fall to chance
  (0.24-0.27). With the other three seconds swapped, they lose 0.00-0.05.
- **Every model follows the rim electrodes.** Swapping 11 of the 64 electrodes brings accuracy to 0.27-0.35.
  Swapping 11 motor electrodes costs MiniREVE nothing and EEGNet 0.02-0.07. The exception is `eegnet-4k mlp`
  (−0.19 to −0.20), which is not about motor imagery: see the same-class control below.
- **Same-class control** (`--same-class`: the other trial has the same class, so the swapped part keeps its
  class information and only stops belonging to the same recording as the rest).
  - Time windows: every configuration stays within 0.03 of intact.
  - MiniREVE and EEGNet `pos=none`: rim 0.56-0.63, motor 0.56-0.61, close to intact. Their falls in the table
    above are the class information of the swapped electrodes.
  - EEGNet `pos=mlp` stays broken: `eegnet-4k mlp` gives 0.33-0.35 (rim) and 0.44 (motor), `eegnet-17k mlp`
    0.50-0.51 (rim). The MLP makes the filters smooth gradients across the whole head, which need all
    electrodes from the same recording. One-off checks, not in the script: a linear function of xyz explains
    40-90% of a filter's weight variance (2-6% with free weights), the motor group holds 14-17% of the weight
    energy (uniform is 17%), and swapping 11 posterior electrodes hurts `eegnet-4k mlp` more (0.37) than
    the motor ones.
  - So for `pos=mlp` the two electrode columns overstate the reliance on those electrodes; the time columns
    hold. To check later: an `mlp` EEGNet may be more sensitive to one bad channel.
- **The likely cause is eye movement toward the cue.** In PhysioNet-MI the target appears on the left, right,
  top or bottom of the screen. A ±20 µV shift of opposite sign at F7 and F8 that lasts one second is what a
  horizontal saccade looks like. This is an interpretation: the dataset has no EOG channel to confirm it.
- **EEGNet is no more physiological than MiniREVE here.** It uses the motor electrodes a little more, but it
  also drops to chance without the first second.
- **Limits.** The swap gives the part the class of another trial, so the test shows what a model relies on, not
  whether the rest of the trial holds motor-imagery information. That needs students trained without the first
  second or the rim electrodes. The REVE teachers were not tested (no checkpoints here); EEGNet shows the same
  pattern when trained on the true labels alone, so the cue is in the data, not only in the teacher.

## 2026-11-21 · Retraining on 1–4 s after the cue

**Planned experiment.** Train and evaluate on samples `[200:800]` of the original 200 Hz epochs. The crop
happens after the original continuous filtering and resampling, before writing the teacher LMDB. This keeps
trial IDs, all 64 channels and the 70/19/20 subject split comparable with `students_v2`. Each model receives
600 samples. Eye activity lasting beyond 1 s and filter transients can still contribute to the retained signal.

**Server setup.** Run from the updated MuWave project on Linux x86-64 with an NVIDIA GPU, a driver compatible
with the locked PyTorch builds, Bash, `uv`, `git`, `curl`, `flock` and `tar`. The server needs access to the
REVE fork on GitHub, PhysioNet, PyPI and the Hugging Face repositories `brain-bzh/reve-base` and
`brain-bzh/reve-positions`. Supply an authorized `HF_TOKEN` or an existing Hugging Face login for the weights.
Allow space for two Python environments, the EDFs, the LMDB, 15 checkpoints and the downloadable bundle.
To copy the current working tree's code from the Mac to an existing server project directory:

```bash
rsync -avR --exclude '__pycache__' .python-version pyproject.toml uv.lock README.md EXPERIMENTS.md src/ scripts/ USER@GPU:/path/to/muwave/
```

**1. Prepare data and train the teachers** on the server.

```bash
bash scripts/physionet_1s4s.sh teachers
```

The script downloads and checksum-verifies the six imagery EDFs for every subject, reusing existing files.
It builds `data/source/processed_1s4s/` and checks the original split sizes of 6,300/1,734/1,803 trials.
The pinned REVE fork trains from pretrained REVE-Base with the original recipe (linear probing up to 20 epochs,
fine-tuning up to 10, mixup in both stages, attention pooling on the last encoder layer). Each seed (0, 1, 2) fits five
teachers grouped by training subject. Validation balanced accuracy selects the checkpoint. Each training trial
receives an out-of-fold prediction per seed. Temperature is fitted on the out-of-fold logits within each seed.
Validation and test receive the mean probabilities over folds and seeds.

The command stops after writing `runs/physionet_1s4s_teachers.tar`. The archive contains both directories below.

- `runs/teachers_1s4s/seed{0,1,2}/` with the five checkpoints per seed, fold assignments, resolved configs,
  logs, plots and keyed probabilities.
- `data/physionet_mi_1s4s/` with the three student splits and their new targets. Start the review with
  `README.md` here for out-of-fold, validation and test balanced accuracy, NLL and confidence per seed and
  for their mean. Chance balanced accuracy is 0.25. The 0–4 s ensemble reached 0.677 on test.

To retrieve the bundle on the Mac, run `rsync -avP USER@GPU:/path/to/muwave/runs/physionet_1s4s_teachers.tar ./`.
On another server with the updated code, extract the bundle in the project root with
`tar -xf /path/to/physionet_1s4s_teachers.tar` before stage 2. Rerunning stage 1 on the training server skips
finished teacher seeds and restarts an interrupted seed.

**2. Train the students** after reviewing the teacher results.

```bash
bash scripts/physionet_1s4s.sh students
```

The sweep repeats the 14 configurations in `students_v2`, with seeds 0, 1, 2 (42 runs). EEGNet 4k/17k uses
`none` and `mlp`, each with hard targets and KD 0.5. MiniREVE 4k/17k/68k uses `mlp` and `reve` with KD 1.
EEGNet's flattened classifier is smaller on 600 samples. The run configs record the actual parameter counts.
Find the tables and figures in `runs/students_v2_1s4s/`. Their teacher reference is the measured 1–4 s ensemble.

## TODO

- [x] Run `students_v2`, fill in its table.
- [ ] Review the 1–4 s teachers, then run the matched student comparison. Other possible controls include
      removing rim electrodes and adding other datasets.
- [ ] Requested comparison, `students_v3`, on hold until the decision above:
  - a bigger MiniREVE: dim 64, depth 6, 4 heads, FF 128 (260k parameters, 4x `reve-68k`). "Less FF, more
    layers" at the current budget would be dim 32, depth 8, FF 32 (65k);
  - a combined model: a pretrained, frozen MiniREVE gates EEGNet's channels. An MLP maps its pooled vector to
    one multiplier per temporal filter, per spatial filter and per separable filter; the flattened input of the
    head stays as it is. EEGNet and the MLP are trained with `kd0.5`;
  - controls: EEGNet gated by its own features (a squeeze-and-excitation block), and the same total size.
- [ ] MiniREVE has no early spatial filtering (1 s raw patches are embedded per channel). A convolutional
      temporal + spatial stem or `--mixup` may help, once the benchmark question is settled.
- [ ] If a small transformer gets close to EEGNet: make it causal, so a sliding window only processes the new
      patches.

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
