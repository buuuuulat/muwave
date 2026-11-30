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

## 2026-11-22 · Full-training-set REVE-Base on 1–4 s

**Question.** How much of the full-size model's validation and test performance survives retraining after cropping the cue second?
Use the selected `physio_mixup_last_ft10` recipe in the REVE fork at `8e9ecf5`. Run three independent models
from pretrained REVE-Base, seeds 0, 1 and 2. Each sees all 70 training subjects. Cross-fitting and distillation
are separate experiments awaiting review.

**Run plan**

1. Prepare `data/source/processed_1s4s` from checksum-verified imagery EDFs. Check the actual LMDB keys for
   subjects S001–070 / S071–089 / S090–109, 6300 / 1734 / 1803 trials and 64 × 600 samples at 200 Hz.
2. Use the fork's single-model `src/dt.py` in tmux with `task=physio`, the absolute cropped LMDB path,
   `task.duration=3`, `training_mode=lp+ft`, LP and FT mixup, `task.classifier.pooling=last` and
   `task.fine_tuning.n_epochs=10`. Keep batch 32, LR 1e-4, weight decay 0.01, LP up to 20 epochs and stage
   head dropout 0.1 / 0.5. Use the best FT checkpoint by validation balanced accuracy.
3. Run `src/training_plots.py` on each checkpoint as before, over all trials. Record accuracy, balanced
   accuracy, NLL, ECE and confidence, with temperature fitted on validation. Compare balanced accuracy by
   paired seed and as mean ± sample SD. Four-class chance is 0.25.
4. Keep the launcher, split audit, logs, Hydra configs, checkpoints, plots and metrics together under
   `runs/reve_full_1s4s/` on the pod. Send stage notifications to the configured ntfy topic.

**Completed on RTX 4090.** All 654 EDFs passed release checksum verification. For each split, the SHA-256
of the sorted trial IDs and class labels matched the archived 0–4 s student dataset. The split audit also
checked every signal for finite values and shape 64 × 600. All three seeds finished full train/val/test
evaluation. The selected zero-based FT epochs were 9, 7 and 8.

Balanced accuracy from each checkpoint, paired with `data/teachers/physio_mixup_last_ft10/seed*/plots/summary.json`.
The last row gives the mean and sample SD across seeds.

| Seed | Val 0–4 s | Val 1–4 s | Test 0–4 s | Test 1–4 s | Paired test change |
|---|---:|---:|---:|---:|---:|
| 0 | 0.6084 | 0.4170 | 0.6517 | 0.4482 | −0.2035 |
| 1 | 0.6002 | 0.4118 | 0.6517 | 0.4439 | −0.2078 |
| 2 | 0.5969 | 0.4097 | 0.6475 | 0.4349 | −0.2126 |
| Mean ± SD | 0.6018 ± 0.0059 | 0.4128 ± 0.0037 | 0.6503 ± 0.0024 | 0.4423 ± 0.0068 | −0.2080 ± 0.0046 |

All three retrained models retained above-chance performance on unseen subjects. Removing the cue second
cost 20.8 percentage points on test. The crop alone cannot distinguish motor imagery from later eye activity
or filter transients. Mean train balanced accuracy on 1–4 s was 0.7482 (0–4 s: 0.8945).
The cropped models were overconfident on unseen subjects. Validation-fitted temperatures of 2.070, 1.829 and
2.351 reduced mean test NLL from 1.3065 to 1.2399 and ECE from 0.1367 to 0.0323.

**Server artifacts.** `/workspace/muwave/runs/reve_full_1s4s/` (1.6 GiB) holds `comparison.md`,
`splits.json`, the executed scripts and `seed{0,1,2}/` with the best/final checkpoints, Hydra configs,
logs, history, calibration plots and full metrics in `plots/summary.json`. The reusable cropped LMDB is at
`/workspace/muwave/data/source/processed_1s4s/` (2.9 GiB). The full-data checkpoints serve as single-model
baselines. Future cross-fitting starts each fold from pretrained REVE-Base.

## 2026-11-25 · Equal-length windows for full REVE and supervised EEGNet

**Completed on RunPod.** The primary comparisons are the change in full REVE balanced accuracy
when shifting the window and the REVE minus EEGNet gap on the shifted window. Train both models on both
windows with seeds 0, 1 and 2 (12 fits). Use four classes, 64 electrodes and 800 actual EEG samples at 200 Hz
throughout. Each model trains and evaluates on its assigned window. Keep the protocols fixed across seeds
and windows. Chance balanced accuracy is 25%.

Trocellier et al. held duration constant and shifted by 0.5 s on Dreyer2023 and Lee2019. Here the shift is
1 s to match our earlier crop. The windows share the exact same three seconds of continuous EEG. The shift
exchanges the cue-onset second for the fifth second. A drop establishes a timing effect at fixed input length.
Visual responses, eye movements, motor imagery and the transition to rest can all contribute.
[Paper, section 2.2 and discussion](https://www.frontiersin.org/journals/neuroergonomics/articles/10.3389/fnrgo.2026.1804143/pdf).

**Paired cohort.** Download and SHA256-verify the six imagery runs for each of the 109 participants from
[PhysioNet EEGMMIDB v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/). Filter the continuous EDF exactly
as before (average reference, 0.3 Hz high-pass, 60 Hz notch, resample to 200 Hz). Use the T1/T2 cue as time
zero and its original four-class label for both windows. Extract samples `[0:800]` and `[200:1000]` from
that cue in the same recording, allowing transition into T0. A cue is eligible only if its whole five-second
span fits in the recording and contains no subsequent task cue. Keep original cue indices, class labels and
subject partitions. Write the same ordered IDs to both LMDBs.

The local annotation inventory covers all 654 imagery EDFs. One test cue already ends too close to EOF for
the historical four-second window. Another 623 previously eligible trials lack a full fifth second, all at
recording boundaries. The following counts are the target for **both** windows.

| Split | Subjects | Earlier 0–4 s trials | Paired trials | Excluded from earlier trials |
|---|---|---:|---:|---:|
| Train | S001–070 | 6,300 | 5,892 | 408 |
| Validation | S071–089 | 1,734 | 1,626 | 108 |
| Test | S090–109 | 1,803 | 1,696 | 107 |

Among 9,214 pairs, 8,902 have a T0 onset before +5 s (usually at +4.1 s). The manifest records the cue
duration, next rest and task onsets, EDF length and the inclusion decision per trial. Archived 0–4 s
and 1–4 s scores describe the larger historical cohort. Retraining the 0–4 s arm supplies the matched baseline.

**Models and decision.** Full pretrained REVE-Base, 69M parameters, one model per seed and window, all 70
training participants. Use the pinned fork and the `physio_mixup_last_ft10` recipe above, now with
`task.duration=4`. For the small comparator, fix `eegnet-17k`, `pos=mlp`, hard labels, the strongest
supervised EEGNet on students_v2 validation. Use its original batch 64, AdamW, LR 1e-3, 100 epochs with
five warmup epochs and cosine decay. Both trainers consume the same LMDB and select by validation balanced
accuracy (REVE selects in the fine-tuning stage). The fork evaluates the best checkpoint over train,
validation and test, with temperature fitted on validation. Report every seed, its paired differences and
sample SD. The report also gives 95% percentile intervals for the mean differences by resampling whole
subjects 10,000 times with the same draw for each arm and all three fixed seeds.
If the interpretation hinges on the rest transition, a follow-up can compare equally long `[0,3)` and
`[1,4)` windows within the annotated task on the same eligible trials.

The shifted-window model gap measures the fine-tuned teacher's accuracy advantage over the supervised EEGNet.
Any regularization benefit from the teacher's soft targets requires a separate comparison between hard-label
EEGNet and the same EEGNet using subject-wise out-of-fold teacher targets.

**Run on Linux.** Use a CUDA GPU (e.g. RTX 4090), a driver supporting the locked EEGNet CUDA 13.2 and
REVE CUDA 12.8 builds, Bash, tmux, uv, Git, curl, flock, sha256sum and tar. Allow about 60 GiB of free
space for the two environments, caches, EDFs, paired LMDBs and checkpoints. Hugging Face access to
`brain-bzh/reve-base` and `brain-bzh/reve-positions` is required. Configure an authorized `HF_TOKEN`
on the pod or use its existing login. For an unpublished working tree, transfer the small source bundle
from the Mac (from the MuWave project root).

```bash
mkdir -p runs
git -C reve_eeg bundle create ../runs/reve_eeg.bundle HEAD
COPYFILE_DISABLE=1 tar --exclude='__pycache__' -czf runs/muwave_paired_source.tar.gz \
    .python-version pyproject.toml uv.lock README.md EXPERIMENTS.md src scripts runs/reve_eeg.bundle
runpodctl send runs/muwave_paired_source.tar.gz
```

On the pod, create and enter `/workspace/muwave` and run the exact receive command printed on the Mac.
After receiving the archive there:

```bash
tar -xzf muwave_paired_source.tar.gz
tmux -L mi-paired new-session -d -s experiment -c "$PWD" \
    'NTFY_TOPIC=reve_second_train_04132789 bash scripts/physionet_paired_windows.sh all'
```

The dedicated tmux server inherits the launching shell's credentials on first start. Attach with
`tmux -L mi-paired attach -t experiment` or inspect `runs/physionet_mi_paired_0s4s_1s5s/pipeline.log`.
The launcher supports `prepare` and `train` separately. Repeating `all` verifies the cached pair and skips
completed fits. REVE stdout and evaluation logs are in each seed directory. Set `NTFY_TOPIC` for progress
and failure notifications. Prepare writes reusable paired training data under `data/source/paired_0s4s_1s5s/`.

**Retrieve the reviewed export.** Read `README.md` at the root, then `results/comparison.md`. The folder
contains the 12 fits, keyed predictions, figures, audit, trial manifest, preprocessing code and lockfiles.
Use `bash repro/prepare_data.sh NEW_PROJECT_DIRECTORY` on Linux to download the imagery EDFs and build both LMDBs.

```bash
runpodctl send /workspace/muwave/exports/physionet_mi_reve_eegnet_0s4s_vs_1s5s
```

Run the printed receive command from the Mac's MuWave `runs/` directory.

**Results.** All twelve original fits and the separate seed 2 repeat completed training and evaluation. Balanced accuracy in percent,
mean ± sample SD over the three seeds, on the paired cohort above:

| Model | Val 0–4 s | Val 1–5 s | Test 0–4 s | Test 1–5 s | Paired test change (pp) |
|---|---:|---:|---:|---:|---:|
| Full REVE (original runs) | 60.12 ± 0.62 | 38.43 ± 11.50 | 65.13 ± 0.88 | 39.84 ± 12.51 | −25.29 |
| Full REVE (seed 2 repeat at 1–5 s) | 60.12 ± 0.62 | 44.49 ± 1.69 | 65.13 ± 0.88 | 45.88 ± 2.96 | −19.25 |
| Supervised EEGNet-17k MLP | 57.19 ± 0.83 | 47.95 ± 0.46 | 61.35 ± 0.29 | 46.66 ± 0.61 | −14.69 |

All six model/seed pairs lost accuracy after the one-second shift at fixed duration. On the shifted
window REVE minus EEGNet was +1.97, −1.45 and −20.99 pp on test across seeds. REVE seed 2 selected
fine-tuning epoch 0 and assigned 1,682 of the 1,696 test trials to class 3 (25.65% test balanced
accuracy). This seed drives much of the average gap. The paired test gap averaged −6.82 pp, with a
95% subject-bootstrap interval of [−10.35, −3.16] pp conditional on these three seeds.

All six EEGNet fits ran 100 epochs and all six REVE fits completed 10 full fine-tuning epochs. Linear
probing stopped by its configured patience at seven epochs for shifted-window REVE seeds 1 and 2.
The export audit loaded all 18 checkpoints and reproduced every reported validation and test balanced
accuracy from the saved trial-level predictions.

Post-hoc, retaining only seeds 0 and 1 for both models, mean test balanced accuracy was 65.14% versus
61.33% (REVE versus EEGNet) at 0–4 s and 46.94% versus 46.67% at 1–5 s. The shifted-window gap was
+0.26 pp on test and −3.17 pp on validation. The three-seed result above includes the completed seed 2.

**Same-seed repeat on the 1–5 s window.** We retrained REVE from the same pretrained weights
with seed 2 and the same saved configuration. Both attempts completed 7 head-training and 10 fine-tuning
epochs. The best validation checkpoint moved from epoch 0 to epoch 8 (zero-based).
Validation balanced accuracy rose from 25.24% to 43.43%, and test balanced accuracy from 25.65% to
43.78%. The repeat predicted both feet on 618 of the same 1,696 test trials, down from 1,682.
The seed-2 test gap to EEGNet (46.65%) narrowed from 20.99 to 2.87 pp. REVE was still 21.32 pp
below its own seed-2 result at 0–4 s (65.10%). As a sensitivity check, substituting the repeat for the
first attempt gives REVE 45.88 ± 2.96% on the shifted-window test across seeds 0–2, versus EEGNet
46.66 ± 0.61%. The reported primary three-seed comparison uses the original attempts.

## 2026-11-26 · One-shot adaptation on 0–4 s

**Question.** Does updating a trained classifier with four labelled trials from a new participant
improve accuracy on later recordings from that participant? We used the original 0–4 s cohort,
the coordinate-filter EEGNets distilled with `kd0.5`, and a single full REVE-Base.
For each selected configuration, the checkpoint seed had the highest archived validation BA.

For each person, each of 20 draws supplies one trial per class from R04/R06. The same later runs
(R08/R10/R12/R14) supply the query trials for every draw, checkpoint and before/after comparison.
We reset the last linear layer for each draw, take one SGD step and keep the rest of the model frozen.
All three models selected LR 0.0001 from 0.0001, 0.001 and 0.01 on validation (19 people, 1,156 queries).
Test covers 20 other people and 1,201 queries. Average balanced accuracy across draws within each person,
then across people. The MPS feature pass and CPU head updates took 80.6 s end to end on an Apple M3 Pro.

| Checkpoint | Val before → after (%) | Test before → after (%) | Test gain (pp), 95% CI | People improved / unchanged / declined |
|---|---:|---:|---:|---:|
| EEGNet-17k KD, seed 0 | 58.31 → 58.34 | 62.27 → 62.29 | +0.02 [−0.10, +0.15] | 2 / 17 / 1 |
| EEGNet-4k KD, seed 2 | 55.11 → 55.12 | 61.43 → 61.47 | +0.04 [−0.01, +0.13] | 1 / 18 / 1 |
| Full REVE, seed 0 | 59.21 → 59.26 | 63.21 → 63.26 | +0.05 [0.00, +0.14] | 3 / 17 / 0 |

Intervals are percentile estimates from 10,000 paired resamples of the 20 test participants, conditional
on the selected checkpoints and calibration draws. Gains use unrounded scores. The chosen step changed
only 28, 26 and 47 class decisions respectively out of 24,020 query/draw predictions per model.
Both larger steps scored below the chosen step on validation for every model. This protocol produced
little average benefit. The KD comparison with a hard-label student after adaptation is still open.
The original window includes the cue onset, and the evaluation uses later runs and equal person weights.

We verified subject/run separation, the four labels in every support set, the validation choice and
every reported score from saved query predictions. Both EEGNets reproduced all CPU query predictions
on MPS before and after adaptation. Relative to the historical EEGNet predictions, both backends
differed on one validation query for EEGNet-4k and agreed on every baseline test query.
[Commands](README.md#one-shot-evaluation-on-the-mac-04-s) ·
[Val/test summary](docs/results/one_shot_0s4s_mps/summary.csv) ·
[Test gain intervals](docs/results/one_shot_0s4s_mps/test_gains.csv) ·
[Balanced accuracy (PDF)](docs/results/one_shot_0s4s_mps/balanced_accuracy.pdf) ·
[Participant gains (PDF)](docs/results/one_shot_0s4s_mps/participant_gains.pdf)

## 2026-11-26 · Larger adaptation rates and all-weight updates, 1–3 shots per class

The earlier 20-draw head-only experiment was repeated with two additional SGD learning rates,
0.03 and 0.1. The original three validation scores reproduced exactly for each checkpoint.
At 0.1, validation BA fell to 42.09% (EEGNet-17k KD), 40.96% (EEGNet-4k KD) and 35.46% (REVE).

On five shared draws per person we compared the same one-step adaptation of the last linear
layer versus all model weights. For one shot per class, every checkpoint selected 0.0001 on
validation for both scopes. Whole-model test gains were +0.11, −0.22 and +0.06 pp for EEGNet-17k,
EEGNet-4k and REVE, respectively. No selected comparison satisfied the prespecified continuation
rule's threshold for benefit (at least +1 pp with the paired 95% lower bound above zero).
We therefore ran two and three trials per class, nesting the early trials within each draw.

| Model | Scope | 1-shot test gain (pp) | 2-shot | 3-shot |
|---|---|---:|---:|---:|
| EEGNet-17k KD | Head | +0.07 | +0.03 | 0.00 |
| EEGNet-17k KD | All weights | +0.11 | +0.03 | +0.09 |
| EEGNet-4k KD | Head | +0.02 | +0.10 | +0.07 |
| EEGNet-4k KD | All weights | −0.22 | −0.16 | −0.15 |
| REVE-Base | Head | +0.07 | +0.43 | +0.52 |
| REVE-Base | All weights | +0.06 | +0.11 | +0.07 |

The largest gain was REVE's last layer at three shots (63.21% to 63.72%, CI for gain
[−0.28, +1.38] pp). All-weight adaptation continued to select the smallest positive rate for
every checkpoint. Large rates hurt head-only performance on both validation and test. This
study uses the original 0–4 s cue window and one selected checkpoint per model.
[Study report, rate curves, test intervals and CSVs](docs/results/few_shot_0s4s_mps/README.md)

## 2026-11-26 · Six calibration trials per class on the same 0–4 s cohort

For the three selected checkpoints, extend each of the five 3-shot support sets to six distinct
trials per class from R04/R06 (24 trials per draw). Six is the maximum for the whole cohort.
The later query keys, participant split, one SGD update, rate grid and validation selection
match the 1–3-shot experiment. Test BA equally weights the 20 subjects (1,201 query trials).

| Checkpoint | Before (%) | Head LR | Head after (%) | Gain (pp) | Full LR | All weights after (%) | Gain (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EEGNet-17k KD | 62.27 | 0.0001 | 62.32 | +0.05 | 0.0001 | 62.30 | +0.03 |
| EEGNet-4k KD | 61.43 | 0.001 | 61.60 | +0.17 | 0.0001 | 61.27 | −0.16 |
| Single REVE-Base | 63.21 | 0.01 | 64.15 | +0.94 | 0.01 | 63.38 | +0.18 |

REVE's last layer gave the largest gain over baseline. Its pointwise 95% subject-bootstrap
interval was [+0.02, +2.04] pp. The gain over three shots was +0.42 pp [−0.11, +0.94].
Updating all REVE weights had a wider interval (−1.13 to +1.60 pp versus baseline).
[Full report, figures and aggregate results](docs/results/few_shot_0s4s_mps/README.md)

## 2026-11-30 — ESP32-S3 inference on the selected 0–4 s EEGNets

The deployment experiment measures single-window latency and memory for the validation-selected EEGNet-4k (seed 2) and EEGNet-17k (seed 0), both with position MLP and KD 0.5. The ESP32-S3 rev 0.2 runs at 240 MHz. Each model sees the same four validation windows from S071, one per class. Five measurements per window follow a warm-up. Input is preloaded in PSRAM.

The FP32 baseline took 135.54 ms and 573.66 ms median per window respectively, with 16,416 and 54,816 bytes of internal working buffers. Both used 204,800 bytes of input PSRAM. All eight device predictions matched CPU PyTorch. [Raw FP32 UART log](docs/results/esp32s3/fp32-uart.log) · [Benchmark and reproduction](benchmarks/esp32s3/README.md)

The reduced-precision sweep tested BF16 with FP32 accumulation, then signed W8A8 and packed W4A4 with INT32 dot products. Activation scales came from 32 training windows. All 120 timed trials finished and all 24 board reference checks passed. For 4k / 17k, median latency was 151.44 / 639.89 ms in BF16, 123.81 / 518.92 ms in INT8 and 240.68 / 1,006.63 ms in INT4. On all 1,734 validation windows the corresponding balanced accuracies were 56.45 / 58.76%, 55.81 / 58.76% and 42.22 / 44.17%. INT8 gave the lowest latency on both models. Packed INT4 minimized RAM but lost more than 14 percentage points of validation BA on both models. [Detailed results and logs](docs/results/esp32s3/README.md)

## 2026-11-30 — FP32 streaming EEGNet at 200 Hz on ESP32-S3

The primary endpoint is p95 time from the scheduled release of the 800th prepared, 64-channel frame to a ready class. The target is under 50 ms. Prior latency estimates are 6 ms for EEGNet-4k seed 2 and 28 ms for EEGNet-17k seed 0. Each model receives four independent 4 s recordings in round-robin order, one warm-up per recording followed by 25 timed rounds. [Streaming protocol and reproduction](benchmarks/esp32s3/README.md#scheduled-fp32-streaming-replay) · [Raw UART capture](docs/results/esp32s3/streaming-uart.log)

Measured FP32 post-sample p95 was **3.669 ms** (4k) and **49.537 ms** (17k), versus full-window batch p95 of 135.635 and 574.401 ms respectively. The 17k estimate of 28 ms was optimistic by 21.537 ms at p95; its measured margin to the threshold was 0.463 ms. Neither model exceeded 50 ms in 100 timed windows. Both processed all 80,000 scheduled frames, with zero queue losses and 100/100 classes matching batch and PyTorch. FP32 stream state occupied 8,208 / 32,784 bytes. [Results, errors and memory](docs/results/esp32s3/streaming.md) · [Summary CSV](docs/results/esp32s3/streaming-summary.csv)

## TODO

- [x] Run `students_v2`, fill in its table.

### Course project: adaptation to a new participant with four labelled trials

- [x] Run the [one-shot evaluator on the Mac](README.md#one-shot-evaluation-on-the-mac-04-s) for
      the selected full REVE and both distilled EEGNets on the original 0–4 s cohort.
- [ ] Evaluate the 0–4 s hard-label EEGNet-17k on the same episodes. Compare KD with hard labels
      before and after adaptation across matched training seeds.
- [ ] Repeat on the matched 1–5 s cohort. Generate subject-wise out-of-fold REVE targets on this
      window and train the same EEGNet-17k with `kd0.5`. Fix the primary comparison before training:
      distilled minus hard-label balanced accuracy after four calibration trials. Also report the
      difference before adaptation and the adaptation gain for each model. Estimate paired intervals
      by resampling participants, keeping their calibration draws and the three seeds together.
- [ ] Benchmark full REVE, EEGNet-17k and EEGNet-4k on the same CPU at batch size one. Record CPU,
      thread count, input shape and precision. Report median and p95 latency after warm-up, peak
      process RAM in a fresh process per model, and serialized inference weights in bytes. Include
      the 4k student in the adaptation evaluation so the cost table can show accuracy before and after
      calibration alongside each model's resource measurements.
- [ ] Include the ordinary-filter versus coordinate-filter KD ablation in the course report. Use
      the within-run-class-pair analysis (left vs right fist, both fists vs both feet) as a secondary
      diagnostic of which distinctions survive the window shift. Report it separately from four-class
      accuracy and label the existing test-set analysis as exploratory.

### Further experiments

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
