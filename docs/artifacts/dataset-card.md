---
license: other
license_name: terms-by-component
license_link: https://huggingface.co/datasets/buuuuulat/muwave-physionet-mi#license
pretty_name: MuWave PhysioNet-MI experiments
tags:
- eeg
- motor-imagery
---

# MuWave PhysioNet-MI experiments

[MuWave on GitHub](https://github.com/buuuuulat/muwave) · [Model weights](https://huggingface.co/buuuuulat/muwave-models) · [Download guide](https://github.com/buuuuulat/muwave/blob/main/docs/artifacts.md)

These files support the original 0–4 s MuWave motor imagery experiments. The prepared dataset contains 6,300 training trials from 70 participants, 1,734 validation trials from 19 participants, and 1,803 test trials from 20 participants. Each participant appears in one split. Trial keys use the public EEGMMIDB recording IDs.

![Trial counts for four imagined movements in the training, validation and test splits](./figures/class-distribution.png)

Each movement accounts for about a quarter of the trials in every split. [Figure gallery](https://github.com/buuuuulat/muwave/blob/main/docs/results/README.md#dataset-and-trial-windows)

## Download

From the MuWave checkout, download the three EEG splits and teacher targets (about 1.9 GiB).

```sh
uv run --extra hub muwave download buuuuulat/muwave-physionet-mi
```

Add `--group one-shot` to download the prediction archives separately.

## Files

- `data/physionet_mi/{train,val,test}.npz` contains `x` (64 × 800 samples per trial, float32 in µV at 200 Hz), `y` (four imagery classes), `keys` (trial IDs), and `teacher` (four probabilities per trial). Training targets are out-of-fold predictions averaged over three REVE cross-fitting runs. Validation and test targets are ensemble predictions.
- `data/physionet_mi/window.json` records the window relative to the cue. `teacher_references.json` records the ensemble test balanced accuracy.
- `docs/results/one_shot_kd_vs_hard/evaluation/` contains 30 prediction archives for the validation and test splits of 15 student checkpoints.

The four labels denote imagined movement of the left fist (0), right fist (1), both fists (2) and both feet (3).

The 0–4 s trials retain cue-related activity, including possible eye movements. The experiment log describes this limitation and the later-window controls. [MuWave experiments](https://github.com/buuuuulat/muwave/blob/main/EXPERIMENTS.md)

## License

- **EEG signals and imagery labels** (`x`, `y`). The source is Gerwin Schalk’s *EEG Motor Movement/Imagery Dataset*, version 1.0.0 (PhysioNet, 2009), released under the Open Data Commons Attribution License v1.0. Retain the attribution and cite the dataset, BCI2000 and PhysioNet as requested on the release page. [PhysioNet release, citation and license](https://physionet.org/content/eegmmidb/1.0.0/)
- **Teacher probabilities and student predictions** (`teacher`, `predictions.npz`). MuWave generated the probabilities with fine-tuned REVE-Base teachers and the evaluation predictions with EEGNet students. The exact upstream REVE revision used for training is unrecorded. This release grants no separate redistribution license for these arrays. See section 5.4 of the current REVE license for its provisions on model outputs. [REVE license](https://huggingface.co/brain-bzh/reve-base/blob/main/LICENSE) · [MuWave checkpoint terms](https://huggingface.co/buuuuulat/muwave-models#license)
- **Software.** The MuWave preparation and evaluation code is available under the MIT license. [MuWave software license](https://github.com/buuuuulat/muwave/blob/main/LICENSE)
