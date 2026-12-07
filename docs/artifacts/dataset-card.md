---
pretty_name: MuWave PhysioNet-MI experiments
tags:
- eeg
- motor-imagery
---

# MuWave PhysioNet-MI experiments

These files support the original 0–4 s MuWave motor imagery experiments. The prepared dataset contains 6,300 training trials from 70 participants, 1,734 validation trials from 19 participants, and 1,803 test trials from 20 participants. Each participant appears in one split. Trial keys use the public EEGMMIDB recording IDs. [MuWave](https://github.com/buuuuulat/muwave)

## Files

- `data/physionet_mi/{train,val,test}.npz` contains `x` (64 × 800 samples per trial, float32 in µV at 200 Hz), `y` (four imagery classes), `keys` (trial IDs), and `teacher` (four probabilities per trial). Training targets are out-of-fold predictions averaged over three REVE cross-fitting runs. Validation and test targets are ensemble predictions.
- `data/physionet_mi/window.json` records the window relative to the cue. `teacher_references.json` records the ensemble test balanced accuracy.
- `docs/results/one_shot_kd_vs_hard/evaluation/` contains 30 prediction archives for the validation and test splits of 15 student checkpoints.

The four labels denote imagined movement of the left fist (0), right fist (1), both fists (2) and both feet (3).

## Sources

The signals and imagery labels derive from Gerwin Schalk’s *EEG Motor Movement/Imagery Dataset*, version 1.0.0 (PhysioNet, 2009), made available under the Open Data Commons Attribution License v1.0. Cite the dataset and the accompanying BCI2000 and PhysioNet references listed on its release page. [PhysioNet release, citation and license](https://physionet.org/content/eegmmidb/1.0.0/)

MuWave generated the teacher probabilities with fine-tuned REVE-Base models and the student predictions with EEGNets. The 0–4 s trials retain cue-related activity, including possible eye movements. The MuWave experiment log describes this limitation and the later-window controls. [REVE model card](https://huggingface.co/brain-bzh/reve-base) · [MuWave experiments](https://github.com/buuuuulat/muwave/blob/main/EXPERIMENTS.md)
