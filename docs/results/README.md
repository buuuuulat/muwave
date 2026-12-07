# MuWave figure gallery

[Dataset and trial windows](#dataset-and-trial-windows) · [Student accuracy and training](#student-accuracy-and-training) · [Participants and adaptation](#participants-and-adaptation) · [Hardware measurements](#inference-on-mac-and-esp32-s3)

## Dataset and trial windows

The original window starts at the cue. The paired-window experiment measures how accuracy changes when the first second is excluded. [Window comparison](paired_windows/README.md)

### Trials per imagery class and split

[![Trials per imagery class and split](../artifacts/figures/class-distribution.png)](../artifacts/figures/class-distribution.png)

### Accuracy for the 0–4 s and 1–5 s windows

[![Accuracy for the 0–4 s and 1–5 s windows](paired_windows/window_shift.png)](paired_windows/window_shift.png)

### Class confusions on the 1–5 s test window

[![Class confusions on the 1–5 s test window](paired_windows/test_confusions_1s5s.png)](paired_windows/test_confusions_1s5s.png)

## Student accuracy and training

The sweep compares EEGNet and MiniREVE across model sizes, position encodings and training targets. [Student results](students_v2/README.md) · [Input diagnostics](diagnostics/README.md)

### Student accuracy and the REVE teacher reference

[![Student accuracy and the REVE teacher reference](students_v2/pareto.png)](students_v2/pareto.png)

### Accuracy by model size, target and position encoding

[![Accuracy by model size, target and position encoding](../artifacts/figures/main_figure.png)](../artifacts/figures/main_figure.png)

### Test performance of individual student configurations

[![Test performance of individual student configurations](students_v2/main_dotplot.png)](students_v2/main_dotplot.png)

### Effects of spatial filters and distillation targets

[![Effects of spatial filters and distillation targets](research/ablation.png)](research/ablation.png)

### Training and validation curves

[![Training and validation curves](research/learning_curves.png)](research/learning_curves.png)

### MiniREVE attention pooling across electrodes and time

[![MiniREVE attention pooling across electrodes and time](students_v2/pooling_attention.png)](students_v2/pooling_attention.png)

## Participants and adaptation

These experiments measure participant-level accuracy and the effect of calibration. The best observed test means are descriptive. Validation-selected rates are used for the few-shot comparison. [Participant results](per_subject_kd/README.md) · [Adaptation methods](adabn/README.md) · [Few-shot protocol](few_shot_0s4s_mps/README.md)

### Test balanced accuracy by participant

[![Test balanced accuracy by participant](research/subjects.png)](research/subjects.png)

### Test gains across adaptation methods

[![Test gains across adaptation methods](research/adapt_gain.png)](research/adapt_gain.png)

### Baseline and best observed test means across adaptation variants

[![Baseline and best observed test means across adaptation variants](research/adapt_ba.png)](research/adapt_ba.png)

### One-shot accuracy before and after calibration

[![One-shot accuracy before and after calibration](one_shot_0s4s_mps/balanced_accuracy.png)](one_shot_0s4s_mps/balanced_accuracy.png)

### One-shot gain for each participant

[![One-shot gain for each participant](one_shot_0s4s_mps/participant_gains.png)](one_shot_0s4s_mps/participant_gains.png)

### Validation sensitivity to the learning rate

[![Validation sensitivity to the learning rate](few_shot_0s4s_mps/validation_rates.png)](few_shot_0s4s_mps/validation_rates.png)

### Few-shot test gains at validation-selected rates

[![Few-shot test gains at validation-selected rates](few_shot_0s4s_mps/test_gains.png)](few_shot_0s4s_mps/test_gains.png)

### One-shot last-layer updates across learning rates

[![One-shot last-layer updates across learning rates](few_shot_0s4s_mps/head_rate_check.png)](few_shot_0s4s_mps/head_rate_check.png)

## Inference on Mac and ESP32-S3

Batch inference times a complete window. Streaming response measures the delay from the final scheduled sample to the prediction. [CPU benchmark](cpu_benchmark/README.md) · [ESP32-S3 measurements](esp32s3/README.md)

### CPU inference latency and memory

[![CPU inference latency and memory](research/cpu_latency.png)](research/cpu_latency.png)

### 95th-percentile latency across devices

[![95th-percentile latency across devices](research/hardware_latency.png)](research/hardware_latency.png)

### ESP32-S3 latency and accuracy by numerical precision

[![ESP32-S3 latency and accuracy by numerical precision](research/esp_precision.png)](research/esp_precision.png)

### Batch and streaming decision latency

[![Batch and streaming decision latency](esp32s3/esp_stream.png)](esp32s3/esp_stream.png)

### Streaming response for individual windows

[![Streaming response for individual windows](research/esp_stream_windows.png)](research/esp_stream_windows.png)

## Reproduce the figures

From the repository root, render the experiment figures from archived measurements. The class distribution uses the labels from the three prepared dataset splits. [Dataset download](../artifacts.md) · [Report inputs](../../experiments/README.md)

```sh
uv run muwave report
uv run python scripts/plot_dataset_distribution.py
```
