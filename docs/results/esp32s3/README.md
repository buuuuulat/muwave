# EEGNet precision on ESP32-S3 · 2026-11-30

INT8 gave the shortest inference time for both deployed checkpoints. On EEGNet-17k it reduced median latency by 9.5% relative to FP32 and reduced the internal working buffer from 54,816 to 16,957 bytes. Validation balanced accuracy changed by −0.05 percentage points. On EEGNet-4k the corresponding changes were −8.7% latency and −0.58 percentage points.

| Model | Format | Median (ms) | p95 (ms) | Internal work (bytes) | Input PSRAM (bytes) | Validation BA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EEGNet-4k | FP32 | 135.54 | 135.64 | 16,416 | 204,800 | 56.39% |
| EEGNet-4k | BF16 | 151.44 | 151.54 | 11,482 | 102,400 | 56.45% |
| EEGNet-4k | INT8 | 123.81 | 123.88 | 7,357 | 51,200 | 55.81% |
| EEGNet-4k | INT4 | 240.68 | 240.74 | 5,295 | 25,600 | 42.22% |
| EEGNet-17k | FP32 | 573.66 | 574.40 | 54,816 | 204,800 | 58.82% |
| EEGNet-17k | BF16 | 639.89 | 640.62 | 30,682 | 102,400 | 58.76% |
| EEGNet-17k | INT8 | 518.92 | 519.57 | 16,957 | 51,200 | 58.76% |
| EEGNet-17k | INT4 | 1006.63 | 1007.61 | 10,095 | 25,600 | 44.17% |

Timing comes from the ESP32-S3 rev 0.2 at 240 MHz. Each median and linearly interpolated p95 summarize 20 warm single-window runs across four 64 × 800 validation inputs. Acquisition, preprocessing and initial input conversion are outside the timer. Internal work covers the allocated inference buffers and logits. The input buffer resides in PSRAM. The chip ran scalar C++ kernels at all precisions.

The full validation column uses 1,734 windows. FP32 uses the archived checkpoint metrics. Reduced formats use an independent PyTorch CPU evaluation of the deployed graph. INT8 and INT4 have matching input, weight and intermediate activation widths, INT32 dot products and FP32 nonlinearities. BF16 has FP32 accumulation and software conversion. The 4-bit implementation unpacks signed nibbles during inference. It gave the smallest working set and the lowest validation balanced accuracy for both models.

Both firmware runs ended in `benchmark,PASS`. Across the 24 reduced-precision model/window comparisons every board class matched its same-format PyTorch reference. Maximum absolute logit differences from those references were 3.58e-6 for BF16 and 2.39e-7 for INT8 and INT4. All four selected windows retained their FP32 classes in all formats. Across the full validation set, INT4 agreement with archived FP32 fell to 56.34% for 4k and 59.46% for 17k.

- [FP32 device log](fp32-uart.log)
- [BF16, INT8 and INT4 device log](precision-uart.log)
- [Latency and buffer sizes](timings.csv)
- [Validation accuracy, agreement, parameter bytes and calibration scales](precision-validation.csv)
- [Implementation and reproduction commands](../../../benchmarks/esp32s3/README.md)

The [scheduled FP32 streaming experiment](streaming.md) compares batch time with response latency after the last sample at 200 Hz.
