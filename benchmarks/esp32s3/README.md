# EEGNet inference on ESP32-S3

This benchmark compares FP32, BF16, INT8 and packed INT4 inference at batch size one on the fixed 64-electrode PhysioNet-MI montage. It uses the original 0–4 s window (800 samples at 200 Hz) and the highest validation balanced accuracy checkpoint for each model size. Both use the position MLP and distillation with alpha 0.5.

| Checkpoint | Seed | Parameters | Validation BA | Archived test BA |
| --- | ---: | ---: | ---: | ---: |
| EEGNet-4k | 2 | 3,796 | 56.39% | 63.07% |
| EEGNet-17k | 0 | 16,228 | 58.82% | 64.01% |

From the repository root, run `uv run muwave benchmark report` to regenerate the two timing CSVs in `build/esp32s3/report/` from the archived device logs. Each command accepts `--help`, for example `uv run muwave benchmark capture --help`.

## Measured on the board

On 2026-11-30 the ESP32-S3 rev 0.2 ran at 240 MHz with 16 MiB flash and 8 MiB PSRAM. Each row covers four distinct 4 s windows and five timed inferences per window after warm-up.

| Model | Median (ms/window) | Min–max (ms) | Internal work buffer (bytes) | PSRAM input (bytes) | Max absolute logit error vs PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| EEGNet-4k | 135.54 | 135.36–135.64 | 16,416 | 204,800 | 4.77e-7 |
| EEGNet-17k | 573.66 | 573.03–574.40 | 54,816 | 204,800 | 1.91e-6 |

All eight predicted classes matched PyTorch. The [archived FP32 UART log](../../docs/results/esp32s3/fp32-uart.log) contains every timing and comparison. Both models ran on the same four windows from subject S071. Timing covers inference on a preloaded window, excluding acquisition, preprocessing and serial output.

## Reproduce the FP32 baseline

From the project root, generate the fixtures and compare native predictions with PyTorch before building.

```sh
uv run muwave benchmark export \
  runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2 \
  runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0
clang++ -std=c++11 -O2 -Ibuild/esp32s3 benchmarks/esp32s3/src/main.cpp -o build/esp32s3/verify
build/esp32s3/verify
```

The export evaluates the montage MLP once and folds inference-time batch normalization into the convolution weights and biases. The spatial projection runs before the temporal convolution, which gives the same linear response and reduces intermediate storage. The host and firmware check all four logits against PyTorch with a maximum absolute tolerance of 0.0001 and require matching predicted classes.

The board configuration targets a 240 MHz ESP32-S3 with 16 MiB quad flash, 8 MiB octal PSRAM and UART0 connected to a USB-to-serial bridge. Build with PlatformIO Core. In this project the tools can be kept local.

```sh
uv --cache-dir .cache/uv-esp venv --python .venv/bin/python .cache/esp-venv
uv --cache-dir .cache/uv-esp pip install --python .cache/esp-venv/bin/python platformio==6.2.0 esptool==5.7.0
export PLATFORMIO_CORE_DIR="$PWD/.cache/platformio"
.cache/esp-venv/bin/pio run -d benchmarks/esp32s3
```

To install the benchmark on a designated test board, set `PORT` to its serial device. Upload replaces the bootloader, partition table and application. Capture UART0 at 115200 baud from reset through the final `benchmark,PASS` or `benchmark,FAIL` line.

```sh
.cache/esp-venv/bin/pio run -d benchmarks/esp32s3 -t upload --upload-port "$PORT"
uv run muwave benchmark capture "$PORT" runs/esp32s3/uart.log
```

The firmware uses the same four validation trials (one per class) for both models. Each 64 × 800 FP32 input occupies 204,800 bytes in PSRAM. The timed region starts after loading the normalized input and one warm-up per trial. Each model produces 20 individual inference times in microseconds. Weights are flash mapped. The reported internal buffer size covers intermediate activations and output logits. Firmware stack, runtime overhead and allocator metadata are outside that figure. The four reference comparisons check deployment correctness. Dataset accuracy in the table comes from the archived PyTorch evaluation.


## Reduced precision

The [device results](../../docs/results/esp32s3/README.md) report median and p95 latency, buffer sizes and validation balanced accuracy for all eight configurations.

The precision firmware runs BF16 first, followed by signed INT8 and packed INT4. All three use the same folded graph, scalar C++ kernels, inputs, clocks and warm-up policy. The ESP32-S3 FPU implements single-precision arithmetic. BF16 stores each input, weight and intermediate activation in 16 bits, converts operands in software and accumulates products in FP32. Intermediate stores round to BF16 using nearest-even. [Espressif performance guide](https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/api-guides/performance/speed.html)

INT8 and INT4 use equal precision for weights and activations, with INT32 dot products. Both retain FP32 biases, scales, ELU, average pooling and output logits. INT4 packs two signed values into each byte, including the input and activation buffers. Scalar kernels decode nibbles during inference. All formats use a 32-bit accumulation buffer. Time includes intermediate conversion, requantization and unpacking. Conversion of the original input window is outside the timer. These measurements characterize this implementation and its memory layout.

Quantization is symmetric. Each weight row uses its maximum absolute value. Each of the five activation scales uses the 99.9th percentile of absolute FP32 values from 32 evenly spaced **training** windows, divided by 127 or 7. The PyTorch CPU pass evaluates all 1,734 validation windows and saves balanced accuracy, prediction agreement with archived FP32, calibration scales and encoded parameter bytes. Parameter bytes include folded weights, row gains, biases and activation scales. Firmware code, test windows and alignment overhead are excluded. The board checks the four device windows against an independent reference for each format and logs deviations from the original PyTorch FP32 model separately.

Run from the project root in the environment described above. Set `PORT` to the board and use a fresh output log path for each run.

```sh
uv run muwave benchmark precision \
  runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2 \
  runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0
clang++ -std=c++11 -O2 -Ibuild/esp32s3 benchmarks/esp32s3/src/precision.cpp -o build/esp32s3/precision-host
build/esp32s3/precision-host
.cache/esp-venv/bin/pio run -d benchmarks/esp32s3 -e precision -t upload --upload-port "$PORT"
uv run muwave benchmark capture "$PORT" runs/esp32s3/precision-uart.log --timeout 300
```

The reduced-precision export writes `precision.h` and `precision-validation.csv` in `build/esp32s3/`. Use `--out DIR` to place both files elsewhere, or `--csv PATH` for a separate validation table. For older checkpoints with unkeyed predictions, use the validation split in its original trial order. [Experiment archive](../../docs/results/esp32s3/)

## Scheduled FP32 streaming replay

Measured post-sample p95 was **3.669 ms for 4k** and **49.537 ms for 17k**. All 200 measured windows returned a matching class within 50 ms. [Batch comparison and full results](../../docs/results/esp32s3/streaming.md)

The stream uses the same two exported checkpoints, montage and four validation windows as the FP32 batch benchmark. Inference starts over for each 800-sample window. The producer on core 0 releases one frame of 64 prepared samples every 5,000 µs on a fixed grid. It copies each frame from a time-major PSRAM fixture into an eight-entry FreeRTOS queue using a nonblocking send. The consumer on core 1 checks sequence numbers independently. The fixture and its transpose are replay infrastructure. The streaming kernel only receives the current frame.

Each spatial filter has a 100-entry projection ring and a 25-entry first-pool ring. The temporal cross-correlation has 49 left zeros and 50 right zeros. The depthwise cross-correlation has 12 zeros on each side at the first-pooled rate. Pooling groups use output indices 0–3 and 0–7 at their respective rates. Pool sums and four head logits are accumulated online. After frame 799, the firmware injects the remaining 50 projection-domain zeros, then 12 first-pool-domain zeros, and takes the argmax. Ring state, sums and logits are reset before the next window.

The latency origin is the **scheduled** release of frame 799. The end is the device timestamp after the class index is available. The final frame copy, queue wait, processing and flush are therefore inside the measurement. The log records the maximum dispatch delay from scheduled release to the start of consumer work on any frame, the maximum amount a nonfinal frame finished past the following deadline, and the maximum producer lateness measured just before enqueue. Sequence gaps and failed enqueues are independent checks on the same losses. Diagnostic output follows the measured interval.

Before pacing, each model is checked on the four recording windows and on first/last impulses (channel 0, amplitude 8 in normalized model-input units, all other entries zero). Both streaming and batch receive the same impulses. Independent PyTorch logits are embedded for every fixture. Every subsequent replay checks all four streaming logits against both references with absolute tolerance 0.0001 and verifies the class. After one paced warm-up of each fragment per model, 25 rounds of the four fragments give 100 windows per model. UART records with repetition −1 are warm-ups.

From the project root, regenerate `fixtures.h` using the FP32 export command above. Set `PLATFORMIO_CORE_DIR` and `PORT` as in the FP32 instructions. Use a fresh path for a new recording.

```sh
clang++ -std=c++11 -O2 -Ibuild/esp32s3 benchmarks/esp32s3/src/streaming.cpp -o build/esp32s3/streaming-host
build/esp32s3/streaming-host
.cache/esp-venv/bin/pio run -d benchmarks/esp32s3 -e streaming -t upload --upload-port "$PORT"
uv run muwave benchmark capture "$PORT" runs/esp32s3/streaming-uart.log --timeout 1100
uv run muwave benchmark streaming-summary runs/esp32s3/streaming-uart.log \
  docs/results/esp32s3/timings.csv runs/esp32s3/streaming-summary.csv
```

## Rebuild and check the measurement archive

Use `uv run muwave benchmark report --archive DIR --out DEST` for another recording. Put the three UART logs (`fp32-uart.log`, `precision-uart.log`, `streaming-uart.log`) and two validation CSVs (`fp32-validation.csv`, `precision-validation.csv`) in `DIR`. The two output files, `timings.csv` and `streaming-summary.csv`, are written to `DEST` after the checks pass. The archive documents the expected columns. [Archived inputs](../../docs/results/esp32s3/)

With the two original student checkpoints available, regenerate the edge-shift
measurement using the same normalized amplitude-8 impulses as the firmware.

```sh
uv run muwave benchmark impulse \
  runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2 \
  runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0
```

After exporting both headers, `uv run muwave benchmark host` builds and executes
all three native checks. `uv run --extra prep muwave verify` also exercises export and reference
comparisons using a small synthetic dataset and checkpoint.
