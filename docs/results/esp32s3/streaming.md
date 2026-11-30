# FP32 streaming response at 200 Hz on ESP32-S3

Both models reached the strict p95 target. EEGNet-4k returned a class in 3.669 ms at p95, below the 6 ms estimate. EEGNet-17k reached 49.537 ms at p95, 21.537 ms above the 28 ms estimate and only 0.463 ms inside the target. The board reported `benchmark,PASS`.

| Model | Batch median (ms) | Batch p95 (ms) | Stream response median (ms) | Stream response p95 (ms) | Stream response max (ms) | Windows >50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet-4k seed 2 | 135.539 | 135.635 | 3.645 | 3.669 | 3.672 | 0/100 |
| EEGNet-17k seed 0 | 573.660 | 574.401 | 49.377 | 49.537 | 49.544 | 0/100 |

Both p95 values use linear interpolation over ordered measurements. The streaming measurements cover 100 windows per model after warm-up, with 25 replays of each of the same four validation fragments. The results apply to the prepared-input replay on this board at 240 MHz.

| Model | Max delay to start consuming a frame (µs) | Max producer lateness (µs) | Max overrun into next frame (µs) | Received / scheduled | Failed enqueues / sequence gaps | FP32 state buffer (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EEGNet-4k | 41 | 24 | 0 | 80,000 / 80,000 | 0 / 0 | 8,208 |
| EEGNet-17k | 38 | 24 | 0 | 80,000 / 80,000 | 0 / 0 | 32,784 |

State buffers include the two ring histories, intermediate depthwise values, pool sums and logits. Each streaming object also used 52 bytes for metadata and pointers. Replay used a 2,080-byte internal queue payload, a 260-byte frame on each task's stack and a 204,800-byte PSRAM source fixture. The replay task was assigned a 3,072-byte stack. These are component sizes; RTOS overhead and the complete application footprint are outside the state-buffer column.

## Experiment

The acceptance criterion was p95 below 50 ms from the scheduled arrival of sample 799 to the ready class. The prior estimates were 6 ms for EEGNet-4k seed 2 and 28 ms for EEGNet-17k seed 0. The sweep used the four original batch fixtures, unchanged exported FP32 weights and the same board at 240 MHz. One round of four complete windows warmed up each model. Each measured round then replayed the same four windows sequentially; every window started with fresh model state.

A dedicated producer on core 0 released a vector of all 64 prepared electrode samples on the grid `first_due + t × 5,000 µs`. The consumer on core 1 updated the projection and first-pool rings, pool sums and the linear head. The final decision includes dequeuing the last frame, processing it, flushing both convolution boundaries and computing the argmax. The raw records also include the four logits for every window. The batch comparison uses the original 20 warmed inferences per model. The batch clock starts with a complete window already in memory. The streaming clock starts with the final scheduled sample after 799 preceding frames have been available for processing.

## Boundary and numerical checks

All 200 measured classes matched both on-board batch FP32 and CPU PyTorch. The errors below are maxima across all four logits. The impulse errors cover both edges and the predicted classes matched both references in all four model/edge combinations.

| Model | Real windows vs batch | Real windows vs PyTorch | Impulses vs batch | Impulses vs PyTorch |
| --- | ---: | ---: | ---: | ---: |
| EEGNet-4k | 1.43e−6 | 1.67e−6 | 2.09e−7 | 6.04e−7 |
| EEGNet-17k | 3.10e−6 | 4.77e−6 | 3.28e−7 | 5.36e−7 |

Each model also processed a single amplitude-8 impulse on channel 0 at sample 0 or 799, with all other values zero. The device checked all four logits of each impulse and each real fixture against on-board batch FP32 and CPU PyTorch. The offline sensitivity check moved each impulse one sample toward the interior. It changed at least one PyTorch logit by more than the 0.0001 acceptance tolerance in all four tests. [Impulse sensitivity](streaming-impulse-sensitivity.csv)

## Reproducibility

The original FP32 header, excluding the added impulse reference array, has SHA-256 `00d7efef0e9f4ca75d8a0d627b7157cf3e9fce3b075567d200c1adc843ea4175`. The measured streaming application image has SHA-256 `1684677dd6a82833139a3955e6b5ecb6e736afb20fd6d58506c2bb4d875e7b65`.

[Machine-readable summary](streaming-summary.csv) · [Raw streaming UART log](streaming-uart.log) · [Batch measurements](timings.csv) · [Build and replay instructions](../../../benchmarks/esp32s3/README.md#scheduled-fp32-streaming-replay)
