"""Report figures from archived Mac and ESP32-S3 measurements."""

import csv
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

from .export import save_figure


NAMES = {"eegnet-4k": "EEGNet-4k", "eegnet-17k": "EEGNet-17k"}
COLORS = ("#216486", "#a74720")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def hardware_latency(results, output, research):
    cpu = {r["model"]: r for r in read(research / "cpu_benchmark/benchmark.csv") if r["threads"] == "1"}
    stream = {r["model"]: r for r in read(results / "esp32s3/streaming-summary.csv")}
    fig, ax = plt.subplots(figsize=(6.3, 3.25), layout="constrained")
    for key, color, offset, marker in zip(NAMES, COLORS, (0.13, -0.13), ("o", "s"), strict=True):
        row = cpu[NAMES[key] + " KD"]
        runs = [float(v) for k, v in row.items() if k.startswith("p95_ms_r") and v]
        values = [median(runs), float(stream[key]["batch_p95_ms"]), float(stream[key]["response_p95_ms"])]
        for i, (y, v) in enumerate(zip((2, 1, 0), values, strict=True)):
            ax.plot(
                v, y + offset, marker=marker, linestyle="none", color=color, ms=6, label=NAMES[key] if i == 0 else None
            )
            ax.annotate(
                f"{v:.{3 if i == 2 else 2}f}",
                (v, y + offset),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=color,
            )
        ax.hlines(2 + offset, min(runs), max(runs), color=color, linewidth=1.2)
    ax.axvline(50, ls="--", lw=1, color=".35")
    ax.text(50, 2.38, "50 ms", ha="center", va="bottom", fontsize=9)
    ax.set(
        xscale="log",
        xlim=(1, 1600),
        ylim=(-0.45, 2.68),
        yticks=[0, 1, 2],
        yticklabels=["ESP32-S3\nafter last sample", "ESP32-S3\ncomplete window", "Mac, 1 thread\ncomplete window"],
        xlabel="95th-percentile latency (ms, log scale)",
    )
    ax.set_xticks([1, 5, 10, 50, 100, 500, 1000], ["1", "5", "10", "50", "100", "500", "1000"])
    ax.grid(axis="x", color=".9", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncols=2, frameon=False)
    save_figure(fig, output, "hardware_latency")
    plt.close(fig)


def esp_precision(results, output):
    rows = {(r["model"], r["precision"]): r for r in read(results / "esp32s3/timings.csv")}
    formats = ("fp32", "bf16", "int8", "int4")
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), layout="constrained")
    for key, color, marker in zip(NAMES, COLORS, ("o", "s"), strict=True):
        for ax, metric in zip(axs, ("median_ms", "validation_ba_percent"), strict=True):
            y = [float(rows[key, fmt][metric]) for fmt in formats]
            ax.plot(range(4), y, color=color, marker=marker, lw=1.25, ms=5, label=NAMES[key])
    for ax in axs:
        ax.set_xticks(range(4), [f.upper() for f in formats])
        ax.grid(axis="y", lw=0.6, color=".87")
        ax.set_axisbelow(True)
    axs[0].set(ylabel="Median latency per window (ms)", ylim=(0, 1100))
    axs[1].set(ylabel="Validation balanced accuracy (%)", ylim=(40, 62))
    axs[0].legend(loc="upper left", frameon=False)
    save_figure(fig, output, "esp_precision")
    plt.close(fig)


def _stream_windows(results):
    """Measured per-window streaming responses (warm-up rep -1 excluded), ms."""
    out = {}
    for line in (results / "esp32s3/streaming-uart.log").read_text().splitlines():
        f = line.split(",")
        if f[0] == "window" and int(f[3]) >= 0:
            out.setdefault(f[1], {}).setdefault(f[2], []).append(int(f[4]) / 1000)
    return out


def esp_stream(results, output):
    """Time from the last frame to the decision: whole-window vs streaming FP32, p95."""
    stream = {r["model"]: r for r in read(results / "esp32s3/streaming-summary.csv")}
    fig, ax = plt.subplots(figsize=(6.3, 3.0), layout="constrained")
    w = 0.36
    for i, key in enumerate(NAMES):
        batch = float(stream[key]["batch_p95_ms"])
        st = float(stream[key]["response_p95_ms"])
        for x, v, color, label in (
            (i - w / 2 - 0.01, batch, "#A64D1E", "Batch inference"),
            (i + w / 2 + 0.01, st, "#257064", "Streaming inference"),
        ):
            ax.bar(x, v, w, color=color, label=label if i == 0 else None, zorder=2)
            ax.text(x, v + 8, f"{v:.1f}" if v > 100 else f"{v:.3f}", ha="center", va="bottom", fontsize=11)
    ax.set(
        xlim=(-0.55, 1.55),
        ylim=(0, 660),
        xticks=[0, 1],
        xticklabels=list(NAMES.values()),
        ylabel="95th-percentile response time (ms)",
        title="ESP32-S3 inference after the final EEG sample",
    )
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=".9", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    save_figure(fig, output, "esp_stream")
    plt.close(fig)


def esp_stream_windows(results, output, archive):
    """Per-window streaming response for each model, one row per EEG record."""
    data = _stream_windows(archive)
    summary = {r["model"]: r for r in read(results / "esp32s3/streaming-summary.csv")}
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    for ax, key, color in zip(axs, NAMES, COLORS, strict=True):
        recs = sorted(data[key])
        for i, rec in enumerate(recs):
            v = np.array(data[key][rec])
            ax.scatter(
                v,
                i + rng.uniform(-0.17, 0.17, v.size),
                s=13,
                color=color,
                alpha=0.75,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
        p95 = float(summary[key]["response_p95_ms"])
        ax.axvline(p95, color=color, lw=1, ls=":", zorder=2)
        ax.set_yticks(range(len(recs)), [f"Recording {i + 1}" for i in range(len(recs))])
        ax.set_ylim(-0.6, len(recs) - 0.1)
        ax.set_title(f"{NAMES[key]} (p95 {p95:.3f} ms)", fontsize=10.5)
        ax.grid(axis="x", color=".9", lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Time after last sample (ms)")
        ax.xaxis.set_major_formatter("{x:.2f}")
    axs[0].text(
        0.03,
        0.97,
        f"{50 - float(summary['eegnet-4k']['response_p95_ms']):.1f} ms below target",
        transform=axs[0].transAxes,
        va="top",
        fontsize=9,
        color=".25",
    )
    axs[1].axvline(50, ls="--", lw=1, color=".35")
    axs[1].xaxis.set_major_formatter("{x:.1f}")
    p95 = float(summary["eegnet-17k"]["response_p95_ms"])
    axs[1].annotate(
        "",
        (50, 3.55),
        (p95, 3.55),
        arrowprops={"arrowstyle": "<->", "color": ".25", "lw": 0.9, "shrinkA": 0, "shrinkB": 0},
    )
    axs[1].text((50 + p95) / 2, 3.68, f"{50 - p95:.3f} ms", ha="center", va="bottom", fontsize=9)
    axs[1].text(50, -0.45, "50 ms", ha="right", fontsize=9, color=".25")
    save_figure(fig, output, "esp_stream_windows")
    plt.close(fig)
