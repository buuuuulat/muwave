"""Export BF16, W8A8 and W4A4 weights, inputs and independent PyTorch reference logits."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from export import emit_array, folded_parameters, validation_logits

from muwave.data import load_montage, load_split
from muwave.models.students import load_student


FORMATS = {"bf16": 16, "int8": 8, "int4": 4}


def codes(x, scale, bits):
    if bits == 16:
        return x.bfloat16().float()
    limit = (1 << (bits - 1)) - 1
    # Round to nearest, ties away from zero. The MCU uses roundf.
    z = x / scale
    return (z.sign() * (z.abs() + 0.5).floor()).clamp(-limit, limit)


def weight_rows(tensor, bits):
    rows = tensor.reshape(tensor.size(0), -1)
    scale = torch.ones_like(rows[:, :1])
    if bits != 16:
        scale = rows.abs().amax(1, keepdim=True).clamp_min(1e-12) / ((1 << (bits - 1)) - 1)
    return codes(rows, scale, bits), scale.flatten()


def packed(tensor, bits):
    if bits == 16:
        return tensor.bfloat16().view(torch.uint16).numpy()
    q = tensor.to(torch.int8).numpy().view(np.uint8)
    if bits == 8:
        return q
    if q.shape[-1] % 2:
        q = np.pad(q, [(0, 0)] * (q.ndim - 1) + [(0, 1)])
    return (q[..., ::2] & 15) | ((q[..., 1::2] & 15) << 4)


def emit_codes(out, name, tensor, bits):
    raw = packed(tensor, bits).ravel()
    dtype = "uint16_t" if bits == 16 else "uint8_t"
    print(f"alignas(16) static const {dtype} {name}[] = {{", file=out)
    for i in range(0, raw.size, 32):
        print(",".join(map(str, raw[i:i + 32])) + ",", file=out)
    print("};", file=out)
    return name


def grouped(x, w):
    return F.conv1d(x, w[:, None], padding="same", groups=w.size(0))


def forward(x, weights, biases, scales, bits, observe=None):
    def stage(value, idx):
        if observe is not None:
            observe.append(float(torch.quantile(value.abs().flatten(), 0.999)))
            return value
        return codes(value, scales[idx], bits)

    def gain(idx):
        return scales[idx] * weights[idx][1]

    def channel_gain(idx):
        return gain(idx)[None, :, None]

    x = stage(x, 0)
    x = stage((weights[0][0] @ x) * channel_gain(0), 1)
    x = grouped(x, weights[1][0]) * channel_gain(1) + biases[0][None, :, None]
    x = stage(F.avg_pool1d(F.elu(x), 4), 2)
    x = stage(grouped(x, weights[2][0]) * channel_gain(2), 3)
    x = (weights[3][0] @ x) * channel_gain(3) + biases[1][None, :, None]
    x = stage(F.avg_pool1d(F.elu(x), 8), 4)
    return (x.flatten(1) @ weights[4][0].T) * gain(4) + biases[2]


def balanced_accuracy(logits, labels):
    pred = logits.argmax(1)
    return float(torch.stack([(pred[labels == c] == c).float().mean() for c in labels.unique()]).mean())


@torch.inference_mode()
def export(args):
    torch.set_num_threads(4)
    val = load_split(args.data / "val.npz")
    train = load_split(args.data / "train.npz", limit=32)
    rows = [int(torch.where(val.y == c)[0][0]) for c in val.y.unique()]
    x = val.x[rows]
    montage = load_montage()
    args.out.mkdir(parents=True, exist_ok=True)
    result_rows = []
    with TemporaryDirectory(dir=args.out) as tmp:
        path = Path(tmp) / "precision.h"
        with path.open("w") as out:
            entries = []
            for run in args.runs:
                config = json.loads((run / "config.json").read_text())
                model = load_student(run)
                ref = model(x, montage)
                arrays, dims = folded_parameters(model, montage, x)
                spatial, temporal, bias1, depth, point, bias2, head, bias3 = arrays
                full = [w.reshape(w.size(0), -1) for w in (spatial, temporal, depth, point, head)]
                biases = [bias1, bias2, bias3]
                observed = []
                forward(train.x, [(w, torch.ones(w.size(0))) for w in full], biases, [1.] * 5, 32, observed)
                fp32_logits = torch.from_numpy(validation_logits(run, val))
                for fmt, bits in FORMATS.items():
                    tag = f"v{len(entries)}"
                    name = f"{config['model']}-{fmt}"
                    scales = [1.] * 5 if bits == 16 else [max(v, 1e-12) / ((1 << (bits - 1)) - 1) for v in observed]
                    weights = [weight_rows(w, bits) for w in full]
                    # Preserve integer dot products before dequantization for the independent reference.
                    logits = torch.cat([forward(batch, weights, biases, scales, bits) for batch in val.x.split(16)])
                    symbols = [emit_codes(out, f"{tag}_w{i}", w, bits) for i, (w, _) in enumerate(weights)]
                    gains = [emit_array(out, f"{tag}_g{i}", scale * scales[i]) for i, (_, scale) in enumerate(weights)]
                    offsets = [emit_array(out, f"{tag}_b{i}", b) for i, b in enumerate(biases)]
                    scales_symbol = emit_array(out, tag + "_scales", torch.tensor(scales))
                    data_symbol = emit_codes(out, tag + "_input", codes(x, scales[0], bits), bits)
                    refs = [emit_array(out, tag + "_expected", logits[rows]), emit_array(out, tag + "_fp32", ref)]
                    payload = sum(packed(w, bits).nbytes for w, _ in weights)
                    payload += 4 * (sum(b.numel() for b in biases) + sum(s.numel() for _, s in weights) + len(scales))
                    fields = [json.dumps(name), str(bits), *map(str, dims), "{" + ",".join(symbols) + "}",
                              "{" + ",".join(gains) + "}", "{" + ",".join(offsets) + "}",
                              scales_symbol, data_symbol, *refs]
                    print(f"static const PrecisionModel {tag} = {{" + ",".join(fields) + "};", file=out)
                    entries.append((bits, tag))
                    ba = balanced_accuracy(logits, val.y)
                    agreement = float((logits.argmax(1) == fp32_logits.argmax(1)).float().mean())
                    result_rows.append((name, len(val.y), ba, agreement, payload, *scales))
                    print(name, ba, agreement, payload, flush=True)
            ordered = sorted(entries, key=lambda e: -e[0])
            print("static const PrecisionModel variants[] = {" + ",".join(tag for _, tag in ordered) + "};", file=out)
            trial_keys = ",".join(json.dumps(val.keys[i]) for i in rows)
            print("static const char *const trial_keys[] = {" + trial_keys + "};", file=out)
        path.replace(args.out / "precision.h")
    csv_path = args.csv or args.out / "precision-validation.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("variant", "val_n", "val_balanced_acc", "val_agreement_archived_fp32", "parameter_bytes",
                         "input_scale", "projection_scale", "pool1_scale", "depth_scale", "pool2_scale"))
        writer.writerows(result_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/physionet_mi"))
    p.add_argument("--out", type=Path, default=Path("build/esp32s3"))
    p.add_argument("--csv", type=Path, help="Validation CSV (default: precision-validation.csv in --out)")
    export(p.parse_args())
