"""Export fixed-montage FP32 EEGNets and one identical validation window per class."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from muwave.data import load_montage, load_split
from muwave.models.students import HEAD_RADIUS, load_student


def bn_affine(layer):
    scale = layer.weight / torch.sqrt(layer.running_var + layer.eps)
    return scale, layer.bias - scale * layer.running_mean


def folded_parameters(model, montage, x):
    spatial = model.spatial
    if spatial.mlp is None:
        weights = spatial.weight
    else:
        weights = torch.renorm(spatial.mlp(montage / HEAD_RADIUS).T, p=2, dim=0, maxnorm=1.0)
    f1 = spatial.groups
    d = weights.shape[0] // f1
    first_scale, first_bias = bn_affine(model.temporal[1])
    pool_scale, pool_bias = bn_affine(model.pool1[0])
    point_scale, point_bias = bn_affine(model.separable[2])
    temporal = model.temporal[0].weight[:, 0, 0, :] * first_scale[:, None]
    temporal = temporal.repeat_interleave(d, 0) * pool_scale[:, None]
    offset = weights.sum(1) * first_bias.repeat_interleave(d) * pool_scale + pool_bias
    depth = model.separable[0].weight
    point = model.separable[1].weight[:, :, 0, 0] * point_scale[:, None]
    arrays = (weights, temporal, offset, depth, point, point_bias, model.head.weight, model.head.bias)
    dims = [x.size(1), x.size(2), f1, d, point.size(0), temporal.size(1), depth.size(-1), model.head.out_features]
    return arrays, dims


def emit_array(stream, name, tensor):
    values = tensor.detach().numpy().astype(np.float32).ravel()
    print(f"alignas(16) static const float {name}[] = {{", file=stream)
    for row in range(0, len(values), 16):
        print(",".join(f"{v:.9e}f" for v in values[row : row + 16]) + ",", file=stream)
    print("};", file=stream)
    return name


def validation_logits(run, split):
    with np.load(run / "predictions.npz") as archive:
        logits = archive["val_logits"]
        if logits.shape != (len(split), 4) or not np.isfinite(logits).all():
            raise ValueError(f"{run}: invalid archived validation logits")
        if "val_keys" in archive:
            keys = archive["val_keys"].tolist()
            index = {key: row for row, key in enumerate(keys)}
            if len(keys) != len(split) or len(index) != len(keys) or set(index) != set(split.keys):
                raise ValueError(f"{run}: archived validation trials differ from the dataset")
            order = [index[key] for key in split.keys]
            if "val_labels" not in archive or not np.array_equal(archive["val_labels"][order], split.y.numpy()):
                raise ValueError(f"{run}: archived validation labels differ from the dataset")
            return logits[order]
        # Older student runs saved logits in the original validation NPZ row order.
        return logits


@torch.inference_mode()
def export(args):
    split = load_split(args.data / "val.npz")
    rows = [int(torch.where(split.y == label)[0][0]) for label in split.y.unique()]
    x = split.x[rows]
    montage = load_montage()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as staging, (Path(staging) / "fixtures.h").open("w") as out:
        names, references, edge_references = [], [], []
        edges = torch.zeros((2, *x.shape[1:]), dtype=x.dtype)
        edges[0, 0, 0] = edges[1, 0, -1] = 8.0
        for i, run in enumerate(args.runs):
            model = load_student(run)
            config = json.loads((run / "config.json").read_text())
            reference = model(x, montage)  # also applies the inference-time max norm to the head
            archived = validation_logits(run, split)[rows]
            np.testing.assert_array_equal(reference.argmax(1).numpy(), archived.argmax(1))
            print(f"{run.name} {config['model']} archived vs CPU max logit delta: "
                  f"{np.max(np.abs(reference.numpy() - archived)):.6g}")
            names.append(config["model"])
            references.append(reference)
            edge_references.append(model(edges, montage))
            arrays, dims = folded_parameters(model, montage, x)
            symbols = [emit_array(out, f"model{i}_w{j}", a) for j, a in enumerate(arrays)]
            fields = [json.dumps(names[-1]), *map(str, dims), *symbols]
            print(f"static const Model model{i} = {{" + ", ".join(fields) + "};", file=out)
        print("static const Model models[] = {" + ", ".join(f"model{i}" for i in range(len(names))) + "};", file=out)
        emit_array(out, "inputs", x)
        emit_array(out, "expected", torch.stack(references))
        emit_array(out, "edge_expected", torch.stack(edge_references))
        trial_keys = ",".join(json.dumps(split.keys[r]) for r in rows)
        print("static const char *const keys[] = {" + trial_keys + "};", file=out)
        out.flush()
        Path(out.name).replace(args.out / "fixtures.h")
    print(f"Exported {names} on {[split.keys[r] for r in rows]} to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/physionet_mi"))
    parser.add_argument("--out", type=Path, default=Path("build/esp32s3"))
    parser.add_argument("runs", type=Path, nargs="+")
    export(parser.parse_args())
