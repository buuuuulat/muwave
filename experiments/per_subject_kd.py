"""Full-test participant balanced accuracy from matched trial predictions."""

import json

import numpy as np
import pandas as pd
import torch
from evaluation import CONFIGS, DATA, PAIRS, RESULTS, STUDENTS, TEACHER, one, paired, report, table


def main():
    out = RESULTS / "per_subject_kd"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with np.load(DATA / "test.npz") as z:
        keys, y = z["keys"], z["y"]
        x = torch.from_numpy(z["x"]).div_(one.SCALE)
    subjects = np.array([k.split("R")[0] for k in keys])
    assert len(set(keys)) == len(keys) == 1803 and len(set(subjects)) == 20
    rows = []
    verified = 0
    for config in [*CONFIGS, "REVE-Base"]:
        predictions = []
        if config in CONFIGS:
            for seed in range(3):
                path = STUDENTS / CONFIGS[config] / f"seed{seed}/predictions.npz"
                with np.load(path) as p:
                    model, head, is_reve = one.load_model(path.parent, x.shape[-1])
                    features = one.extract_features(model, head, is_reve, x, 8)
                    logits = head(features).numpy()
                    saved = p["test_logits"]
                    if np.allclose(saved, logits, atol=0.001, rtol=0.001):
                        verified += 1
                        predictions.append(saved.argmax(1))
                    else:
                        predictions.append(logits.argmax(1))
        else:
            model, head, is_reve = one.load_model(TEACHER, x.shape[-1])
            features = one.extract_features(model, head, is_reve, x, 8)
            pred = head(features).argmax(1).numpy()
            pooled = one.balanced_accuracy(y, pred)
            archived = json.loads((TEACHER / "plots/summary.json").read_text())
            np.testing.assert_allclose(pooled, archived["metrics_T1"]["test"]["balanced_acc"], atol=1e-8)
            predictions.append(pred)
        for subject in sorted(set(subjects)):
            cut = subjects == subject
            ba = one.balanced_accuracy(y[cut], np.stack(predictions)[:, cut]).mean()
            rows.append(
                {"configuration": config, "participant": subject, "seeds": len(predictions), "ba_pct": 100 * ba}
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_participant.csv", index=False)
    scores = frame.pivot(index="participant", columns="configuration", values="ba_pct")
    dist = pd.DataFrame(
        [
            {
                "configuration": c,
                "mean_pct": v.mean(),
                "min_pct": v.min(),
                "q25_pct": v.quantile(0.25),
                "median_pct": v.median(),
                "max_pct": v.max(),
                "below_50": int((v < 50).sum()),
            }
            for c, v in scores.items()
        ]
    )
    contrasts = pd.DataFrame([dict(configuration=f"{a} minus {b}", **paired(scores[a] - scores[b])) for a, b in PAIRS])
    pd.concat(
        [dist.assign(statistic="distribution"), contrasts.assign(statistic="paired_difference")], ignore_index=True
    ).to_csv(out / "summary.csv", index=False)
    report(
        out,
        "Effect of distillation on individual test participants",
        "uv run muwave research per-subject",
        "The analysis covers all 1,803 trials from 20 test participants, including the early recording runs. "
        f"CPU inference in dataset order matched {verified} of 15 student logit archives row by row "
        "(absolute and relative tolerances of 0.001). The analysis used archived logits for matching runs "
        "and the recomputed logits for the remainder. For each participant, balanced accuracy gives "
        "equal weight to each of the four classes. Student scores average the three training seeds. "
        "We evaluated REVE seed 0 on CPU in batches of eight. Its pooled balanced accuracy "
        f"({100 * pooled:.2f}%) matches the archived score.\n\n"
        + table(dist)
        + "\n\nPaired differences in pp. Percentile intervals resample 20 participants 10,000 times "
        "with NumPy seed 0, after averaging matched seeds. Counts compare unrounded values "
        "(numerical ties within 1e-10 pp).\n\n" + table(contrasts),
    )


if __name__ == "__main__":
    main()
