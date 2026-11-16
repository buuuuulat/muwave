"""Classification and calibration metrics on plain numpy arrays."""

import numpy as np


EPS = 1e-12


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.log(probs[np.arange(len(labels)), labels] + EPS).mean())


def classification_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """Accuracy and calibration of `probs` [N, C] against integer `labels` [N]."""
    n, n_classes = probs.shape
    preds, conf = probs.argmax(1), probs.max(1)
    correct = preds == labels
    acc = float(correct.mean())

    confusion = np.zeros((n_classes, n_classes))
    np.add.at(confusion, (labels, preds), 1)
    recall = np.diag(confusion) / np.maximum(confusion.sum(1), 1)
    chance = float((confusion.sum(0) * confusion.sum(1)).sum() / n**2)  # agreement expected by chance

    # expected calibration error: |accuracy - confidence| averaged over equal-width confidence bins
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = sum((bins == b).mean() * abs(correct[bins == b].mean() - conf[bins == b].mean()) for b in np.unique(bins))
    return {
        "n": int(n),
        "acc": acc,
        "balanced_acc": float(recall[confusion.sum(1) > 0].mean()),
        "cohen_kappa": float((acc - chance) / (1 - chance + EPS)),
        "nll": nll(probs, labels),
        "mean_max_prob": float(conf.mean()),
        "overconfidence": float(conf.mean() - acc),  # 0 = calibrated on average
        "ece": float(ece),
    }


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature T minimizing the NLL of softmax(logits / T): grid search in log-space on [0.05, 20]."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))
    return float(grid[np.argmin([nll(softmax(logits, t), labels) for t in grid])])


def teacher_agreement(probs: np.ndarray, teacher_probs: np.ndarray) -> dict:
    """How closely the student follows the teacher: argmax agreement and KL(teacher || student)."""
    kl = (teacher_probs * (np.log(teacher_probs + EPS) - np.log(probs + EPS))).sum(1)
    return {
        "agreement": float((probs.argmax(1) == teacher_probs.argmax(1)).mean()),
        "kl": float(kl.mean()),
    }
