"""Small scoring helpers shared by the real-data validations."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def error_stats(err) -> dict:
    """Bias (mean), RMS, standard deviation and |error| percentiles of an error array (NaNs dropped)."""
    e = np.asarray(err, float)
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {
            "n": 0,
            "bias": np.nan,
            "rms": np.nan,
            "std": np.nan,
            "p50_abs": np.nan,
            "p90_abs": np.nan,
            "p95_abs": np.nan,
            "p99_abs": np.nan,
            "max_abs": np.nan,
        }
    a = np.abs(e)
    return {
        "n": int(e.size),
        "bias": float(e.mean()),
        "rms": float(np.sqrt(np.mean(e**2))),
        "std": float(e.std()),
        "p50_abs": float(np.percentile(a, 50)),
        "p90_abs": float(np.percentile(a, 90)),
        "p95_abs": float(np.percentile(a, 95)),
        "p99_abs": float(np.percentile(a, 99)),
        "max_abs": float(a.max()),
    }


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    m = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(m, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)
    return m


def per_class_scores(cm: np.ndarray, class_names: Sequence[str]) -> dict:
    """Precision, recall and F1 per class, plus accuracy and balanced accuracy (mean recall)."""
    cm = np.asarray(cm)
    out = {}
    recalls = []
    for i, c in enumerate(class_names):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else float("nan")
        rec = tp / cm[i].sum() if cm[i].sum() else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else float("nan")
        out[c] = {"precision": float(prec), "recall": float(rec), "f1": float(f1), "n": int(cm[i].sum())}
        if cm[i].sum():
            recalls.append(rec)
    out["_accuracy"] = float(np.trace(cm) / max(cm.sum(), 1))
    out["_balanced_accuracy"] = float(np.mean(recalls)) if recalls else float("nan")
    return out


def binary_scores(truth, pred) -> dict:
    """Agreement of two boolean arrays (truth = positive class)."""
    t, p = np.asarray(truth, bool), np.asarray(pred, bool)
    tp, tn = int((t & p).sum()), int((~t & ~p).sum())
    fp, fn = int((~t & p).sum()), int((t & ~p).sum())
    n = max(t.size, 1)
    return {
        "n": int(t.size),
        "accuracy": (tp + tn) / n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
    }


def format_confusion(cm: np.ndarray, class_names: Sequence[str]) -> str:
    """Confusion matrix plus per-class precision/recall as a Markdown table."""
    s = per_class_scores(cm, class_names)
    head = "| true \\ predicted | " + " | ".join(class_names) + " | recall | precision |"
    sep = "|" + "---|" * (len(class_names) + 3)
    rows = [head, sep]
    for i, c in enumerate(class_names):
        rows.append(
            f"| **{c}** | "
            + " | ".join(str(int(v)) for v in cm[i])
            + f" | {s[c]['recall']:.2f} | {s[c]['precision']:.2f} |"
        )
    rows.append(f"\naccuracy {s['_accuracy']:.3f}, balanced accuracy (mean recall) {s['_balanced_accuracy']:.3f}")
    return "\n".join(rows)
