"""Threshold selection and per-image evaluation on the retinal field."""

import numpy as np
from skimage.morphology import skeletonize

METRICS = ("dice", "precision", "recall", "ap", "cldice")


def sweep(p, y, field, thresholds):
    # Bin once. A score equal to a threshold is a positive prediction.
    bins = np.searchsorted(thresholds, p[field], side="right")
    target = y[field]

    def counts(indices):
        return np.bincount(indices, minlength=len(thresholds) + 1)[:0:-1].cumsum()[::-1]

    return 2 * counts(bins[target]) / np.maximum(1, counts(bins) + target.sum())


def choose(curves, thresholds):
    means = np.mean(curves, axis=0)
    i = min(
        range(len(means)),
        key=lambda j: (-means[j], round(abs(thresholds[j] - 0.5), 8), j),
    )
    return float(thresholds[i]), float(means[i])


def average_precision(p, y):
    if not y.any():
        return np.nan
    order = np.argsort(-p)
    end = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = np.cumsum(y[order])[end]
    return float(np.sum(np.diff(tp, prepend=0) * (tp / (end + 1))) / tp[-1])


def scores(p, y, field, threshold):
    if not np.isfinite(p[field]).all():
        raise ValueError("Non-finite probability")
    pred = (p >= threshold) & field
    truth = y & field
    tp = (pred & truth).sum()
    a, b = int(pred.sum()), int(truth.sum())
    sp, st = skeletonize(pred), skeletonize(truth)
    u = (sp & truth).sum() / max(1, sp.sum())
    v = (st & pred).sum() / max(1, st.sum())
    return {
        "dice": 2 * tp / (a + b) if a + b else np.nan,
        "precision": tp / a if a else np.nan,
        "recall": tp / b if b else np.nan,
        "ap": average_precision(p[field], truth[field]),
        "cldice": 2 * u * v / (u + v) if u + v else (0.0 if a + b else np.nan),
    }
