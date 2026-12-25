"""Plot training diagnostics and score frozen models on complete images."""

import csv
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import data, features
from .inference import predict
from .metrics import METRICS, scores
from .models import build
from .train import read_input, setup

METHODS = ("mlp", "fcn", "unet")


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preview(pair, cfg):
    x, y, m = data.read(pair)
    f = features.maps(x, m, cfg["filter_scale"])
    fig, axes = plt.subplots(3, 4, figsize=(14, 11), layout="constrained")
    for ax, a, title in zip(
        axes.flat,
        [x, y, *np.moveaxis(f, -1, 0)],
        ["Green and field boundary", "Annotation", *features.NAMES],
    ):
        ax.imshow(a, cmap="gray")
        if ax is axes[0, 0]:
            ax.contour(m, levels=[0.5], colors="orange", linewidths=0.6)
        ax.set_title(title)
        ax.axis("off")
    return fig


def curves(folder, cfg, methods):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for name in methods:
        h = json.loads((folder / name / "history.json").read_text())
        best = max(h, key=lambda e: e["dice"])
        for ax, k in zip(axes, ("loss", "dice")):
            ax.plot([e["epoch"] for e in h], [e[k] for e in h], ".-", label=name)
        lo, hi, step = cfg["thresholds"]
        axes[2].plot(np.arange(lo, hi + step / 2, step), best["curve"], label=name)
    for ax, x, y in zip(
        axes,
        ["Epoch", "Epoch", "Threshold"],
        ["Training loss", "Validation Dice", "Validation Dice"],
    ):
        ax.set(xlabel=x, ylabel=y)
        ax.legend()
    fig.savefig(folder / "curves.png", dpi=150)
    plt.close(fig)


def comparison(pair, y, mask, predictions, path):
    rgb = cv2.imread(str(pair[0]))[:, :, ::-1]
    fig, axes = plt.subplots(
        3, 2 + len(predictions), figsize=(16, 10), layout="constrained"
    )
    crop = np.s_[768:1280, 768:1280]
    for j, (label, a) in enumerate(
        [("Fundus", rgb), ("Annotation", y), *predictions.items()]
    ):
        axes[0, j].set_title(label.upper())
        axes[0, j].imshow(a, cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(a[crop], cmap="gray", vmin=0, vmax=1)
        if j >= 2:
            axes[2, j].imshow(
                np.stack([a & ~y, a & y, y & ~a], axis=-1).astype("uint8")
                * mask[:, :, None]
                * 255
            )
    axes[2, 0].text(
        0.05,
        0.6,
        "Red   false positive\nBlue   missed vessel\nGreen   true positive",
        fontsize=13,
    )
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pr_points(p, y, mask):
    bins = np.minimum((p[mask] * 100).astype(int), 100)

    def cumulative(a):
        return np.bincount(a, minlength=101)[::-1].cumsum()

    tp = cumulative(bins[y[mask]])
    count = cumulative(bins)
    return tp / max(1, tp[-1]), np.divide(tp, count, out=np.ones(101), where=count > 0)


def load_models(sets, cfg, folder):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for name in ("fcn", "unet") if cfg.get("rgb") else METHODS:
        sub, key = setup(name, sets, cfg, folder)
        state = torch.load(sub / "best.pt", map_location="cpu", weights_only=True)
        if state["key"] != key or state["name"] != name:
            raise ValueError("Invalid checkpoint")
        latest = torch.load(sub / "latest.pt", map_location="cpu", weights_only=True)
        if len(latest["history"]) < cfg["epochs"] and latest["stale"] < cfg["patience"]:
            raise ValueError(f"{name} training unfinished")
        model = build(name, cfg["width"], cfg.get("rgb", False)).to(device)
        model.load_state_dict(state["model"])
        models[name] = (model, state)
    return models, sub.parent


def evaluate(sets, cfg, folder="runs"):
    sets = data.usable(sets)
    models, out = load_models(sets, cfg, folder)
    curves(out, cfg, models)
    split = "val" if cfg["smoke"] else "test"
    pairs = sets["val"][:1] if cfg["smoke"] else sets["test"]
    examples = {
        next(p[0].name for p in pairs if p[0].stem.endswith(g))
        for g in {p[0].stem[-1] for p in pairs}
    }
    rows = []
    pr = {k: [] for k in models}
    for i, pair in enumerate(pairs):
        if i % 10 == 0:
            print(split, i, "/", len(pairs), flush=True)
        x, y, m = read_input(pair, cfg)
        masks = {}
        for name, (model, state) in models.items():
            t = state["threshold"]
            p = predict(model, name, x, m, state["stats"], cfg)
            masks[name] = (p >= t) & m
            pr[name].append(pr_points(p, y, m))
            rows.append(
                dict(
                    split=split,
                    image=pair[0].name,
                    method=name,
                    epoch=state["epoch"],
                    parameters=state["parameters"],
                    threshold=t,
                    **scores(p, y, m, t),
                )
            )
        if pair[0].name in examples:
            comparison(pair, y, m, masks, out / (pair[0].stem + ".png"))
        write_csv(out / "per_image.csv", rows)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    for name in models:
        recall, precision = np.mean(pr[name], axis=0)
        ax.plot(recall, precision, label=name)
    ax.set(
        xlabel="Mean recall",
        ylabel="Mean precision",
        title=f"{split} - common threshold grid",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.savefig(out / "precision_recall.png", dpi=150)
    plt.close(fig)
    summary = []
    for name in models:
        for metric in METRICS:
            a = np.array([r[metric] for r in rows if r["method"] == name])
            v = a[np.isfinite(a)]
            summary.append(
                {
                    "split": split,
                    "method": name,
                    "metric": metric,
                    "mean": v.mean() if len(v) else np.nan,
                    "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                    "undefined": len(a) - len(v),
                }
            )
    write_csv(out / "summary.csv", summary)
    return summary
