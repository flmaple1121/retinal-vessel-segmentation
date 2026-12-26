"""Verify the frozen seed-42 scores and regenerate paired contrasts and the figure."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from vessels.analysis import KEYS, SCORES, check_rows, interval


def verify(df):
    assert set(df.seed) == {42} and len(df) == 12720
    assert (
        np.isfinite(df[SCORES]).all().all()
        and df[SCORES].ge(0).all().all()
        and df[SCORES].le(1).all().all()
    )
    runs = pd.read_csv(HERE / "runs.csv").set_index("job")
    assert len(runs) == 8 and runs.target.nunique() == 1
    for (channel, method), part in df.groupby(["input", "method"]):
        check_rows(part, False)
        key = f"{channel}/{method}/42"
        run = runs.loc[key]
        train = json.loads((HERE / key / "training.json").read_text())
        assert train["job"] == key and train["epoch"] == run.epoch
        for protocol, t in [("dice", run.threshold), ("matched", run.matched)]:
            np.testing.assert_allclose(
                part.loc[part.protocol == protocol, "threshold"], t
            )
    fixed = df.groupby(["dataset", "image"])[
        ["thin_n", "medium_n", "thick_n", "counts"]
    ]
    assert fixed.nunique().eq(1).all().all() and fixed.size().eq(48).all()
    assert (
        df.groupby(["dataset", "image", "strategy", "method", "input"])
        .ap.nunique()
        .eq(1)
        .all()
    )
    summary = df.groupby(KEYS)[SCORES].mean()
    saved = pd.read_csv(HERE / "summary.csv").set_index(KEYS)[SCORES]
    pd.testing.assert_frame_equal(summary, saved.sort_index(), atol=1e-12, rtol=0)
    return summary


def contrasts(df):
    rows = []

    def add(ds, protocol, metric, contrast, delta, channel="all"):
        # First average the paired changes within each image, then resample photographs.
        x = 100 * delta.groupby(level="image").mean()
        rows.append(
            {
                "dataset": ds,
                "protocol": protocol,
                "metric": metric,
                "contrast": contrast,
                "input": channel,
                **interval(x),
                "positive": int((x > 0).sum()),
            }
        )

    for (ds, protocol), part in df.groupby(["dataset", "protocol"]):
        for metric in ("dice", "thin", "precision", "cldice", "ap"):
            table = part.pivot(
                index=["image", "input", "method"], columns="strategy", values=metric
            )
            for strategy in table.columns.drop("native"):
                add(
                    ds,
                    protocol,
                    metric,
                    strategy + " minus native",
                    table[strategy] - table.native,
                )
        if ds != "fives":
            continue
        native = part[part.strategy == "native"]
        for metric in ("thin", "dice", "cldice", "precision", "recall"):
            x = native.pivot(index=["image", "input"], columns="method", values=metric)
            fine = x.fine - x.fcn
            extra = x.unet - x.coarse
            for name, delta in [
                ("fine only minus FCN", fine),
                ("U-Net minus coarse only", extra),
                ("fine effect", (fine + extra) / 2),
                ("interaction", extra - fine),
                ("coarse effect", (x.coarse - x.fcn + x.unet - x.fine) / 2),
                ("U-Net minus FCN", x.unet - x.fcn),
            ]:
                add(ds, protocol, metric, name, delta)
                for channel in ["green", "rgb"]:
                    add(
                        ds,
                        protocol,
                        metric,
                        name,
                        delta.xs(channel, level="input"),
                        channel,
                    )
    out = pd.DataFrame(rows)
    primary = out.query("contrast=='fine effect' and metric=='thin'").set_index(
        ["protocol", "input"]
    )
    old = pd.read_csv(HERE / "primary.csv").set_index(["protocol", "input"])
    pd.testing.assert_frame_equal(
        primary[old.columns].sort_index(), old.sort_index(), atol=1e-10, rtol=0
    )
    return out


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")

    def panel(ax, items, title, xlabel):
        ax.axvline(0, color="#87909a", lw=1, ls="--")
        for i, (label, r, color) in enumerate(items):
            ax.plot([r.low_pp, r.high_pp], [i, i], lw=2, color=color)
            ax.scatter(r.mean_pp, i, color=color, s=42, zorder=3)
            ax.annotate(
                f"{r.mean_pp:+.2f}",
                (r.mean_pp, i),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
        ax.set_yticks(range(len(items)), [item[0] for item in items])
        ax.set_ylim(len(items) - 0.55, -0.75)
        ax.margins(x=0.16)
        ax.set_title(title, loc="left", pad=14, weight="bold")
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.15)

    teal, purple = "#006b65", "#6444a5"
    a = rows.query("metric=='thin' and input=='all' and dataset=='fives'").set_index(
        ["contrast", "protocol"]
    )
    items = []
    for contrast, label in [
        ("fine only minus FCN", "Without coarse skips"),
        ("U-Net minus coarse only", "With coarse skips"),
        ("fine effect", "Average"),
    ]:
        for protocol, tag, color in [
            ("dice", "Dice", teal),
            ("matched", "Matched", purple),
        ]:
            items.append((f"{label} · {tag}", a.loc[(contrast, protocol)], color))
    panel(
        axes[0],
        items,
        "Adding fine skips on FIVES",
        "Change in thin centerline recall (pp)",
    )
    b = rows.query("metric=='dice' and protocol=='dice' and input=='all'").set_index(
        ["dataset", "contrast"]
    )
    items = [
        (ds.upper() + " · " + s, b.loc[(ds, s + " minus native")], teal)
        for ds in ("drive", "hrf")
        for s in ("normalized", "fusion")
    ]
    panel(
        axes[1],
        items,
        "Changing scale on external images",
        "Change in Dice from native scale (pp)",
    )
    fig.savefig(HERE / "paired.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    data = pd.read_csv(HERE / "per_image.csv")
    verify(data)
    paired = contrasts(data)
    paired.to_csv(HERE / "contrasts.csv", index=False)
    plot(paired)
    print(
        "Verified the eight runs and reproduced all six primary estimates and intervals."
    )
