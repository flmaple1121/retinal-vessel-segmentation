"""Reproduce the paired test analysis from the published CSV files."""

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("mlp", "fcn", "unet")
METRICS = ("dice", "precision", "recall", "ap", "cldice")


def read(name, root=ROOT):
    with (root / name).open(newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows, root=ROOT):
    with (root / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(root=ROOT, models=MODELS):
    rows = read("per_image.csv", root)
    run = json.loads((root / "run.json").read_text())
    names = sorted(run["split"]["test"])
    summary = read("summary.csv", root)
    assert len(rows) == 200 * len(models) and len(names) == len(set(names)) == 200
    assert len(summary) == len(METRICS) * len(models) and not run["config"]["smoke"]
    values = []
    for model in models:
        history = json.loads((root / model / "history.json").read_text())
        best = max(history, key=lambda h: h["dice"])
        group = sorted(
            (r for r in rows if r["method"] == model), key=lambda r: r["image"]
        )
        assert [r["image"] for r in group] == names
        assert all(
            r["split"] == "test"
            and int(r["epoch"]) == best["epoch"]
            and float(r["threshold"]) == best["threshold"]
            for r in group
        )
        x = np.array([[float(r[k]) for k in METRICS] for r in group])
        assert ((x >= 0) & (x <= 1)).all()
        for k, v in zip(METRICS, x.T):
            (row,) = [r for r in summary if r["method"] == model and r["metric"] == k]
            assert row["split"] == "test" and int(row["undefined"]) == 0
            np.testing.assert_allclose(
                [v.mean(), v.std(ddof=1)],
                [float(row["mean"]), float(row["sd"])],
                rtol=0,
                atol=1e-12,
            )
        values.append(x)
    return names, np.stack(values)


def paired(names, values, models=MODELS, pairs=((2, 1), (1, 0), (2, 0)), root=ROOT):
    # Resample distinct photographs, keeping both annotations of one photo together.
    ids = ["32_A.png" if n == "48_A.png" else n for n in names]
    _, groups = np.unique(ids, return_inverse=True)
    count = len(set(ids))
    rng = np.random.default_rng(42)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=10000)[:, groups]
    weights = weights / weights.sum(axis=1, keepdims=True)
    rows = []
    for i, j in pairs:
        delta = values[i] - values[j]
        lower, upper = np.quantile(weights @ delta, [0.025, 0.975], axis=0)
        for k, metric in enumerate(METRICS):
            d = delta[:, k]
            rows.append(
                {
                    "model": models[i],
                    "reference": models[j],
                    "metric": metric,
                    "mean_difference": d.mean(),
                    "median_difference": np.median(d),
                    "lower95": lower[k],
                    "upper95": upper[k],
                    "wins": sum(d > 0),
                    "ties": sum(d == 0),
                    "losses": sum(d < 0),
                }
            )
    write("paired.csv", rows, root)
    return rows


def subgroups(names, values, workbook=None, models=MODELS, root=ROOT):
    rows = []

    def add(group, label, mask):
        part = values[:, mask, :]
        for model, x in zip(models, part):
            rows.append(
                dict(
                    group=group,
                    label=label,
                    n=len(x),
                    method=model,
                    **dict(zip(METRICS, x.mean(axis=0))),
                )
            )

    for g in "ADGN":
        add("diagnosis", g, [name.endswith("_" + g + ".png") for name in names])
    boundary = len(rows)
    if workbook:
        from openpyxl import load_workbook

        wb = load_workbook(workbook, read_only=True, data_only=True)
        quality = {
            f"{i}_{g}.png": flags.count(0)
            for g, i, *flags in list(wb["Test"].values)[1:]
        }
        wb.close()
        assert set(quality) == set(names)
        for count in range(4):
            add("quality_flags", count, [quality[n] == count for n in names])
        print(
            "Glaucoma entries with three flags:",
            sum(quality[n] == 3 and n.endswith("_G.png") for n in names),
        )
        for g in "ADGN":
            add(
                "no_flags_by_diagnosis",
                g,
                [quality[n] == 0 and n.endswith("_" + g + ".png") for n in names],
            )
        write("quality.csv", rows[boundary:], root)
    write("diagnosis.csv", rows[:boundary], root)


def plot(values, rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.18, top=0.81, wspace=0.47)
    ink = "#182d42"
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_axisbelow(True)
    for model, x, color in zip(
        ("MLP", "FCN", "U-Net"), values, ("#8a5d97", "#ca642f", "#007b78")
    ):
        ordered = np.sort(x[:, 0])
        left.plot(ordered, np.arange(1, 201) / 2, label=model, color=color, lw=2.3)
    left.set(
        xlabel="Dice score",
        ylabel="Test entries at or below score (%)",
        xlim=(0, 1),
        ylim=(0, 101),
    )
    left.grid(axis="y", color="#e2e8ec")
    left.legend(frameon=False, loc="upper left")
    left.set_title(
        "Distribution of Dice scores", loc="left", color=ink, fontweight="bold", pad=16
    )
    right.axvline(0, color=ink, lw=1)
    right.set_yticks(range(5), ["Dice", "Precision", "Recall", "AP", "clDice"])
    right.set_ylim(4.6, -0.6)
    right.set_xlim(-2.6, 3.8)
    right.grid(axis="y", color="#e2e8ec")
    for pos, row in enumerate(rows):
        diff, lo, hi = [100 * row[k] for k in ("mean_difference", "lower95", "upper95")]
        color = "#007b78" if diff > 0 else "#ca642f"
        right.plot([lo, hi], [pos, pos], lw=3, color=color)
        right.scatter(diff, pos, s=60, color=color, zorder=3)
        right.text(
            hi + 0.14, pos, f"{diff:+.2f}", va="center", color=color, fontweight="bold"
        )
    right.set_title("U-Net minus FCN", loc="left", color=ink, fontweight="bold", pad=16)
    right.set_xlabel("Mean difference in percentage points (95% interval)")
    fig.savefig(ROOT / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    names, values = verify()
    subgroups(names, values, sys.argv[1] if len(sys.argv) > 1 else None)
    plot(values, paired(names, values)[:5])
    print("Verified 600 paired scores and 15 summary rows.")
