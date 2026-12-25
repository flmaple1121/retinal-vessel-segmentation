"""Check both FIVES runs and compare their predictions on the same test entries."""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from analyze import METRICS, ROOT, paired, read, subgroups, verify, write

RGB = ROOT / "rgb"
MODELS = ("fcn", "unet")
LABELS = ("green_fcn", "green_unet", "rgb_fcn", "rgb_unet")


def matched_scores():
    green_run, rgb_run = [json.loads((d / "run.json").read_text()) for d in (ROOT, RGB)]
    assert rgb_run["split"] == green_run["split"]
    assert rgb_run["config"] == dict(green_run["config"], rgb=True)
    names, green = verify()
    rgb_names, rgb = verify(RGB, MODELS)
    assert names == rgb_names
    green = green[1:]  # Exclude the handcrafted feature MLP.
    comparisons = read("rgb_vs_green.csv", RGB)
    assert len(comparisons) == len(MODELS) * len(METRICS)
    rows = []
    for model, before, after in zip(MODELS, green, rgb):
        change = after - before
        for image, row in zip(names, change):
            rows.append(dict(image=image, method=model, **dict(zip(METRICS, row))))
        for metric, x, y in zip(METRICS, before.T, after.T):
            (r,) = [
                row
                for row in comparisons
                if row["method"] == model and row["metric"] == metric
            ]
            assert (
                r["split"] == "test"
                and int(r["undefined_green"]) == int(r["undefined_rgb"]) == 0
            )
            keys = ("mean_green", "mean_rgb", "sd_green", "sd_rgb", "rgb_minus_green")
            np.testing.assert_allclose(
                [float(r[k]) for k in keys],
                [x.mean(), y.mean(), x.std(ddof=1), y.std(ddof=1), (y - x).mean()],
                atol=1e-12,
                rtol=0,
            )
    write("per_image_delta.csv", rows, RGB)
    return names, np.concatenate([green, rgb])


def plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ink = "#182d42"
    for i, (ax, name, color) in enumerate(
        zip(axes, ("FCN", "U-Net"), ("#b55020", "#007b78"))
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.set_axisbelow(True)
        ax.set_title(name, loc="left", fontweight="bold", color=color, pad=10)
        ax.set_yticks(range(5), ["Dice", "Precision", "Recall", "AP", "clDice"])
        ax.set(xlim=(-2.7, 4.7), ylim=(4.5, -0.5), xticks=range(-2, 5))
        ax.grid(axis="y", color="#e2e8ec")
        ax.axvline(0, color=ink, lw=1)
        for j, r in enumerate(rows[i * 5 : (i + 1) * 5]):
            mean, low, high = (
                100 * r[k] for k in ("mean_difference", "lower95", "upper95")
            )
            ax.plot([low, high], [j, j], lw=3, color=color)
            ax.scatter(mean, j, s=60, color=color, zorder=3)
            ax.text(
                high + 0.15,
                j,
                f"{mean:+.2f}",
                va="center",
                color=ink,
                fontweight="bold",
            )
    fig.suptitle(
        "RGB minus green on 200 test entries", color=ink, fontweight="bold", fontsize=15
    )
    fig.supxlabel(
        "Mean change in percentage points with 95% paired bootstrap intervals",
        color=ink,
        fontsize=11,
    )
    fig.savefig(RGB / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    names, scores = matched_scores()
    subgroups(names, scores, sys.argv[1] if len(sys.argv) > 1 else None, LABELS, RGB)
    # The final contrast compares the two models' input gains on each photograph.
    gains = scores[2:] - scores[:2]
    rows = paired(
        names,
        np.concatenate([scores, gains]),
        LABELS + ("fcn_gain", "unet_gain"),
        [(2, 0), (3, 1), (2, 3), (4, 5)],
        RGB,
    )
    plot(rows)
    print("Verified 600 baseline rows, 400 RGB rows and all 10 input comparisons.")
