"""Verify Kaggle scores and compare fixed-checkpoint inference schedules."""

import hashlib
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from analyze import METRICS, ROOT, paired, verify

OUT = ROOT / "stride"
MODELS = ("green-fcn", "green-unet", "rgb-fcn", "rgb-unet")
STRIDES = (512, 384, 256)
COLORS = ("#af501b", "#236291", "#07816e")


def analyze():
    env = json.loads((OUT / "environment.json").read_text())
    assert not env["smoke"]
    df = pd.read_csv(OUT / "per_image.csv", float_precision="round_trip")
    df["model"] = df.channel + "-" + df.method
    assert len(df) == 2400 and df.split.eq("test").all()
    assert df.device.eq(np.where(df.stride == 256, "cuda:1", "cuda:0")).all()
    assert np.isfinite(df.inference_s).all() and (df.inference_s > 0).all()
    assert df[list(METRICS)].apply(lambda col: col.between(0, 1)).all().all()
    keys = ["channel", "method", "overlap_pct", "stride", "tiles"]
    means = df.groupby(keys)[[*METRICS, "inference_s"]].mean()
    saved = pd.read_csv(OUT / "summary.csv").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(means, saved, atol=1e-12, rtol=0)
    archive = (
        pd.read_csv(OUT / "paired_dice.csv")
        .set_index(["channel", "method", "image"])
        .sort_index()
    )
    pivot = df.pivot(
        index=["channel", "method", "image"], columns="stride", values="dice"
    )
    pivot.columns = pivot.columns.astype(str)
    for s in ("512", "256"):
        pivot[f"delta_{s}_vs_384"] = pivot[s] - pivot["384"]
    pivot["main_dice"] = pivot["384"]
    pivot["reference_delta"] = 0.0
    pd.testing.assert_frame_equal(
        pivot.rename_axis(columns=None), archive, atol=1e-12, rtol=0
    )
    names, green = verify()
    rgb_names, rgb = verify(ROOT / "rgb", ("fcn", "unet"))
    assert names == rgb_names
    labels, values, pairs = [], [], []
    for i, model in enumerate(MODELS):
        path = ROOT.parent / "weights" / (model + ".pt")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == env["checkpoints"][model]
        )
        channel, method = model.split("-")
        base = ROOT if channel == "green" else ROOT / "rgb"
        best = max(
            json.loads((base / method / "history.json").read_text()),
            key=lambda r: r["dice"],
        )
        for s in STRIDES:
            group = df[(df.model == model) & (df.stride == s)].sort_values("image")
            assert group.image.tolist() == names
            assert (
                group.epoch.eq(best["epoch"]).all()
                and group.threshold.eq(best["threshold"]).all()
            )
            assert (
                group.tiles.eq((1536 // s + 1) ** 2).all()
                and group.overlap_pct.eq((512 - s) * 100 // 512).all()
            )
            scores = group[list(METRICS)].to_numpy()
            if s == 384:
                np.testing.assert_array_equal(scores, [*green[1:], *rgb][i])
            labels.append(f"{model}-{s}")
            values.append(scores)
        pairs.extend([(3 * i, 3 * i + 1), (3 * i + 2, 3 * i + 1)])
    comparisons = pd.DataFrame(paired(names, values, labels, pairs, OUT))
    print(comparisons.query("metric=='dice'").to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, s, color in zip(axes, (512, 256), COLORS[::2]):
        d = comparisons[
            (comparisons.metric == "dice") & comparisons.model.str.endswith(str(s))
        ]
        x = d.mean_difference.to_numpy() * 100
        ax.errorbar(
            x,
            range(4),
            xerr=[x - d.lower95 * 100, d.upper95 * 100 - x],
            fmt="o",
            capsize=4,
            color=color,
            lw=2,
        )
        ax.axvline(0, color="0.5", lw=1)
        ax.set_yticks(range(4), ["Green FCN", "Green U-Net", "RGB FCN", "RGB U-Net"])
        ax.set(ylim=(3.55, -0.55), xlabel="Dice change (percentage points)")
        ax.set_title(f"{0 if s == 512 else 50}% vs 25% overlap", weight="bold")
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(OUT / "dice.png", dpi=160)


def spatial():
    sys.path.insert(0, str(ROOT.parent))
    import cv2

    from vessels import data

    files = data.files(data.prepare(ROOT.parent / "data"), "test")
    table = pd.read_csv(OUT / "per_image.csv").set_index(
        ["image", "channel", "method", "stride"]
    )
    examples = sorted(
        {path.name.split("-")[-1] for path in (OUT / "predictions").glob("*.png")}
    )
    assert len(examples) == 4
    axis = np.arange(2048) % 512
    edge = (axis < 16) | (axis >= 496)
    edge[:16] = edge[-16:] = False
    band = edge[:, None] | edge[None, :]
    rows = []
    for image in examples:
        _, y, field = data.read(files["test/" + image])
        fig, axes = plt.subplots(4, 3, figsize=(9, 11), layout="constrained")
        for i, model in enumerate(MODELS):
            channel, method = model.split("-")
            for j, s in enumerate(STRIDES):
                p = cv2.imread(str(OUT / "predictions" / f"{model}-{s}-{image}"), 0)
                assert p.shape == field.shape and np.isin(p, [0, 255]).all()
                pred = p > 0
                assert not pred[~field].any()
                truth = y & field
                ref = table.loc[(image, channel, method, s)]
                dice = 2 * (pred & truth).sum() / (pred.sum() + truth.sum())
                np.testing.assert_allclose(dice, ref.dice, rtol=0, atol=1e-12)
                for zone, mask in [("seam", band & field), ("interior", ~band & field)]:
                    rows.append(
                        {
                            "image": image,
                            "model": model,
                            "stride": s,
                            "zone": zone,
                            "pixels": mask.sum(),
                            "fp": (mask & pred & ~truth).sum(),
                            "fn": (mask & ~pred & truth).sum(),
                        }
                    )
                crop = np.s_[864:1184, 864:1184]
                t, b = truth[crop], pred[crop]
                a = np.full((*t.shape, 3), [14, 27, 42], dtype=np.uint8)
                a[b & t] = [210, 226, 228]
                a[b & ~t] = [255, 139, 52]
                a[~b & t] = [34, 191, 255]
                ax = axes[i, j]
                ax.imshow(a, interpolation="nearest")
                ax.set(xticks=[], yticks=[])
                if not i:
                    ax.set_title(
                        ["0% overlap", "25% overlap", "50% overlap"][j], weight="bold"
                    )
                if not j:
                    ax.set_ylabel(
                        ["Green FCN", "Green U-Net", "RGB FCN", "RGB U-Net"][i],
                        weight="bold",
                    )
        fig.suptitle(
            f"{image}   /   central 320 × 320 pixels\nWhite = correct vessel     Orange = false positive     Blue = missed vessel",
            fontsize=13,
        )
        fig.savefig(OUT / image, dpi=150)
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seams.csv", index=False)
    print(df.groupby(["zone", "stride"])[["pixels", "fp", "fn"]].sum())


if __name__ == "__main__":
    analyze()
    if "--spatial" in sys.argv:
        spatial()
