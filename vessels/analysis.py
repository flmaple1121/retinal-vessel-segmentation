"""Aggregate completed runs locally. Preserve paired observations and training seeds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .study import job_id, jobs

KEYS = ["dataset", "strategy", "protocol", "input", "method"]
SCORES = ["dice", "precision", "recall", "ap", "cldice", "thin", "medium", "thick"]


def paired_effects(frame):
    index = ["dataset", "strategy", "protocol", "input", "image", "seed"]
    x = frame.pivot(index=index, columns="method", values="thin")
    x["fine_effect"] = 50 * ((x.fine - x.fcn) + (x.unet - x.coarse))
    x["coarse_effect"] = 50 * ((x.coarse - x.fcn) + (x.unet - x.fine))
    x["interaction"] = 100 * (x.unet - x.fine - x.coarse + x.fcn)
    return x.reset_index()


def interval(series, repeats=10000):
    """Resample photographs, retaining both official annotations for 32/48."""
    s = series.dropna()
    if s.empty:
        raise ValueError("No paired thin-vessel measurements")
    group = s.groupby(s.index.where(s.index != "48_A.png", "32_A.png"))
    totals, counts = group.sum().to_numpy(), group.size().to_numpy()
    idx = np.random.default_rng(42).integers(len(counts), size=(repeats, len(counts)))
    means = totals[idx].sum(1) / counts[idx].sum(1)
    return {
        "mean_pp": s.mean(),
        "low_pp": np.percentile(means, 2.5),
        "high_pp": np.percentile(means, 97.5),
        "entries": len(s),
        "photos": len(counts),
    }


def width_curve(frame, edges):
    n = np.asarray(frame.counts.map(json.loads).tolist())
    h = np.asarray(frame.hits.map(json.loads).tolist())
    ratios = np.divide(h, n, out=np.full(h.shape, np.nan), where=n > 0)
    # Display the open-ended last bin separately in the data table.
    return pd.DataFrame(
        {
            "upper": list(edges) + [np.inf],
            "recall": pd.DataFrame(ratios).mean(),
            "n_images": (n > 0).sum(0),
            "pixels": n.sum(0),
        }
    )


def check_rows(frame, smoke):
    expected = {"fives": 200, "drive": 20, "hrf": 45}
    for ds, count in expected.items():
        rows = frame[frame.dataset == ds]
        strategies = (
            {"native", "1024", "512"}
            if ds == "fives"
            else {"native", "normalized", "fusion"}
        )
        if (
            set(rows.strategy) != strategies
            or set(rows.protocol) != {"dice", "matched"}
            or rows.image.nunique() != (1 if smoke else count)
            or not (rows.groupby("image").size() == 6).all()
            or rows.duplicated(["image", "strategy", "protocol"]).any()
        ):
            raise ValueError(f"Incomplete or duplicated scores for {ds}")
    if set(frame.dataset) != set(expected):
        raise ValueError("Unexpected dataset")


def summarize(dest, smoke=False, first_seed_only=False):
    dest = Path(dest)
    frames, runs = [], []
    for job in jobs(smoke, first_seed_only):
        key = job_id(job)
        folder = dest / key
        df = pd.read_csv(folder / "scores.csv")
        check_rows(df, smoke)
        train = json.loads((folder / "training.json").read_text())
        record = json.loads((folder / "evaluation.json").read_text())
        if record["job"] != key or train["job"] != key:
            raise ValueError("Mismatched job output")
        runs.append(
            dict(
                **record,
                training_seconds=train["seconds"],
                precision_error=record["achieved"] - record["target"],
            )
        )
        frames.append(
            df.assign(method=job[0], input="rgb" if job[1] else "green", seed=job[2])
        )
    all_rows = pd.concat(frames, ignore_index=True)
    if not (all_rows.groupby(["dataset", "image"]).size() == 6 * len(frames)).all():
        raise ValueError("Unpaired image identities")
    all_rows.to_csv(dest / "per_image.csv", index=False)
    pd.DataFrame(runs).to_csv(dest / "runs.csv", index=False)
    byseed = all_rows.groupby(KEYS + ["seed"])[SCORES].mean()
    byseed.to_csv(dest / "by_seed.csv")
    byseed.groupby(level=KEYS).mean().to_csv(dest / "summary.csv")
    all_rows.groupby(KEYS + ["seed"])[["thin", "medium", "thick"]].count().to_csv(
        dest / "coverage.csv"
    )
    if not smoke:
        effects = paired_effects(all_rows)
        effects.to_csv(dest / "effects.csv", index=False)
        native = effects.query("dataset=='fives' and strategy=='native'")
        rows = []
        for protocol, group in native.groupby("protocol"):
            for channel in ("all", "green", "rgb"):
                subset = group if channel == "all" else group[group.input == channel]
                s = subset.groupby("image").fine_effect.mean()
                rows.append(dict(protocol=protocol, input=channel, **interval(s)))
        pd.DataFrame(rows).to_csv(dest / "primary.csv", index=False)
    print(
        f"Verified {len(frames)} jobs, {len(all_rows) // 2} probability maps, {len(all_rows)} scores in {dest}"
    )
