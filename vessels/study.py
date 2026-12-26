"""One isolated training or scoring job. No Modal dependencies."""

import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
import torch

from . import data, metrics, train
from .inference import predict
from .models import SKIPS, build
from .study_data import diameter, external_pairs, read_external, widths


def jobs(smoke, first_seed_only=False):
    if smoke:
        return [("fine", False, 42)]
    return [
        (name, rgb, seed)
        for name in SKIPS
        for rgb in (False, True)
        for seed in ((42,) if first_seed_only else (42, 43, 44))
    ]


def job_id(job):
    name, rgb, seed = job
    return f"{'rgb' if rgb else 'green'}/{name}/{seed}"


def calibration(model, name, pairs, stats, cfg):
    lo, hi, step = cfg["thresholds"]
    grid = np.round(np.arange(lo, hi + step / 2, step), 6).astype("float32")
    curves, recalls = [], []
    for pair in pairs:
        x, y, field = train.read_input(pair, cfg)
        p = predict(model, name, x, field, stats, cfg)
        bins = np.searchsorted(grid, p[field], side="right")

        def above(b):
            return np.bincount(b, minlength=len(grid) + 1)[:0:-1].cumsum()[::-1]

        count = above(bins)
        tp = above(bins[y[field]])
        recalls.append(tp / (y & field).sum())
        curves.append(tp / np.maximum(count, 1))
        curves[-1][count == 0] = np.nan
    # Admit only thresholds for which every validation image has defined precision.
    values = np.mean(curves, axis=0)
    return (
        grid.tolist(),
        [float(v) if np.isfinite(v) else None for v in values],
        np.mean(recalls, axis=0).tolist(),
    )


def match_precision(records):
    valid, base = [], []
    for row in records:
        p = np.array(row["precision"], float)
        keep = np.flatnonzero(np.isfinite(p))
        if not len(keep):
            raise ValueError("No valid precision threshold")
        valid.append((p, keep))
        idx = np.argmin(abs(np.array(row["grid"]) - row["threshold"]))
        if np.isfinite(p[idx]):
            base.append(p[idx])
    low = max(p[k].min() for p, k in valid)
    high = min(p[k].max() for p, k in valid)
    if low > high or not base:
        raise ValueError("No common validation precision range")
    target = float(np.clip(np.median(base), low, high))
    matches = []
    for row, (p, k) in zip(records, valid):
        i = min(k, key=lambda j: (abs(p[j] - target), -row["dice_curve"][j]))
        matches.append(
            {"target": target, "matched": row["grid"][i], "achieved": float(p[i])}
        )
    return matches


def load_best(folder, name, cfg, device):
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if state["config"] != cfg or state["name"] != name:
        raise ValueError("Checkpoint does not match job")
    model = build(name, cfg["width"], cfg["rgb"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def variants(x, field, dataset, ref, infer):
    native = infer(x)
    yield "native", native
    size = x.shape[1::-1]
    if dataset == "fives":
        for side in (1024, 512):
            small = cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA)
            yield (
                str(side),
                infer(cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)),
            )
    else:
        scale = ref["diameter"] / diameter(field)
        resized = cv2.resize(
            x,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        restored = cv2.resize(infer(resized), size, interpolation=cv2.INTER_LINEAR)
        yield "normalized", restored
        yield "fusion", (native + restored) / 2


def measurements(p, y, field, center, groups, bins, threshold):
    result = metrics.scores(p, y, field, threshold)
    hits = p[center] >= threshold
    for i, key in enumerate(("thin", "medium", "thick")):
        present = groups == i
        result[key] = hits[present].mean() if present.any() else np.nan
        result[key + "_n"] = int(present.sum())
    counts = np.bincount(bins, minlength=31)
    found = np.bincount(bins[hits], minlength=31)
    result["counts"] = json.dumps(counts.tolist())
    result["hits"] = json.dumps(found.tolist())
    return result


def evaluate(model, state, sets, work, ref, match, output):
    cfg, name = state["config"], state["name"]
    smoke = cfg["smoke"]
    with (
        ZipFile(output / "examples.zip", "w", ZIP_DEFLATED) as examples,
        (output / "scores.csv").open("w", newline="") as stream,
    ):
        writer = None
        for dataset in ("fives", "drive", "hrf"):
            pairs = (
                sets["test"]
                if dataset == "fives"
                else external_pairs(work / dataset, dataset)
            )
            for i, pair in enumerate(pairs[:1] if smoke else pairs):
                if i % 10 == 0:
                    print(dataset, i, "/", len(pairs), flush=True)
                if dataset == "fives":
                    x, y, field = train.read_input(pair, cfg)
                else:
                    x, y, field = read_external(pair, cfg["rgb"])
                center, w = widths(y, field)
                groups = np.searchsorted(ref["cuts"], w)
                bins = np.searchsorted(ref["edges"], w)

                def infer(a, field=field):
                    return predict(model, name, a, field, state["stats"], cfg)

                for strategy, p in variants(x, field, dataset, ref, infer):
                    for protocol, t in (
                        ("dice", state["threshold"]),
                        ("matched", match["matched"]),
                    ):
                        row = {
                            "dataset": dataset,
                            "image": pair[0].name,
                            "strategy": strategy,
                            "protocol": protocol,
                            "threshold": t,
                        }
                        row.update(measurements(p, y, field, center, groups, bins, t))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    if i == 0:
                        # Same central crop across all architectures, inputs and strategies.
                        h, b = field.shape
                        s = np.s_[
                            h // 2 - 256 : h // 2 + 256, b // 2 - 256 : b // 2 + 256
                        ]
                        gt = (y & field)[s]
                        pred = ((p >= state["threshold"]) & field)[s]
                        error = (
                            np.stack([pred, gt, pred & gt], axis=-1).astype("uint8")
                            * 255
                        )
                        examples.writestr(
                            f"{dataset}-{strategy}.png",
                            cv2.imencode(".png", error[:, :, ::-1])[1].tobytes(),
                        )
                        if strategy == "native":
                            colors = np.zeros((*field.shape, 3), "uint8")
                            colors[center] = np.array(
                                [[255, 185, 0], [20, 205, 245], [220, 90, 220]]
                            )[groups]
                            examples.writestr(
                                f"{dataset}-width.png",
                                cv2.imencode(".png", colors[s][:, :, ::-1])[
                                    1
                                ].tobytes(),
                            )


def execute(
    job, smoke, work, output, ref, match=None, device="cuda", *, checkpoint_root=None
):
    name, rgb, seed = job
    cfg = dict(train.config(smoke), rgb=rgb, seed=seed)
    sets = data.usable(data.manifest(work / "fives"))
    folder = (checkpoint_root or output) / ("smoke" if smoke else "full") / name
    if match is None:
        history = train.train(name, sets, cfg, output, accelerated=device == "cuda")
        model, state = load_best(folder, name, cfg, device)
        grid, precision, recall = calibration(
            model, name, sets["val"][:1] if smoke else sets["val"], state["stats"], cfg
        )
        return {
            "grid": grid,
            "precision": precision,
            "recall": recall,
            "threshold": state["threshold"],
            "epoch": state["epoch"],
            "parameters": state["parameters"],
            "dice_curve": history[state["epoch"] - 1]["curve"],
        }
    model, state = load_best(folder, name, cfg, device)
    evaluate(model, state, sets, work, ref, match, output)
    return dict(
        **match,
        threshold=state["threshold"],
        epoch=state["epoch"],
        parameters=state["parameters"],
    )
