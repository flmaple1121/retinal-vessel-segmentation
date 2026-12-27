"""Frozen FIVES CNNs, one inference schedule per T4."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import torch

from . import data
from .inference import positions, predict
from .metrics import scores
from .models import build
from .report import write_csv

SCHEDULE = ((512, 384), (256,))
WEIGHTS = {
    "green-fcn": "f04e41a3fc02b507ac71234aa2c78dd627b2fdead6e69fe79f30a40a31419ef4",
    "green-unet": "72ef57ff5953775fbdf1ba84dfd0700bca360d7d3735a5d9bf1f923c610be7b9",
    "rgb-fcn": "31737dc87ec4e950b25cd0a8c73fbbc01e406076e64a32d9119838ad34121875",
    "rgb-unet": "f14ece087d8437e27794417a5b2ebe04bb314667497dd57a228e186ec62cbd07",
}


def checkpoints(folder):
    states = {}
    for label, digest in WEIGHTS.items():
        path = Path(folder) / (label + ".pt")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint: {path}")
        state = torch.load(path, weights_only=True, map_location="cpu")
        base = Path("results/rgb" if label.startswith("rgb") else "results")
        manifest = (base / "run.json").read_text()
        if state["key"] != hashlib.sha256(manifest.encode()).hexdigest():
            raise ValueError(f"{label} does not match the main run")
        states[label] = state
        print(label, "epoch", state["epoch"], "threshold", round(state["threshold"], 2))
    return states


def evaluate(device, strides, states, pairs, split, out):
    models = {}
    for label, state in states.items():
        model = build(state["name"], 32, label.startswith("rgb"))
        model.load_state_dict(state["model"])
        models[label] = model.to(device).eval()

    rows = []
    examples = {}
    for image, _ in pairs:
        examples.setdefault(image.stem[-1], image.name)
    for i, pair in enumerate(pairs):
        image = pair[0].name
        if i % 5 == 0:
            print(device, strides, i + 1, "/", len(pairs), image, flush=True)
        rgb, y, field = data.read(pair, rgb=True)
        if field.shape != (2048, 2048):
            raise ValueError(f"Expected original FIVES dimensions for {image}")
        for label, model in models.items():
            state = states[label]
            name = state["name"]
            x = rgb if label.startswith("rgb") else rgb[:, :, 1].copy()
            t = state["threshold"]
            for stride in strides:
                cfg = {"patch": 512, "stride": stride}
                start = perf_counter()
                p = predict(model, name, x, field, state["stats"], cfg)
                elapsed = perf_counter() - start
                rows.append(
                    dict(
                        split=split,
                        image=image,
                        channel=label.split("-")[0],
                        method=name,
                        epoch=state["epoch"],
                        threshold=t,
                        stride=stride,
                        overlap_pct=100 * (512 - stride) // 512,
                        tiles=len(positions(2048, 512, stride)) ** 2,
                        device=device,
                        inference_s=elapsed,
                        **scores(p, y, field, t),
                    )
                )
                if image in examples.values():
                    path = out / f"{label}-{stride}-{image}"
                    if not cv2.imwrite(
                        str(path), ((p >= t) & field).astype("uint8") * 255
                    ):
                        raise OSError(path)
        write_csv(out / f"worker-{strides[0]}.csv", rows)
    return rows


def run(root, states, out, smoke=False):
    sets = data.usable(data.manifest(root))
    split = "val" if smoke else "test"
    pairs = sets[split][:1] if smoke else sets[split]
    for base in ("results", "results/rgb"):
        expected = json.loads((Path(base) / "run.json").read_text())["split"]
        if expected != {k: [p.name for p, _ in v] for k, v in sets.items()}:
            raise ValueError("Split differs from main")
    devices = ["cuda:0", "cuda:1"]
    if torch.cuda.device_count() < 2:
        if not smoke:
            raise RuntimeError("Select GPU T4 x2")
        devices = ["cpu", "cpu"]
        torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(evaluate, dev, strides, states, pairs, split, out)
            for dev, strides in zip(devices, SCHEDULE, strict=True)
        ]
        rows = [row for job in jobs for row in job.result()]
    if len(rows) != len(pairs) * 12:
        raise ValueError("Incomplete ablation")
    write_csv(out / "per_image.csv", rows)
    return rows
