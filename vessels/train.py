"""Training, checkpoint recovery and validation-only model selection."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import data, features
from .inference import predict
from .metrics import choose, sweep
from .models import build


def config(smoke=False):
    cfg = yaml.safe_load(Path("configs/fives.yaml").read_text())
    cfg["smoke"] = smoke
    if smoke:
        cfg.update(
            filter_scale=1.0,
            width=4,
            epochs=1,
            patches_per_image=1,
            sample_fraction=0.001,
        )
    return cfg


def save(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def setup(name, sets, cfg, folder):
    directory = Path(folder) / ("smoke" if cfg["smoke"] else "full")
    directory.mkdir(parents=True, exist_ok=True)
    split = {k: [str(p[0].name) for p in v] for k, v in sets.items()}
    text = json.dumps({"config": cfg, "split": split}, sort_keys=True, indent=2)
    manifest = directory / "run.json"
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError("Config or split changed. Use a new run directory.")
    if not manifest.exists():
        manifest.write_text(text)
    result = directory / name
    result.mkdir(exist_ok=True)
    return result, hashlib.sha256(text.encode()).hexdigest()


def samples(pair, index, cfg, folder):
    path = folder / f"{pair[0].stem}.npy"
    if not path.exists():
        x, y, m = data.read(pair)
        a = features.sample(
            features.maps(x, m, cfg["filter_scale"]),
            y,
            m,
            cfg["sample_fraction"],
            np.random.default_rng(cfg["seed"] + index),
        )
        with path.with_suffix(".tmp").open("wb") as out:
            np.save(out, a)
        path.with_suffix(".tmp").replace(path)
    return np.load(path)


def read_input(pair, cfg):
    return data.read(pair, rgb=True) if cfg.get("rgb") else data.read(pair)


def normalization(name, pairs, cfg, folder):
    total = squares = n = 0
    for i, pair in enumerate(pairs):
        if i % 50 == 0:
            print(name, "training statistics", i, "/", len(pairs), flush=True)
        if name == "mlp":
            x = samples(pair, i, cfg, folder)[:, :10]
        else:
            image, _, mask = read_input(pair, cfg)
            x = image[mask]
        total += x.sum(axis=0, dtype=np.float64)
        squares += np.square(x).sum(axis=0, dtype=np.float64)
        n += len(x)
    mean = total / n
    std = np.sqrt(np.maximum(squares / n - mean**2, 1e-12))
    return np.asarray(mean).tolist(), np.asarray(std).tolist()


def batches(name, pairs, cfg, folder, stats, rng):
    mean, std = [np.asarray(v, dtype="float32") for v in stats]

    def collate(patches):
        x, y, m = (np.stack(items) for items in zip(*patches))
        x = (x - mean) / std
        return (
            (np.moveaxis(x, -1, 1) if x.ndim == 4 else x[:, None]),
            y[:, None],
            m[:, None],
        )

    pending = []
    for i in rng.permutation(len(pairs)):
        if name == "mlp":
            a = samples(pairs[i], int(i), cfg, folder)
            rng.shuffle(a)
            for start in range(0, len(a), cfg["pixel_batch"]):
                rows = a[start : start + cfg["pixel_batch"]]
                yield (
                    (rows[:, :10] - mean) / std,
                    rows[:, 10:],
                    np.ones_like(rows[:, 10:]),
                )
        else:
            for patch in data.patches(read_input(pairs[i], cfg), cfg, rng):
                if not patch[2].any():
                    continue
                pending.append(patch)
                if len(pending) == cfg["batch"]:
                    yield collate(pending)
                    pending.clear()
    if pending:
        yield collate(pending)


def loss(logits, y, m, cnn):
    bce = (
        F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m
    ).sum() / m.sum()
    if not cnn:
        return bce
    p = logits.float().sigmoid()
    return bce + 1 - (2 * (p * y * m).sum() + 1) / (((p + y) * m).sum() + 1)


def validate(model, name, pairs, stats, cfg, cache_dir=None):
    lo, hi, step = cfg["thresholds"]
    grid = np.round(np.arange(lo, hi + step / 2, step), 6).astype("float32")
    curves = []
    for i, pair in enumerate(pairs):
        if i % 40 == 0:
            print(name, "validation", i, "/", len(pairs), flush=True)
        x, y, m = read_input(pair, cfg)
        cache = cache_dir / (pair[0].stem + ".npy") if cache_dir else None
        p = predict(model, name, x, m, stats, cfg, cache)
        curves.append(sweep(p, y, m, grid))
    t, d = choose(curves, grid)
    return t, d, np.mean(curves, axis=0).tolist()


def train(
    name, sets, cfg, folder="runs", stats=None, *, accelerated=False, profile=None
):
    sets = data.usable(sets)
    folder, key = setup(name, sets, cfg, folder)
    pairs, val = sets["train"], sets["val"]
    if cfg["smoke"]:
        pairs, val = pairs[:2], val[:1]
    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(name, cfg["width"], cfg.get("rgb", False)).to(device)
    if accelerated:
        from .accelerated import Pipeline, validate_cached

        model.to(memory_format=torch.channels_last)
    print(name, "device", device, flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    amp = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    latest = folder / "latest.pt"
    history, best, stale = [], -1, 0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["key"] != key or state["name"] != name:
            raise ValueError("Checkpoint mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if state["amp"] and amp.is_enabled():
            amp.load_state_dict(state["amp"])
        torch.set_rng_state(state["rng"])
        history, best, stale, stats = [
            state[k] for k in ("history", "best", "stale", "stats")
        ]
    pipeline = None
    if accelerated:
        print(
            f"{folder}: {'resumed' if history else 'fresh'} at epoch {len(history) + 1}, batch={cfg['batch']}, lr={cfg['lr']}",
            flush=True,
        )
        if stale >= cfg["patience"] or len(history) >= cfg["epochs"]:
            return history
        pipeline = Pipeline(pairs, val, cfg, stats)
        stats = pipeline.stats
        if profile is not None:
            profile.update(
                cache_seconds=pipeline.cache_seconds, cache_gib=pipeline.cache_gib
            )
    elif stats is None:
        stats = normalization(name, pairs, cfg, folder)
    cache_dir = None
    if name == "mlp" and not cfg["smoke"]:
        import shutil
        import tempfile

        storage = Path(tempfile.gettempdir()) / "fives-validation" / key
        if storage.exists() or shutil.disk_usage(storage.parents[1]).free > 22 * 2**30:
            cache_dir = storage
    for epoch in range(len(history), cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        model.train()
        losses = []
        if pipeline:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        rng = np.random.default_rng(cfg["seed"] + epoch)
        stream = (
            pipeline.batches(epoch)
            if pipeline
            else batches(name, pairs, cfg, folder, stats, rng)
        )
        for batch in stream:
            if pipeline:
                x, y, m = batch
            else:
                x, y, m = (
                    torch.as_tensor(z, device=device, dtype=torch.float32)
                    for z in batch
                )
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                value = loss(model(x), y, m, name != "mlp")
            if not pipeline and not torch.isfinite(value):
                raise ValueError("Non-finite training loss")
            amp.scale(value).backward()
            amp.step(opt)
            amp.update()
            losses.append(value.detach() if pipeline else value.item())
            if (pipeline or cfg.get("rgb")) and len(losses) % 100 == 0:
                running = (
                    torch.stack(losses).mean().item() if pipeline else np.mean(losses)
                )
                if not np.isfinite(running):
                    raise ValueError("Non-finite training loss")
                print(
                    name,
                    "epoch",
                    epoch + 1,
                    "batch",
                    len(losses),
                    "loss",
                    round(float(running), 4),
                    flush=True,
                )
        if not losses:
            raise ValueError("No training batches")
        if pipeline:
            losses = torch.stack(losses).cpu().tolist()
            if not np.isfinite(losses).all():
                raise ValueError("Non-finite training loss")
            validation_start = time.perf_counter()
            t, d, curve = validate_cached(
                model, pipeline.validation, stats, cfg, device
            )
            validation_end = time.perf_counter()
        else:
            t, d, curve = validate(model, name, val, stats, cfg, cache_dir)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "dice": d,
                "threshold": t,
                "curve": curve,
            }
        )
        print(
            name,
            epoch + 1,
            "loss",
            round(history[-1]["loss"], 4),
            "val Dice",
            round(d, 4),
            flush=True,
        )
        state = {
            "name": name,
            "key": key,
            "model": model.state_dict(),
            "stats": stats,
            "threshold": t,
            "config": cfg,
            "epoch": epoch + 1,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
        if d > best:
            best, stale = d, 0
            save(state, folder / "best.pt")
        else:
            stale += 1
        save(
            dict(
                **state,
                optimizer=opt.state_dict(),
                amp=amp.state_dict(),
                rng=torch.get_rng_state(),
                history=history,
                best=best,
                stale=stale,
            ),
            latest,
        )
        if pipeline:
            end = time.perf_counter()
            timing = {
                "epoch": epoch + 1,
                "batches": len(losses),
                "seconds": end - start,
                "loader_wait": pipeline.wait,
                "step_wall": validation_start - start - pipeline.wait,
                "validation": validation_end - validation_start,
                "checkpoint": end - validation_end,
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "loss": history[-1]["loss"],
                "dice": d,
                "threshold": t,
            }
            if profile is not None:
                timing["utilization"] = profile["monitor"].mean(start, end)
                timing["train_utilization"] = profile["monitor"].mean(
                    start, validation_start
                )
                timing["validation_utilization"] = profile["monitor"].mean(
                    validation_start, validation_end
                )
                profile["epochs"].append(timing)
            print("Epoch profile", json.dumps(timing), flush=True)
    (folder / "history.json").write_text(json.dumps(history))
    return history
