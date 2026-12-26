"""Modal CNN data pipeline. Keep validation on the original full-image grid."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import data
from .inference import positions
from .metrics import choose


def load_cache(pairs, rgb, fit):
    def decode(pair):
        x, y, field = data.read_uint8(pair, rgb)
        hist = None
        if fit:
            mask = field.view(np.uint8)
            # Each 2048-square image has fewer pixels than float32's exact integer range.
            hist = np.stack(
                [
                    cv2.calcHist([x], [c], mask, [256], [0, 256]).ravel()
                    for c in range(3 if rgb else 1)
                ]
            )
        return (x, y, field), hist

    images = []
    counts = np.zeros((3 if rgb else 1, 256), dtype=np.float64)
    with ThreadPoolExecutor(4) as pool:
        for i, (image, hist) in enumerate(pool.map(decode, pairs)):
            if i % 100 == 0:
                print("Caching images", i, "/", len(pairs), flush=True)
            images.append(image)
            if fit:
                counts += hist
    if not fit:
        return images, None
    values = np.arange(256, dtype=np.float32) / 255
    n = counts.sum(axis=1)
    mean = counts @ values / n
    std = np.sqrt(np.maximum(counts @ np.square(values) / n - mean**2, 1e-12))
    stats = (mean.tolist(), std.tolist()) if rgb else (mean.item(), std.item())
    return images, stats


class Crops:
    def __init__(self, images, cfg):
        self.images = images
        self.cfg = cfg

    def plan(self, epoch):
        # Sample in the parent so worker count and prefetch never affect the RNG sequence.
        rng = np.random.default_rng(self.cfg["seed"] + epoch)
        n = self.cfg["patch"]
        for index in rng.permutation(len(self.images)):
            mask = self.images[index][2]
            for i, j, flips in data.crop_plan(mask.shape, self.cfg, rng):
                if mask[i : i + n, j : j + n].any():
                    yield int(index), int(i), int(j), flips

    def __getitem__(self, item):
        index, i, j, flips = item
        n = self.cfg["patch"]
        x, y, m = [a[i : i + n, j : j + n] for a in self.images[index]]
        if x.ndim == 2:
            x = x[..., None]
        return np.concatenate((x, y[..., None], m[..., None]), axis=2), np.asarray(
            flips
        )


def unpack(packed, flips, mean, std):
    for axis in (0, 1):
        packed = torch.where(
            flips[:, axis, None, None, None], packed.flip(axis + 1), packed
        )
    x = (packed[..., :-2].float() / 255.0 - mean) / std
    return (
        x.movedim(-1, 1),
        packed[:, None, :, :, -2].float(),
        packed[:, None, :, :, -1].float(),
    )


def dice_curve(p, truth, field, grid):
    # The original sweep uses right insertion so a score on the threshold is positive.
    bins = torch.searchsorted(grid, p.contiguous(), right=True).float()

    def above(mask):
        # Exclude masked pixels and bin zero. Counts are exact for FIVES image sizes.
        counts = torch.histc(
            bins.masked_fill(~mask, 0), bins=len(grid), min=0.5, max=len(grid) + 0.5
        )
        return counts.flip(0).cumsum(0).flip(0).double()

    target = truth & field
    return 2 * above(target) / (above(field) + target.sum()).clamp_min(1)


@torch.inference_mode()
def validate_cached(model, images, stats, cfg, device):
    model.eval()
    grid = np.round(
        np.arange(
            cfg["thresholds"][0],
            cfg["thresholds"][1] + cfg["thresholds"][2] / 2,
            cfg["thresholds"][2],
        ),
        6,
    ).astype("float32")
    thresholds = torch.as_tensor(grid, device=device)
    mean, std = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in stats]
    n, stride = cfg["patch"], cfg["stride"]
    h, w = images[0][1].shape
    tiles = [(i, j) for i in positions(h, n, stride) for j in positions(w, n, stride)]
    count = torch.zeros((h, w), device=device)
    for i, j in tiles:
        count[i : i + n, j : j + n] += 1
    curves = []
    for x, y, m in images:
        image = torch.as_tensor(x, device=device).float() / 255.0
        if image.ndim == 2:
            image = image[..., None]
        image = (image - mean) / std
        total = torch.zeros_like(count)
        for start in range(0, len(tiles), 5):
            part = tiles[start : start + 5]
            batch = torch.stack([image[i : i + n, j : j + n] for i, j in part]).movedim(
                -1, 1
            )
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(batch)
            probs = logits.float().sigmoid()[:, 0]
            for (i, j), prob in zip(part, probs.unbind(0), strict=True):
                total[i : i + n, j : j + n] += prob
        curves.append(
            dice_curve(
                total / count,
                torch.as_tensor(y, device=device),
                torch.as_tensor(m, device=device),
                thresholds,
            )
        )
    curves = torch.stack(curves).cpu().numpy()
    threshold, dice = choose(curves, grid)
    return threshold, dice, curves.mean(axis=0).tolist()


class Pipeline:
    def __init__(self, pairs, validation, cfg, stats):
        started = time.perf_counter()
        rgb = cfg.get("rgb", False)
        train, fitted = load_cache(pairs, rgb, stats is None)
        self.validation, _ = load_cache(validation, rgb, False)
        self.stats = stats if stats is not None else fitted
        self.mean, self.std = [
            torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in self.stats
        ]
        self.crops = Crops(train, cfg)
        self.indices = []
        # Linux fork shares the read-only RAM cache. Workers never touch CUDA.
        self.loader = DataLoader(
            self.crops,
            batch_size=cfg["batch"],
            sampler=self.indices,
            num_workers=2,
            prefetch_factor=2,
            persistent_workers=True,
            pin_memory=True,
            multiprocessing_context="fork",
            generator=torch.Generator().manual_seed(cfg["seed"]),
        )
        self.cache_seconds = time.perf_counter() - started
        self.cache_gib = (
            sum(
                a.nbytes
                for group in (train, self.validation)
                for sample in group
                for a in sample
            )
            / 2**30
        )
        print(
            "RAM cache",
            round(self.cache_gib, 2),
            "GiB in",
            round(self.cache_seconds, 2),
            "s",
            flush=True,
        )

    def batches(self, epoch):
        then = time.perf_counter()
        self.wait = 0
        self.indices[:] = self.crops.plan(epoch)
        for packed, flips in self.loader:
            self.wait += time.perf_counter() - then
            yield unpack(
                packed.cuda(non_blocking=True),
                flips.cuda(non_blocking=True),
                self.mean,
                self.std,
            )
            then = time.perf_counter()
