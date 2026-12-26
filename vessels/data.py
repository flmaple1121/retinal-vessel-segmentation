"""FIVES indexing and deterministic image-level partitioning."""

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .download import download, extract

cv2.setNumThreads(2)


def root_at(folder):
    for p in Path(folder).rglob("train"):
        if p.is_dir() and p.name.lower() == "train" and (p.parent / "test").exists():
            return p.parent


def prepare(folder="data", attached=None):
    if attached and Path(attached).is_dir():
        root = root_at(attached)
        if not root:
            raise ValueError("Select the directory containing train and test")
        return root
    root = root_at(folder)
    if root is None:
        extract(attached or download(folder), folder)
        root = root_at(folder)
    if not root:
        raise OSError("Missing train/test directories")
    return root


def files(root, split):
    folders = {d.name.lower(): d for d in (Path(root) / split).iterdir() if d.is_dir()}
    originals, labels = [
        {p.name: p for p in folders[key].glob("*.png")}
        for key in ("original", "ground truth")
    ]
    if originals.keys() != labels.keys():
        raise ValueError(f"Unpaired files in {split}")
    return {f"{split}/{k}": (p, labels[k]) for k, p in originals.items()}


# Byte-identical photographs in Figshare file 34969398, with separate masks.
DUPLICATES = [(118, 34), (121, 61), (132, 39), (53, 97), (55, 134)]


def partition(keys, seed):
    groups = {}
    out = {}
    for key in sorted(keys):
        phase, name = key.split("/")
        if phase == "test":
            out[key] = "test"
        else:
            groups.setdefault(Path(name).stem.split("_")[-1], []).append(key)
    rng = np.random.default_rng(seed)
    for group in groups.values():
        rng.shuffle(group)
        for i, key in enumerate(group):
            out[key] = "val" if i < round(len(group) / 5) else "train"
    # Swap one same-diagnosis singleton per crossing to retain the fixed counts.
    repeated = {f"train/{i}_A.png" for pair in DUPLICATES for i in pair}
    for a, b in DUPLICATES:
        left, right = f"train/{a}_A.png", f"train/{b}_A.png"
        if left in out and right in out and out[left] != out[right]:
            other = next(
                k
                for k in sorted(out, reverse=True)
                if k.endswith("_A.png") and k not in repeated and out[k] == out[left]
            )
            out[right], out[other] = out[other], out[right]
    return out


def manifest(root, path="splits/fives.csv", seed=42, create=False):
    pairs = files(root, "train") | files(root, "test")
    split = partition(pairs, seed)
    if [list(split.values()).count(k) for k in ("train", "val", "test")] != [
        480,
        120,
        200,
    ]:
        raise ValueError("Unexpected FIVES split counts")
    rows = [(k, split[k]) for k in sorted(split)]
    if create:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "split"])
            w.writerows(rows)
    with open(path, newline="") as f:
        if list(csv.reader(f))[1:] != [list(row) for row in rows]:
            raise ValueError("Split differs from pinned manifest")
    return {s: [pairs[k] for k, v in rows if v == s] for s in ("train", "val", "test")}


def field(rgb):
    contours, _ = cv2.findContours(
        (cv2.inRange(rgb, (0, 0, 0), (10, 10, 10)) == 0).astype("uint8"),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        raise ValueError("No visible retinal field")
    return cv2.drawContours(
        np.zeros(rgb.shape[:2], "uint8"),
        [max(contours, key=cv2.contourArea)],
        -1,
        1,
        -1,
    ).astype(bool)


def read_uint8(pair, rgb=False):
    bgr = cv2.imread(str(pair[0]))
    y = cv2.imread(str(pair[1]), cv2.IMREAD_GRAYSCALE)
    if bgr is None or y is None or bgr.shape[:2] != y.shape:
        raise ValueError(str(pair))
    x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if rgb else bgr[:, :, 1].copy()
    return x, y > 127, field(bgr)


def read(pair, rgb=False):
    x, y, mask = read_uint8(pair, rgb)
    return x.astype("float32") / 255, y, mask


BLANK_MASKS = {"447_G.png", "448_G.png"}


def usable(sets):
    """Keep the original manifest intact and quarantine the two blank masks."""
    return {
        k: [p for p in v if k == "test" or p[0].name not in BLANK_MASKS]
        for k, v in sets.items()
    }


def audit(sets):
    seen = {}
    for split, pairs in sets.items():
        excluded = 0
        for i, pair in enumerate(pairs):
            if i % 100 == 0:
                print("Audit", split, i, "/", len(pairs), flush=True)
            digest = hashlib.sha256(pair[0].read_bytes()).hexdigest()
            if digest in seen and seen[digest][0] != split:
                raise ValueError(f"Duplicate: {pair[0]}, {seen[digest]}")
            seen[digest] = (split, pair[0])
            raw = cv2.imread(str(pair[1]), cv2.IMREAD_GRAYSCALE)
            if raw is None or ((raw != 0) & (raw != 255)).any():
                raise ValueError(f"Nonbinary annotation: {pair[1]}")
            x, y, m = read(pair)
            if not y.any() and pair[0].name in BLANK_MASKS:
                print("Blank mask:", split, pair[0].name, flush=True)
            elif x.shape != (2048, 2048) or not y.any() or y.all():
                raise ValueError(str(pair))
            excluded += int((y & ~m).sum())
        print(split, len(pairs), "excluded annotated pixels", excluded, flush=True)


def crop_plan(shape, cfg, rng):
    n = cfg["patch"]
    h, w = shape[:2]
    for _ in range(cfg["patches_per_image"]):
        i, j = rng.integers([h - n + 1, w - n + 1])
        yield i, j, (rng.random() < 0.5, rng.random() < 0.5)


def patches(image, cfg, rng):
    n = cfg["patch"]
    for i, j, flips in crop_plan(image[0].shape, cfg, rng):
        a = [x[i : i + n, j : j + n] for x in image]
        for axis, flip in enumerate(flips):
            if flip:
                a = [np.flip(x, axis) for x in a]
        yield tuple(x.copy() for x in a)
