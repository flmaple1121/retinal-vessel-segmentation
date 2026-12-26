"""Prepare immutable input archives and train-only scale references."""

import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from . import data


def external_pairs(root, dataset):
    root = Path(root)
    if dataset == "drive":
        root = root / "training"
        return [
            (
                root / "images" / f"{i}_training.tif",
                root / "1st_manual" / f"{i}_manual1.gif",
                root / "mask" / f"{i}_training_mask.gif",
            )
            for i in range(21, 41)
        ]
    images = sorted(
        p for p in (root / "images").iterdir() if p.suffix.lower() == ".jpg"
    )
    if len(images) != 45:
        raise ValueError("Expected 45 HRF images")
    return [
        (p, root / "manual1" / f"{p.stem}.tif", root / "mask" / f"{p.stem}_mask.tif")
        for p in images
    ]


def read_external(pair, rgb):
    def load(path, mode):
        with Image.open(path) as im:
            return np.asarray(im.convert(mode))

    x = load(pair[0], "RGB")
    y, field = [load(p, "L") > 127 for p in pair[1:]]
    if (
        x.shape[:2] != field.shape
        or y.shape != field.shape
        or not (y & field).any()
        or y.all()
    ):
        raise ValueError(f"Bad image/mask pair: {pair}")
    return (x if rgb else x[:, :, 1]).astype("float32") / 255, y, field


def pack_drive(source, dest):
    with ZipFile(dest, "w") as archive:
        for triple in external_pairs(source, "drive"):
            for p in triple:
                archive.write(p, p.relative_to(source))


def diameter(field):
    return float(2 * np.sqrt(field.sum() / np.pi))


def widths(y, field):
    mask = y & field
    center = skeletonize(mask)
    # Precise Euclidean distance to the nearest background pixel.
    distance = cv2.distanceTransform(
        mask.astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    return center, 2 * distance[center] / np.float32(diameter(field))


def reference(pairs):
    sizes, values = [], []
    for i, pair in enumerate(pairs):
        if i % 25 == 0:
            print("Fitting width cutoffs", i, "/", len(pairs), flush=True)
        _, y, field = data.read(pair)
        sizes.append(diameter(field))
        values.append(widths(y, field)[1])
    q = np.percentile(np.concatenate(values), [33, 67, 99.9])
    return {
        "diameter": float(np.median(sizes)),
        "cuts": q[:2].tolist(),
        "edges": np.linspace(0, q[2], 31)[1:].tolist(),
        "images": len(pairs),
    }


def prepare(folder, drive_zip, hrf_zip):
    """Pack every manifest entry, but fit references on usable training data only."""
    root = data.prepare(folder / "source")
    sets = data.manifest(root)
    with ZipFile(folder / "fives.zip", "w") as archive:
        for pairs in sets.values():
            for pair in pairs:
                for p in pair:
                    archive.write(p, p.relative_to(root))
    for dataset, path in (("drive", drive_zip), ("hrf", hrf_zip)):
        with ZipFile(path) as archive:
            archive.extractall(folder / dataset)
        for pair in external_pairs(folder / dataset, dataset):
            read_external(pair, False)
    ref = reference(data.usable(sets)["train"])
    (folder / "reference.json").write_text(json.dumps(ref))
    return ref
