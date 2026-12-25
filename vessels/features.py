"""Ten pixel features based on the thesis's Main_stare pipeline."""

import cv2
import numpy as np
from scipy import ndimage as ndi

NAMES = [
    "Inverted green",
    "Morlet 2",
    "Morlet 3",
    "Morlet 4",
    "Morlet 5",
    "Line",
    "Line + crossbar",
    "Hessian",
    "Matched filter",
    "Top-hat",
]


def line(radius, theta, cross=False):
    a = np.zeros((2 * radius + 1,) * 2, "uint8")
    v = np.array([np.cos(theta), np.sin(theta)])
    d = np.rint(radius * v / max(abs(v))).astype(int)
    cv2.line(a, tuple(radius - d), tuple(radius + d), 1)
    if cross:
        e = np.rint(v[::-1] * [-1, 1]).astype(int)
        cv2.line(a, tuple(radius - e), tuple(radius + e), 1)
    return a


def morlet(x, scale):
    # Complex Morlet modulus, elongation 2, angular frequency 3/scale.
    size = int(np.ceil(7 * scale)) * 2 + 1
    best = np.zeros_like(x)
    for angle in np.deg2rad(np.arange(0, 180, 10)):

        def response(phase, angle=angle):
            k = cv2.getGaborKernel(
                (size, size),
                scale,
                angle,
                2 * np.pi * scale / 3,
                0.5,
                phase,
                ktype=cv2.CV_32F,
            )
            return cv2.filter2D(x, -1, k)

        np.maximum(best, cv2.magnitude(response(0), response(np.pi / 2)), out=best)
    return best / scale


def hessian(x, factor):
    best = np.zeros_like(x)
    for s in np.array([1.0, 1.5, 2.0]) * factor:
        a, b, c = [
            ndi.gaussian_filter(x, s, order=o) * s**2 for o in [(2, 0), (1, 1), (0, 2)]
        ]
        delta = np.sqrt((a - c) ** 2 + 4 * b * b)
        low, high = (a + c - delta) / 2, (a + c + delta) / 2
        ok = (low < 0) & (abs(low) >= abs(high))
        ratio = np.divide(high, low, out=np.zeros_like(low), where=ok)
        score = np.exp(-2 * ratio**2) * (
            1 - np.exp(-(low**2 + high**2) / (2 * (12 / 255) ** 2))
        )
        np.maximum(best, np.where(ok, score, 0), out=best)
    return best


def maps(green, mask, factor=1.0):
    if not mask.all():
        # Extend nearest field values to avoid treating the aperture as a vessel.
        idx = ndi.distance_transform_edt(
            ~mask, return_distances=False, return_indices=True
        )
        green = green[tuple(idx)]
    x = 1 - green.astype("float32")
    layers = [x] + [morlet(x, a * factor) for a in (2, 3, 4, 5)]
    r = round(7 * factor)
    mean = cv2.blur(x, (2 * r + 1,) * 2)
    angles = np.arange(12) * np.pi / 12
    for cross in (False, True):
        peak = np.zeros_like(x)
        for t in angles:
            k = line(r, t, cross)
            np.maximum(
                peak, cv2.filter2D(x, -1, k.astype("float32") / k.sum()), out=peak
            )
        layers.append(peak - mean)
    layers.append(hessian(x, factor))
    s, length = 1.5 * factor, 9 * factor
    radius = int(np.ceil(np.hypot(3 * s, length / 2)))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    peak = np.zeros_like(x)
    for t in angles:
        u, v = xx * np.cos(t) + yy * np.sin(t), yy * np.cos(t) - xx * np.sin(t)
        valid = (abs(u) <= 3 * s) & (abs(v) <= length / 2)
        k = np.exp(-(u**2) / (2 * s * s))
        k = np.where(valid, k - k[valid].mean(), 0).astype("float32")
        np.maximum(peak, cv2.filter2D(x, -1, k), out=peak)
    layers.append(peak)
    layers.append(
        sum(
            cv2.morphologyEx(x, cv2.MORPH_TOPHAT, line(round(10 * factor), t))
            for t in np.arange(8) * np.pi / 8
        )
    )
    out = np.stack(layers, axis=-1)
    out[~mask] = 0
    return out


def sample(features, y, mask, fraction, rng):
    index = np.flatnonzero(mask)
    chosen = rng.choice(index, max(1, int(len(index) * fraction)), replace=False)
    return np.column_stack((features.reshape(-1, 10)[chosen], y.ravel()[chosen]))
