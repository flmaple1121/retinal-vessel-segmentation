"""Ten pixel features based on the thesis's Main_stare pipeline."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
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


def correlate_bank(x, radius):
    """Reuse the spectrum of one reflected image for all orientation filters."""
    if x.device.type == "cpu":

        def spatial(kernel):
            return torch.from_numpy(cv2.filter2D(x.numpy(), -1, kernel))

        return spatial
    h, w = x.shape
    pad = min((radius + 15) // 16 * 16, min(h, w) - 1)
    if pad < radius:
        raise ValueError("Image too small for the largest filter")
    a = F.pad(x[None, None], (pad,) * 4, mode="reflect")[0, 0]
    spectrum = torch.fft.rfft2(a)

    def correlate(kernel):
        k = torch.as_tensor(kernel, dtype=x.dtype, device=x.device)
        r = k.shape[0] // 2
        product = spectrum * torch.fft.rfft2(k, s=a.shape).conj()
        result = torch.fft.irfft2(product, s=a.shape)
        start = pad - r
        return result[start : start + h, start : start + w]

    return correlate


def morlet(x, scale, correlate):
    size = int(np.ceil(7 * scale)) * 2 + 1
    best = torch.zeros_like(x)
    for angle in np.deg2rad(np.arange(0, 180, 10)):
        responses = [
            correlate(
                cv2.getGaborKernel(
                    (size, size),
                    scale,
                    angle,
                    2 * np.pi * scale / 3,
                    0.5,
                    phase,
                    ktype=cv2.CV_32F,
                )
            )
            for phase in (0, np.pi / 2)
        ]
        best = torch.maximum(best, torch.hypot(*responses))
    return best / scale


def hessian(x, factor):
    best = torch.zeros_like(x)
    for s in np.array([1.0, 1.5, 2.0]) * factor:
        r = int(4 * s + 0.5)
        impulse = np.zeros((2 * r + 1,) * 2)
        impulse[r, r] = 1
        # The derivative kernels are independent of the photograph.
        kernels = np.stack(
            [
                ndi.gaussian_filter(impulse, s, order=o, mode="constant") * s**2
                for o in [(2, 0), (1, 1), (0, 2)]
            ]
        )
        padded = x
        for axis in (0, 1):
            ids = torch.arange(-r, x.shape[axis] + r, device=x.device)
            ids = torch.where(ids < 0, -1 - ids, ids)
            ids = torch.where(ids >= x.shape[axis], 2 * x.shape[axis] - 1 - ids, ids)
            padded = padded.index_select(axis, ids)
        weights = torch.as_tensor(kernels, dtype=x.dtype, device=x.device)
        # Crop the valid interior of the symmetric extension.
        freq = torch.fft.rfft2(padded)
        out = torch.fft.irfft2(
            freq * torch.fft.rfft2(weights, s=padded.shape).conj(), s=padded.shape
        )
        a, b, c = out[:, : x.shape[0], : x.shape[1]]
        delta = torch.sqrt((a - c) ** 2 + 4 * b * b)
        low, high = (a + c - delta) / 2, (a + c + delta) / 2
        ok = (low < 0) & (low.abs() >= high.abs())
        ratio = high / low.clamp_max(-1e-12)
        score = torch.exp(-2 * ratio**2) * (
            1 - torch.exp(-(low**2 + high**2) / (2 * (12 / 255) ** 2))
        )
        best = torch.maximum(best, torch.where(ok, score, 0))
    return best


def top_hat(x, kernel):
    if x.device.type == "cpu":
        return torch.from_numpy(cv2.morphologyEx(x.numpy(), cv2.MORPH_TOPHAT, kernel))
    h, w = x.shape
    r = len(kernel) // 2
    offsets = np.argwhere(kernel).tolist()
    result = x
    for op, fill in [(torch.minimum, float("inf")), (torch.maximum, -float("inf"))]:
        padded = F.pad(result, (r,) * 4, value=fill)
        result = torch.full_like(x, fill)
        for i, j in offsets:
            op(result, padded[i : i + h, j : j + w], out=result)
    return x - result


@torch.inference_mode()
def maps(green, mask, factor=1.0, device=None):
    if not mask.all():
        idx = ndi.distance_transform_edt(
            ~mask, return_distances=False, return_indices=True
        )
        green = green[tuple(idx)]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = 1 - torch.as_tensor(green, dtype=torch.float32, device=device)
    correlate = correlate_bank(x, int(np.ceil(35 * factor)))
    layers = [x] + [morlet(x, a * factor, correlate) for a in (2, 3, 4, 5)]
    r = round(7 * factor)
    mean = correlate(np.full((2 * r + 1,) * 2, 1 / (2 * r + 1) ** 2, "float32"))
    angles = np.arange(12) * np.pi / 12
    for cross in (False, True):
        peak = torch.zeros_like(x)
        for t in angles:
            k = line(r, t, cross)
            peak = torch.maximum(peak, correlate(k.astype("float32") / k.sum()))
        layers.append(peak - mean)
    layers.append(hessian(x, factor))
    s, length = 1.5 * factor, 9 * factor
    radius = int(np.ceil(np.hypot(3 * s, length / 2)))
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    peak = torch.zeros_like(x)
    for t in angles:
        u, v = xx * np.cos(t) + yy * np.sin(t), yy * np.cos(t) - xx * np.sin(t)
        valid = (abs(u) <= 3 * s) & (abs(v) <= length / 2)
        k = np.exp(-(u**2) / (2 * s * s))
        k = np.where(valid, k - k[valid].mean(), 0).astype("float32")
        peak = torch.maximum(peak, correlate(k))
    layers.append(peak)
    layers.append(
        sum(top_hat(x, line(round(10 * factor), t)) for t in np.arange(8) * np.pi / 8)
    )
    out = torch.stack(layers, dim=-1).cpu().numpy()
    out[~mask] = 0
    return out


def sample(features, y, mask, fraction, rng):
    index = np.flatnonzero(mask)
    chosen = rng.choice(index, max(1, int(len(index) * fraction)), replace=False)
    return np.column_stack((features.reshape(-1, 10)[chosen], y.ravel()[chosen]))
