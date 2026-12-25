import numpy as np
import torch

from .features import maps


def positions(length, patch, stride):
    if not 0 < stride <= patch <= length:
        raise ValueError("Tiles must cover the entire image")
    return sorted(set(range(0, length - patch + 1, stride)) | {length - patch})


def blend(x, patch, stride, predict):
    total = np.zeros(x.shape[:2], dtype="float32")
    count = np.zeros_like(total)
    for i in positions(x.shape[0], patch, stride):
        for j in positions(x.shape[1], patch, stride):
            tile = np.s_[i : i + patch, j : j + patch]
            total[tile] += predict(x[tile])
            count[tile] += 1
    return total / count


@torch.inference_mode()
def predict(model, name, x, mask, stats, cfg, cache=None):
    model.eval()
    device = next(model.parameters()).device
    mean, std = [np.asarray(v, dtype="float32") for v in stats]

    def apply(a):
        t = torch.as_tensor((a - mean) / std, device=device, dtype=torch.float32)
        if name != "mlp":
            t = t.movedim(-1, 1) if t.ndim == 4 else t[:, None]
        with torch.autocast(
            device.type, enabled=device.type == "cuda" and name != "mlp"
        ):
            logits = model(t)
        return logits.float().sigmoid().cpu().numpy()

    if name != "mlp":
        return blend(x, cfg["patch"], cfg["stride"], lambda a: apply(a[None])[0, 0])
    # Validation revisits the same field every epoch. Keep only in-field rows
    # on runtime-local storage, independent of weights and threshold.
    if cache is not None and cache.exists():
        f = np.load(cache, mmap_mode="r")
    else:
        f = maps(x, mask, cfg["filter_scale"])[mask]
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            with cache.with_suffix(".tmp").open("wb") as file:
                np.save(file, f)
            cache.with_suffix(".tmp").replace(cache)
    if f.shape != (int(mask.sum()), 10):
        raise ValueError("Invalid cached validation features")
    p = np.zeros_like(x)
    idx = np.flatnonzero(mask)
    for i in range(0, len(idx), 65536):
        ids = idx[i : i + 65536]
        p.ravel()[ids] = apply(f[i : i + 65536])[:, 0]
    return p
