"""One architecture switch keeps the convolutional baselines matched."""

import torch
from torch import nn


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.ReLU(),
    )


class EncoderDecoder(nn.Module):
    def __init__(self, width, skip, rgb=False):
        super().__init__()
        self.skip = skip
        channels = [width * 2**i for i in range(5)]
        self.down = nn.ModuleList(
            block(a, b) for a, b in zip([3 if rgb else 1] + channels, channels)
        )
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(2 * c, c, 2, 2) for c in channels[-2::-1]
        )
        self.decode = nn.ModuleList(
            block(2 * c if skip else c, c) for c in channels[-2::-1]
        )
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        saved = []
        for layer in self.down[:-1]:
            x = layer(x)
            if self.skip:
                saved.append(x)
            x = self.pool(x)
        x = self.down[-1](x)
        for up, decode in zip(self.up, self.decode):
            x = up(x)
            x = decode(torch.cat((x, saved.pop()), 1) if self.skip else x)
        return self.head(x)


def build(name, width=32, rgb=False):
    if name == "mlp":
        return nn.Sequential(
            nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 4), nn.Tanh(), nn.Linear(4, 1)
        )
    if name not in ("fcn", "unet"):
        raise ValueError(name)
    return EncoderDecoder(width, name == "unet", rgb)
