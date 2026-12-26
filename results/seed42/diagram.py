"""Render the skip layouts from the repository root with python -m results.seed42.diagram."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from vessels.models import SKIPS

ink, muted, fine, coarse = "#132D46", "#47617A", "#007869", "#7343B2"
fig, ax = plt.subplots(figsize=(14, 6.4))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 1400), ylim=(640, 0))
ax.axis("off")


def label(x, y, s, size=13, color=ink, bold=False, align="center"):
    ax.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
    )


def box(x, y, w, h, color):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            "round,pad=0,rounding_size=8",
            fc=color,
            ec="none",
        )
    )


def arrow(a, b, color=muted):
    ax.annotate(
        "",
        b,
        a,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 2,
            "mutation_scale": 14,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


label(26, 38, "Four ways to connect the encoder and decoder", 21, ink, True, "left")
label(
    26,
    79,
    "Each layout was trained twice, once on the green channel and once on RGB.",
    14,
    muted,
    align="left",
)
label(82, 180, "Feature grid", 12, muted, True)
for i in range(5):
    side = 512 >> i
    label(82, 229 + 75 * i, f"{side} × {side}", 12, muted)

for j, (key, title) in enumerate(
    zip(("fcn", "fine", "coarse", "unet"), ("FCN", "Fine only", "Coarse only", "U-Net"))
):
    x = 299 + 308 * j
    box(x, 336, 292, 450, "#F2F6FA")
    label(x, 141, title, 16, ink, True)
    label(x - 87, 180, "Encoder", 12, muted)
    label(x + 87, 180, "Decoder", 12, muted)
    for i in range(4):
        y = 229 + i * 75
        for sign, prefix, fill in [(-1, "E", ink), (1, "D", "#315C84")]:
            cx = x + sign * 87
            box(cx, y, 66, 36, fill)
            label(cx, y, f"{prefix}{i + 1}", 13, "white", True)
        if i < 3:
            arrow((x - 87, y + 18), (x - 87, y + 56))
            arrow((x + 87, y + 57), (x + 87, y + 19))
        if i in SKIPS[key]:
            color = fine if i < 2 else coarse
            arrow((x - 54, y + 7), (x + 53, y + 7), color)
            label(x, y - 9, f"S{i + 1}", 12, color, True)
    arrow((x - 87, 472), (x - 52, 510))
    arrow((x + 52, 510), (x + 87, 473))
    box(x, 529, 148, 36, "#D9E4EF")
    label(x, 529, "Bottleneck", 12, ink, True)

for x, color, caption in [
    (34, muted, "Shared path"),
    (280, fine, "Fine skips"),
    (505, coarse, "Coarse skips"),
]:
    arrow((x, 600), (x + 45, 600), color)
    label(x + 58, 600, caption, 13, color, True, "left")
label(1060, 600, "Each skip joins features at the same resolution.", 13, muted)
fig.savefig(Path(__file__).with_name("architectures.png"), dpi=150, facecolor="white")
