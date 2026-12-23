"""PNGs in 256 colours, chosen from the figure itself."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np


if TYPE_CHECKING:
    from matplotlib.figure import Figure


def save_compact_png(figure: Figure, path: str | Path, **settings: Any) -> None:
    """Save a figure as a PNG in 256 colours, on a white background.

    The size on screen stays the same, and so do the colours to the eye. A figure with
    four maps takes a third to a half of the bytes of a full-colour PNG.

    Algorithm:
        1. Draw the figure in full colour.
        2. Choose 255 colours by median cut. A colour of n pixels counts ⌈n^0.4⌉ times,
           so that the rare ends of a colour scale get their share.
        3. Give each pixel a chosen colour, and pass its error on to its neighbours.

    Args:
        figure: The matplotlib figure.
        path: Where the PNG goes.
        settings: More arguments of `Figure.savefig`, such as `dpi`.
    """
    from PIL import Image

    # --- draw ---
    drawn = io.BytesIO()
    figure.savefig(drawn, format="png", facecolor="white", **settings)
    image = Image.open(drawn).convert("RGB")
    pixels = np.asarray(image)

    # --- choose the colours ---
    colours, count = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
    weighted = np.repeat(colours, np.ceil(count**0.4).astype(int), axis=0)
    side = int(np.ceil(np.sqrt(len(weighted))))
    square = np.resize(weighted, (side, side, 3)).astype(np.uint8)
    chosen = Image.fromarray(square).quantize(
        255, method=Image.Quantize.MEDIANCUT, kmeans=3
    )
    # A figure of few colours has a short palette: fill it up with white.
    table = np.full((256, 3), 255, dtype=np.uint8)
    entries = np.array(chosen.getpalette(), dtype=np.uint8).reshape(-1, 3)[:255]
    table[: len(entries)] = entries
    palette = Image.new("P", (1, 1))
    palette.putpalette(table.tobytes())

    # --- colour the pixels ---
    dithered = image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
    # The background keeps its white, with no specks from the errors passed on.
    index = np.where(pixels.min(axis=-1) == 255, 255, np.asarray(dithered))
    compact = Image.fromarray(index.astype(np.uint8), mode="P")
    compact.putpalette(table.tobytes())
    compact.save(path, optimize=True)
