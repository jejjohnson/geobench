"""Save a matplotlib figure as a small PNG: 256 colours chosen from the figure itself.

    from small_png import save
    save(fig, path, dpi=130)

The size on screen stays the same, and so do the colours to the eye. A figure with four maps
takes a third to a half of the bytes of a full-colour PNG.
"""

import io

import numpy as np
from PIL import Image


def save(fig, path, **settings):
    full = io.BytesIO()
    fig.savefig(full, format="png", facecolor="white", **settings)
    image = Image.open(full).convert("RGB")
    colours, count = np.unique(np.asarray(image).reshape(-1, 3), axis=0, return_counts=True)
    # Count a common colour less than its pixels, so that the rare ends of a scale get their share.
    chosen = np.repeat(colours, np.ceil(count**0.4).astype(int), axis=0)
    side = int(np.ceil(np.sqrt(len(chosen))))
    sample = Image.fromarray(np.resize(chosen, (side, side, 3)).astype(np.uint8))
    entries = np.array(sample.quantize(255, method=Image.Quantize.MEDIANCUT, kmeans=3).getpalette()).reshape(-1, 3)
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.vstack([entries, [[255, 255, 255]]]).astype(np.uint8).tobytes())
    small = image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
    white = np.asarray(image).min(axis=-1) == 255  # the background stays white, with no specks
    final = Image.fromarray(np.where(white, 255, np.asarray(small)).astype(np.uint8), mode="P")
    final.putpalette(small.getpalette())
    final.save(path, optimize=True)
