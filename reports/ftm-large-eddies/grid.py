"""What the scripts of chapter 6 share: the station, its widths, and the files."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-gaussian-plume"))  # chapter 3: the releases, the curves

from grass import quantiles as quantiles, widths as widths

CONFIG = read_settings(__file__)
RATE, WIND, LETTER = CONFIG["station"]["rate"] / 3600, CONFIG["station"]["wind"], CONFIG["station"]["letter"]
PPM = CONFIG["ppm"]


def miss(a, b, axes=None):
    """|a − b| / |b| over the axes."""
    return np.sqrt(((a - b) ** 2).sum(axes) / (b**2).sum(axes))


def save(name, values):
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")


def plume(x, y, z, wide, tall, rate=RATE, wind=WIND):
    """The plume's formula for a leak on the ground   [kg/m3]. The widths are more than 0."""
    return rate / (np.pi * wind * wide * tall) * np.exp(-0.5 * (y / wide) ** 2 - 0.5 * (z / tall) ** 2)
