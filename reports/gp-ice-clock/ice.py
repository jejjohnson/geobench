"""The readings of the ice core NGRIP: ages in thousand years before the year 2000, δ¹⁸O in ‰."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
SPAN = read_settings(__file__)["span"]


def readings(first=SPAN[0], last=SPAN[1]):
    """Ages and δ¹⁸O, for first < age ≤ last."""
    with np.load(HERE / "data/ngrip.npz") as file:
        age, y = file["age"] / 1000, file["isotopes"]
    there = (age > first) & (age <= last)
    return age[there], y[there]
