"""What the scripts of chapter 5 share: the settings, the releases of 1956, and the files."""

import json
import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
PLUME = HERE.parent / "ftm-gaussian-plume"
sys.path.append(str(PLUME))  # chapter 3: the releases of Project Prairie Grass

from grass import (
    ARCS as ARCS,
    CONFIG as GRASS,
    HEIGHTS as HEIGHTS,
    air as air,
    profile as profile,
    quantiles as quantiles,
    releases as releases,
    widths as widths,
    wind_at as wind_at,
)


CONFIG = read_settings(__file__)
STATION = CONFIG["station"]
# a day's air is warm below: the sign of 1/L, and not the clock, says which recipe holds
SOURCE, NOSE = GRASS["source"], GRASS["sampler"]


def save(name, values):
    (HERE / "fits").mkdir(exist_ok=True)
    text = json.dumps(values, default=lambda v: v.tolist(), allow_nan=False)
    (HERE / f"fits/{name}.json").write_text(text + "\n")


def factor(miss):
    """The typical factor between two numbers, from the differences of their logarithms:
    exp of their root mean square. 1 is perfect."""
    return float(np.exp(rms(miss)))
