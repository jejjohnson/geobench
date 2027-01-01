"""What the pages of chapter 20 take from the fits of the 400 simulated plumes: the wind
that goes with a chain of puffs, and how wrong the chain itself is."""

import numpy as np
from balance import LEARN, calibrate, line
from inversion import CONFIG as USUAL, HERE, HOUR

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def fitted(name="straight"):
    """The fits of the 400 plumes: z, the error of the plume itself and the bars."""
    with np.load(HERE / "fits/plumes.npz") as f:
        return {k: f[f"{name}_{k}"] for k in ("z", "own", "bars")}


def line_of(z):
    """Q / U in kg/m of some fits."""
    middle, spread = USUAL["rate"]
    return middle * np.exp(spread * np.asarray(z)[..., 0])


def bar_of(bars):
    """How wrong the fits believe the logarithm of Q / U to be."""
    return USUAL["rate"][1] * np.sqrt(np.asarray(bars)[..., 0, 0])


def learned(wind, rates, name="straight"):
    """The effective wind of a chain, a U10 + b, and the scatter of ln(Q) that the chain
    causes by itself, from the half of the plumes that is there to learn from."""
    f = fitted(name)
    effective = rates / HOUR / line_of(f["z"])
    k = calibrate(wind[LEARN], effective[LEARN])
    off = np.log(line(k, wind) / effective)[LEARN]
    own = np.sqrt(np.mean(off**2 - bar_of(f["bars"])[LEARN] ** 2))
    return k, float(own)


def told_winds(wind):
    """The wind at 10 m of each plume as a weather model might have it."""
    rng = np.random.default_rng(CONFIG["seed"])
    return wind * np.exp(CONFIG["error"] * rng.normal(size=len(wind)))
