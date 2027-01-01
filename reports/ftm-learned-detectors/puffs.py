"""Ragged leaks: puffs of gas in a wind that wanders. Each has the gas that a smooth
plume of the same leak has, in another place."""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import ndtr

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-advanced-filters"))

CONFIG = read_settings(__file__)


def gusts(rng, steps, rule):
    """A wandering number for each step, with a spread of one (Ornstein and Uhlenbeck),
    times how strong these gusts are."""
    keep = np.exp(-CONFIG["every"] / np.exp(rng.uniform(*np.log(rule["lasts"]))))
    kicks = rng.normal(size=steps) * np.sqrt(1 - keep**2)
    kicks[0] = rng.normal()
    return rng.uniform(*rule["strong"]) * lfilter([1], [1, -keep], kicks)


def ragged(rng, unit, size, wind, reach):
    """ppm m that 1 kg/h makes on `reach` x `reach` pixels with the source in the
    middle, the wind blowing anywhere. `unit` is the kg m-2 of 1 ppm m and `size` the
    side of a pixel in m."""
    c, step = CONFIG, CONFIG["every"]
    far = reach / 2 * size * c["longer"]["reach"]
    steps = int(np.ceil(far / (wind * c["longer"]["slowest"]) / step))
    along, across = (
        wind * (base + gusts(rng, steps, c["slow"]) + gusts(rng, steps, c["fast"]))
        for base in (1.0, 0.0)
    )
    # where a puff is now: the wind that it has seen since it left, the last one first
    x = (np.cumsum(along[::-1]) - along[::-1] / 2) * step
    y = (np.cumsum(across[::-1]) - across[::-1] / 2) * step
    way = np.hypot(x, y)
    near, bend = c["spread"]["near"], c["spread"]["bend"]
    wide = near * way / np.sqrt(1 + bend * way)
    wide *= np.exp(rng.uniform(*np.log(c["wide"])))
    wide = np.maximum(wide, size / 8)
    gas = np.exp(rng.uniform(*c["uneven"]) * rng.normal(size=steps))
    gas *= step / 3600 / gas.mean()  # kg of 1 kg/h
    turn = rng.uniform(0, 2 * np.pi)
    east = np.cos(turn) * x - np.sin(turn) * y
    north = np.sin(turn) * x + np.cos(turn) * y
    edges = (np.arange(reach + 1) - reach / 2) * size
    inside = lambda at: np.diff(ndtr((edges - at[:, None]) / wide[:, None]), axis=1)
    return np.einsum("p,pr,pc->rc", gas, inside(north), inside(east)) / size**2 / unit
