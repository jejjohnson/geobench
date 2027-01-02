"""How fast the air gets rid of methane, a map a month: OH below the lid of the weather,
and the losses above it."""

import numpy as np
from air import AREA, CONFIG as AIR, HERE
from planet import maps

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MONTHS = np.repeat(
    np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
)  # of each day


def speed(warm):
    """How fast methane meets OH   [cm3/s], `warm` in K (Burkholder and others 2020)."""
    return CONFIG["rate"] * np.exp(-CONFIG["barrier"] / warm)


def monthly(daily):
    """The mean of each month of something daily."""
    return np.stack([daily[m == MONTHS].mean(0) for m in range(12)])


def weather():
    """A map a month of the warmth [K], and of the share of each box that lies below the
    lid of the weather."""
    file = np.load(HERE / "data/winds.npz")
    weight = file["mass"][:-1] * AIR["gravity"] / 100  # hPa
    top = np.cumsum(weight[:, ::-1], 1)[:, ::-1]  # at the floor of each layer
    below = np.clip((top - file["lid"][:, None]) / weight, 0, 1)
    return monthly(file["warm"]), monthly(below)


def losses(warm, below, oh=None):
    """What OH takes, and what goes above the weather   [1/s]. Twelve maps each."""
    oh = maps("oh") if oh is None else oh
    return speed(warm) * oh * below, maps("above") * (1 - below)


def lifetime(x, loss, mass):
    """How long the gas `x` would last, if only this loss were there   [years]."""
    return (x * mass).sum() / (x * mass * loss).sum() / (365 * 86400)


__all__ = ["AREA", "MONTHS", "lifetime", "losses", "monthly", "speed", "weather"]
