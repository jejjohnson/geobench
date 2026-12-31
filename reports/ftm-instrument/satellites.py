"""The satellites of the chapter, and the leak that one pixel can tell from noise."""

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
COLUMN = CONFIG["background"] * CONFIG["molar_mass"]  # kg/m2 of methane above every place
HOUR = 3600.0  # s
SATELLITES = CONFIG["list"]


def width(name):
    """The side of a square with the area of the satellite's pixel, m."""
    a, b = SATELLITES[name]["pixel"]
    return float(np.sqrt(a * b))


def in_pixel(rate, wind, side):
    """The extra column in the pixel that a leak blows through, kg/m2. `rate` in kg/h, `wind` in m/s, `side` in m."""
    return rate / HOUR / (wind * side)


def smallest(precision, wind, side, times):
    """The leak whose column in one pixel is `times` the noise, kg/h. `precision` in % of the background."""
    return times * precision / 100 * COLUMN * wind * side * HOUR
