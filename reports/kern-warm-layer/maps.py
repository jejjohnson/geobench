"""One RBF, and five maps that can stand in front of it: temperature against time and depth at the station of `../kern-ligurian-sea`."""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-season-weather"))
from combine import CENTRE, YEAR, cruises  # noqa: E402, F401


CONFIG = read_settings(__file__)


FITTED, HIDDEN = (
    list(CONFIG["fitted"]),
    list(CONFIG["hidden"]),
)  # m: the depths that the fits see, and those that they don't
TOP = CONFIG["top"]  # m: from here we count how often the depth doubles


def doublings(z):
    return np.log2(z / TOP)


def circle(t, ell):
    return np.cos(2 * np.pi * t) / ell, np.sin(2 * np.pi * t) / ell


# name: map of (time in years since 2000, depth in m), where the search for its settings starts
MAPS = {
    "one": (lambda t, z, ell: (t * YEAR / ell, z / ell), CONFIG["maps_starts"]["one"]),
    "columns": (lambda t, z, a, b: (t / a, z / b), CONFIG["maps_starts"]["columns"]),
    "log": (lambda t, z, a, b: (t / a, doublings(z) / b), CONFIG["maps_starts"]["log"]),
    "circle": (
        lambda t, z, a, b: (*circle(t, a), doublings(z) / b),
        CONFIG["maps_starts"]["circle"],
    ),
    "tilt": (
        lambda t, z, a, b, late: (
            *circle(t - late * doublings(z), a),
            doublings(z) / b,
        ),
        CONFIG["maps_starts"]["tilt"],
    ),
}


def kernel(name, size, *settings):
    """size² times the RBF of the mapped inputs."""
    to = lambda x: np.column_stack(MAPS[name][0](x[:, 0], x[:, 1], *settings))
    return lambda a, b: size**2 * np.exp(-0.5 * ((to(a)[:, None] - to(b)) ** 2).sum(-1))


def fading(size, a, b, late, fade, weather):
    """The tilted kernel plus weather that no other reading knows. Both get smaller by the factor exp(-fade) with every doubling of the depth."""
    k, amplitude = (
        kernel("tilt", size, a, b, late),
        lambda x: np.exp(-fade * doublings(x[:, 1])),
    )
    same = lambda p, q: (p[:, None] == q).all(-1)
    return lambda p, q: (
        np.outer(amplitude(p), amplitude(q)) * (k(p, q) + weather**2 * same(p, q))
    )


def readings(depths):
    """Year and depth, temperature, and which readings are from the fitted cruises."""
    parts = [
        (np.column_stack([year - CENTRE, np.full(len(year), float(z))]), value, mine)
        for z in depths
        for year, value, mine in [cruises(z)]
    ]
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))
