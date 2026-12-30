"""How many patterns a kernel holds: eigenvalues of its matrix against the noise. The maps are those of ../kern-world-map, with distances in 1,000 km."""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-world-map"))
from globe import area, chord, december, draw_places, of_distance  # noqa: E402


CONFIG = read_settings(__file__)


NOISE = CONFIG["noise"]  # °C, between a drifting buoy and a ship. We add it to the maps
NAMES = ("rbf", "matern32", "matern12")


def readings(year, n):
    """n places of one December, and what a ship with noise reads there."""
    places, warmer = december(year)
    seen = draw_places(places, year, n)
    return (
        places,
        warmer,
        seen,
        warmer[seen]
        + NOISE * np.random.default_rng(CONFIG["seed_noise"] + year).normal(size=n),
    )


def kernel(name, a, b, ell, size):
    return size**2 * of_distance(name, chord(a, b), ell)


def held(values):
    """How many patterns the noise lets through: the effective dimension."""
    return float((values / (values + NOISE**2)).sum())


def solve_map(K, across, y):
    """The guess for each row of `across`."""
    return y.mean() + across @ np.linalg.solve(
        K + NOISE**2 * np.eye(len(K)), y - y.mean()
    )


def few_places(name, a, seen, new, y, ell, size):
    """All readings, but only functions that are sums of bumps at the places `a` (Nyström)."""
    P, Q = kernel(name, seen, a, ell, size), kernel(name, new, a, ell, size)
    S = (
        P.T @ P / NOISE**2
        + kernel(name, a, a, ell, size)
        + 1e-8 * size**2 * np.eye(len(a))
    )
    return y.mean() + Q @ np.linalg.solve(S, P.T @ (y - y.mean()) / NOISE**2)


def off(guess, truth, places):
    return float(np.sqrt((area(places) * (guess - truth) ** 2).sum()))
