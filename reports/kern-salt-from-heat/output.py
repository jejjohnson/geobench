"""Temperature and salinity of the deep water as two outputs of one kernel. Output 0 is the temperature, output 1 the salinity.

Every model is the same sum: `(B0)_oo' k(x, x'; ell0) + (B1)_oo' k(x, x'; ell1) + (C)_oo' [same cruise]`,
with a Matérn 1/2 in time (years) and 2 x 2 matrices between the outputs. The noise is in C.
"""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import KERNELS
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-ligurian-sea"))
from model import CENTRE, START, YEAR  # noqa: E402


CONFIG = read_settings(__file__)


EVERY = CONFIG["every"]  # the salinity of one cruise in six is known
ZERO = np.zeros(CONFIG["zero"])


def series(depth):
    """Years since 2000, temperature and salinity of the cruises that have both."""
    with np.load(HERE.parent / "kern-ligurian-sea/data/station.npz") as d:
        i = list(d["depth"]).index(depth)
        year, T, S = (
            START + d["day"] / YEAR - CENTRE,
            d["temperature"][:, i].astype(float),
            d["salinity"][:, i].astype(float),
        )
    good = np.isfinite(T) & np.isfinite(S)
    return year[good], T[good], S[good]


# Each model: names of its settings, where the search starts, and the matrices. Sizes and lengths are searched as logarithms.
MODELS = {
    "alone": (
        CONFIG["models_starts"]["alone"],
        lambda ell, noise_T, noise_S, size_T, size_S: (
            np.diag([size_T**2, size_S**2]),
            ell,
            ZERO,
            1.0,
            np.diag([noise_T**2, noise_S**2]),
        ),
    ),
    "one": (
        CONFIG["models_starts"]["one"],
        lambda ell, noise_T, noise_S, a_T, a_S: (
            np.outer([a_T, a_S], [a_T, a_S]),
            ell,
            ZERO,
            1.0,
            np.diag([noise_T**2, noise_S**2]),
        ),
    ),
    "full": (
        CONFIG["models_starts"]["full"],
        lambda ell, noise_T, noise_S, a_T, a_S, a_2: (
            np.array([[a_T**2, a_T * a_S], [a_T * a_S, a_S**2 + a_2**2]]),
            ell,
            ZERO,
            1.0,
            np.diag([noise_T**2, noise_S**2]),
        ),
    ),
    "cruise": (
        CONFIG["models_starts"]["cruise"],
        lambda ell, noise_T, noise_S, a_T, a_S, a_cT, a_cS: (
            np.outer([a_T, a_S], [a_T, a_S]),
            ell,
            ZERO,
            1.0,
            np.outer([a_cT, a_cS], [a_cT, a_cS]) + np.diag([noise_T**2, noise_S**2]),
        ),
    ),
    "fine": (
        CONFIG["models_starts"]["fine"],
        lambda ell, noise_T, noise_S, size, a_rho, rest, ell_rest: (
            size**2 * np.outer([1, a_rho], [1, a_rho]),
            ell,
            np.diag([0, rest**2]),
            ell_rest,
            noise_T**2 * np.outer([1, a_rho], [1, a_rho]) + np.diag([0, noise_S**2]),
        ),
    ),
}


def kernel(parts, x, o, x2, o2):
    """The sum of the three parts at the times x of the outputs o."""
    B0, ell0, B1, ell1, C = parts
    at = np.ix_(o, o2)
    return (
        B0[at] * KERNELS["matern12"](x, x2, ell0)
        + B1[at] * KERNELS["matern12"](x, x2, ell1)
        + C[at] * (x[:, None] == x2)
    )


def stack(depth, offset):
    """Both outputs as one long list, each with mean zero and size one: times, outputs, values, what is hidden, and how to go back to salinity."""
    x, T, S = series(depth)
    seen = np.arange(len(x)) % EVERY == offset
    mean, size = S[seen].mean(), S[seen].std()
    X, o = np.r_[x, x[seen]], np.r_[np.zeros(len(x), int), np.ones(seen.sum(), int)]
    return (
        X,
        o,
        np.r_[(T - T.mean()) / T.std(), (S[seen] - mean) / size],
        ~seen,
        (mean, size),
    )
