"""Ranges for a share from k of n looks, and the record of the well."""

import json

import numpy as np
from plant import HERE
from scipy.stats import beta, binom, norm
from watch import is_plume

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
TAILS = np.array([(1 - CONFIG["level"]) / 2, (1 + CONFIG["level"]) / 2])


def plain(k, n):
    """The one from school: k/n ± z √(p (1 − p) / n)."""
    p, z = k / n, norm.ppf(TAILS[1])
    half = z * np.sqrt(p * (1 - p) / n)
    return p - half, p + half


def wilson(k, n):
    """Every share whose own scatter reaches k/n (Wilson 1927)."""
    p, z = k / n, norm.ppf(TAILS[1])
    middle, stretch = p + z**2 / (2 * n), 1 + z**2 / n
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return (middle - half) / stretch, (middle + half) / stretch


def bayes(k, n):
    """The middle of the beta law that k hits and n − k misses leave."""
    a, b = CONFIG["prior"]
    low, high = (beta.ppf(t, k + a, n - k + b) for t in TAILS)
    # with no hit, or no miss, the range goes to the end
    return np.where(k == 0, 0.0, low), np.where(k == n, 1.0, high)


METHODS = dict(plain=plain, wilson=wilson, bayes=bayes)


def holds(method, n, shares):
    """How often the range of n looks holds the true share, for each of `shares`."""
    k = np.arange(n + 1)
    low, high = METHODS[method](k, n)
    inside = (low <= shares[:, None]) & (shares[:, None] <= high)
    return (binom.pmf(k, n, shares[:, None]) * inside).sum(1)


def well():
    """The record of the well: each pass with its reading, if it is a look, if the reading
    is called a plume, and what we saw by eye."""
    with np.load(HERE / "fits/well.npz") as f:
        out = dict(f)
    out["hit"] = is_plume(out["well"], out["noise"])
    eyes = json.loads((HERE / "data/looked.json").read_text())["well"]
    out["eye"] = np.array([eyes[d] for d in out["days"]])
    return out


def save(name, values):
    """Write `fits/<name>.json`."""
    plainly = lambda x: x.tolist() if hasattr(x, "tolist") else str(x)
    text = json.dumps(values, indent=1, allow_nan=False, default=plainly)
    (HERE / f"fits/{name}.json").write_text(text)
