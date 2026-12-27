"""Kernels put together from two base kernels of `../kern-ligurian-sea`: a sum, a product, and an amplitude that changes with the season."""

import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-ligurian-sea"))
from model import CENTRE, KERNELS, YEAR, cruises, daily, sea  # noqa: E402, F401


BUOY = json.loads((HERE.parent / "kern-ligurian-sea/fits/base.json").read_text())
FORGET = BUOY["roughness"]["matern"]["days"] / YEAR  # years: how fast the buoy says that the weather is forgotten
PEAK = 0.6  # the part of the year at which the amplitude is largest, early August


def season(a, b, size, ell):
    return size**2 * KERNELS["periodic"](a, b, ell)


def weather(a, b, size, ell=FORGET):
    return size**2 * KERNELS["matern12"](a, b, ell)


def slow(a, b, size, ell):
    return size**2 * KERNELS["rbf"](a, b, ell)


def swing(t, c):
    """The amplitude over the year: exp(c) in August, exp(-c) in February."""
    return np.exp(c * np.cos(2 * np.pi * (t - PEAK)))


# name: kernel, where the search for its settings starts. The noise is always the last setting.
MODELS = {
    "season": (lambda a, b, s, l: season(a, b, s, l), (3, 0.8)),
    "sum": (lambda a, b, s, l, w: season(a, b, s, l) + weather(a, b, w), (3, 0.8, 1)),
    "trend": (lambda a, b, s, l, w, v, m: season(a, b, s, l) + weather(a, b, w) + slow(a, b, v, m), (3, 0.8, 1, 0.5, 3)),
    "product": (lambda a, b, s, l, w, m: season(a, b, s, l) * slow(a, b, 1, m) + weather(a, b, w), (3, 0.8, 1, 4)),
    "amplitude": (lambda a, b, s, l, w, c: season(a, b, s, l) + np.outer(swing(a, c), swing(b, c)) * weather(a, b, w), (3, 0.8, 1, 0.7)),
}


class Fit:
    """The Gaussian process with one unknown mean: evidence, prediction, and each reading from the others."""

    def __init__(self, k, x, y, noise):
        self.k, self.x, self.noise = k, x, noise
        K = k(x, x) + noise**2 * np.eye(len(x))
        self.G = np.linalg.inv(K)
        self.mean = y.mean()
        self.alpha = self.G @ (y - self.mean)
        self.evidence = float(-0.5 * (y - self.mean) @ self.alpha - 0.5 * np.linalg.slogdet(K)[1] - 0.5 * len(x) * np.log(2 * np.pi))
        others = (y.sum() - y) / (len(y) - 1)
        self.left_out = (self.G @ y - others * self.G.sum(1)) / np.diag(self.G), 1 / np.sqrt(np.diag(self.G))

    def __call__(self, new):
        """Mean and spread of a new reading, noise included."""
        across = self.k(new, self.x)
        own = np.array([self.k(t[None], t[None])[0, 0] for t in new])
        return self.mean + across @ self.alpha, np.sqrt(own + self.noise**2 - np.einsum("ij,jk,ik->i", across, self.G, across))
