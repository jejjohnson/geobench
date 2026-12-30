"""Kernels made of features and weights: waves of a year, sines on a box, Legendre polynomials, and patterns learned from profiles."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import eval_legendre, ive

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-ligurian-sea"))
from model import CENTRE, RATIO, SPLIT, START, YEAR, cruises  # noqa: E402, F401


CONFIG = read_settings(__file__)


DEEPEST = CONFIG["deepest"]  # m: below, the ship measured too seldom
SEEN = list(CONFIG["seen"])  # m: the depths that we may see of a later cruise


def from_features(features, S):
    """k(x, x') = φ(x)ᵀ S φ(x'), with S a matrix or the list of its diagonal."""
    S = np.diag(S) if np.ndim(S) == 1 else S
    return lambda a, b: features(a) @ S @ features(b).T


def year_weights(ell, K):
    """The variance of each wave in the periodic kernel of size one: a constant, then cosine and sine for each of K waves."""
    q = ive(np.arange(K + 1), 1 / ell**2)
    return np.r_[q[0], np.repeat(2 * q[1:], 2)]


def box_sines(x, M, half):
    """M sines that are zero at -half and half, and their frequencies."""
    w = np.pi * np.arange(1, M + 1) / (2 * half)
    return np.sin(w * (np.asarray(x)[:, None] + half)) / np.sqrt(half), w


def rbf_spectrum(w, ell):
    return np.sqrt(2 * np.pi) * ell * np.exp(-0.5 * (w * ell) ** 2)


def legendre(x, M):
    """The first M Legendre polynomials on [-1, 1], each with length one."""
    return np.stack([np.sqrt(m + 0.5) * eval_legendre(m, x) for m in range(M)], axis=-1)


def projection(k, M, nodes=200):
    """S_ij = ∬ φ_i(x) k(x, x') φ_j(x') dx dx' for the Legendre polynomials, by Gauss's rule."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    P = legendre(x, M) * w[:, None]
    return P.T @ k(x, x) @ P


def profiles():
    """Year, and temperature at the ten depths down to 400 m, for each cruise that has them all."""
    with np.load(HERE.parent / "kern-ligurian-sea/data/station.npz") as d:
        depth = d["depth"]
        year, value = START + d["day"] / YEAR, d["temperature"][:, depth <= DEEPEST]
    whole = np.isfinite(value).all(1)
    return depth[depth <= DEEPEST].astype(float), year[whole], value[whole]


class Patterns:
    """The mean profile, and the patterns around it with their variances. What R patterns leave over is noise, the same at each depth."""

    def __init__(self, value):
        self.mean = value.mean(0)
        _, d, self.shape = np.linalg.svd(value - self.mean, full_matrices=False)
        self.variance = d**2 / len(value)

    def kernel(self, R):
        """The matrix of the kernel at the ten depths, and the noise."""
        noise2 = self.variance[R:].mean()
        return self.shape[:R].T * (self.variance[:R] - noise2) @ self.shape[
            :R
        ], np.sqrt(noise2)


def fill(K, noise, mean, seen, value):
    """Whole profiles from the depths `seen` of each."""
    G = np.linalg.solve(
        K[np.ix_(seen, seen)] + noise**2 * np.eye(len(seen)), (value - mean)[:, seen].T
    )
    return mean + (K[:, seen] @ G).T
