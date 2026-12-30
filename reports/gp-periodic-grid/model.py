"""A Gaussian process on an even record, solved by FFT as if it were a ring, and exactly with both ends open.

The settings are the size of the sea level anomaly (cm), its reach (km) and the noise of a reading (cm), and
they are always passed as logarithms.
"""

from pathlib import Path

import numpy as np
from scipy.fft import fft, ifft, irfft, rfft
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
FIRST_GUESS = np.log(CONFIG["first_guess"])
NAMES = ["size_cm", "reach_km", "noise_cm"]
SHAPES = ["matern12", "matern32", "matern52", "gauss"]


def load_runs():
    """Every complete stretch of Sentinel-6, longest first. The first one is the pass of the page."""
    file = np.load(HERE / "data/runs.npz")
    edges = np.cumsum(file["length"])[:-1]
    split = {
        k: np.split(file[k].astype(float), edges)
        for k in ("latitude", "longitude", "raw", "archive")
    }
    runs = []
    for i, length in enumerate(file["length"]):
        run = {k: split[k][i] for k in split}
        lat, lon = np.radians(run["latitude"]), np.radians(run["longitude"])
        chord = np.sin(np.diff(lat) / 2) ** 2
        chord += np.cos(lat[1:]) * np.cos(lat[:-1]) * np.sin(np.diff(lon) / 2) ** 2
        run["step"] = float(np.mean(2 * 6371.0 * np.arcsin(np.sqrt(chord))))
        run["mean"] = run["raw"].mean()
        run["y"] = run["raw"] - run["mean"]
        run |= {
            "track": int(file["track"][i]),
            "cycle": int(file["cycle"][i]),
            "length": int(length),
        }
        runs.append(run)
    return runs


def alike(r, reach, shape="matern32"):
    """The correlation at a distance r (km)."""
    if shape == "gauss":
        return np.exp(-0.5 * (r / reach) ** 2)
    a = np.sqrt({"matern12": 1, "matern32": 3, "matern52": 5}[shape]) * r / reach
    front = {"matern12": 1.0, "matern32": 1 + a, "matern52": 1 + a + a**2 / 3}[shape]
    return front * np.exp(-a)


def first_column(theta, n, step, shape="matern32", ring=True):
    size, reach, _ = np.exp(theta)
    lag = np.arange(n)
    if ring:
        lag = np.minimum(lag, n - lag)  # the short way round
    return size**2 * alike(lag * step, reach, shape)


def wave_variances(theta, n, step, shape="matern32"):
    """s, one variance per wave."""
    return fft(first_column(theta, n, step, shape)).real


def periodogram(y):
    """|ŷ|² with the unitary FFT."""
    return np.abs(fft(y, norm="ortho")) ** 2


def ring_score(theta, power, step, shape="matern32"):
    """The score of every wave but the first: wave 0 is the mean, which we have taken off."""
    noisy = wave_variances(theta, len(power), step, shape) + np.exp(2 * theta[2])
    if noisy.min() <= 0:
        return -np.inf
    return -0.5 * np.sum((power / noisy + np.log(2 * np.pi * noisy))[1:])


def ring_guess(theta, y, step):
    """The best guess on the ring, and its one error bar."""
    s, noise = wave_variances(theta, len(y), step), np.exp(2 * theta[2])
    share = s / (s + noise)
    return ifft(share * fft(y)).real, np.sqrt(np.mean(share) * noise)


def line_product(column, v):
    """T v for the Toeplitz matrix T with this first column, on a ring of twice the length."""
    n = len(v)
    round_trip = np.concatenate([column, [0.0], column[:0:-1]])
    return irfft(rfft(round_trip) * rfft(v, 2 * n), 2 * n)[:n]


def line_guess(theta, y, step, help_of_ring=True, tolerance=1e-10):
    """The exact best guess with both ends open, by conjugate gradients, and the number of rounds."""
    column = first_column(theta, len(y), step, ring=False)
    noise = np.exp(2 * theta[2])
    s = wave_variances(theta, len(y), step) + noise
    helped = (lambda r: ifft(fft(r) / s).real) if help_of_ring else (lambda r: r)
    alpha, left = np.zeros_like(y), y.copy()
    z = helped(left)
    way, size = z.copy(), left @ z
    for rounds in range(1, 5000):
        ahead = line_product(column, way) + noise * way
        jump = size / (way @ ahead)
        alpha += jump * way
        left -= jump * ahead
        if np.linalg.norm(left) < tolerance * np.linalg.norm(y):
            return line_product(column, alpha), rounds
        z = helped(left)
        size, before = left @ z, size
        way = z + size / before * way
    raise RuntimeError("conjugate gradients did not converge")


def line_matrix(theta, n, step, shape="matern32"):
    column = first_column(theta, n, step, shape, ring=False)
    place = np.arange(n)
    return column[np.abs(place[:, None] - place)]


def line_score(theta, y, step, shape="matern32"):
    """The exact score with both ends open and an unknown mean, dense."""
    matrix = line_matrix(theta, len(y), step, shape)
    matrix[np.diag_indices(len(y))] += np.exp(2 * theta[2])
    factor = cho_factor(matrix, lower=True, overwrite_a=True)
    volume = 2 * np.log(np.diag(factor[0])).sum()
    solved, ones = cho_solve(factor, np.stack([y, np.ones(len(y))], axis=1)).T
    certain = ones.sum()  # of the mean, 1ᵀ A⁻¹ 1
    volume += np.log(certain / len(y))  # and we pay for not knowing it
    return -0.5 * (
        y @ solved
        - solved.sum() ** 2 / certain
        + volume
        + (len(y) - 1) * np.log(2 * np.pi)
    )


def climb(score, start=FIRST_GUESS):
    """The settings with the highest score, their score, and one error bar each (of the logarithms)."""
    options = {"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000}
    found = minimize(lambda t: -score(t), start, method="Nelder-Mead", options=options)
    assert found.success, found.message
    h, best = 1e-2, found.x
    unit = h * np.eye(3)

    def bend(a, b):
        return (
            score(best + a + b)
            - score(best + a - b)
            - score(best - a + b)
            + score(best - a - b)
        )

    bends = np.array([[-bend(a, b) / (4 * h * h) for b in unit] for a in unit])
    return best, -found.fun, np.sqrt(np.diag(np.linalg.inv(bends)))


def half_wave(theta, step, n, shape="matern32"):
    """The wavelength (km) of which the best guess keeps a half."""
    s = np.maximum(
        wave_variances(theta, n, step, shape)[1 : n // 2], 1e-12
    )  # a Gauss kernel rounds to 0
    noise = np.exp(2 * theta[2])
    wave = n * step / np.arange(1, n // 2)
    return float(np.exp(np.interp(0.0, np.log(noise / s), np.log(wave))))
