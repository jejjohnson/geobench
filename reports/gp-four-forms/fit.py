"""The fits behind the figures: one Matérn on the ring, from two satellites and from all seven.

    pixi run dvc repro reports/gp-four-forms/dvc.yaml:fit

All in the moment form, with numpy, since the ring is small and the four forms agree to 13 digits.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
LATITUDE = CONFIG["latitude"]
RING = 2 * np.pi * 6371.0 * np.cos(np.radians(LATITUDE))  # km, once round
N = CONFIG["n"]
PAIR = CONFIG["pair"]
SETTINGS = CONFIG["settings"]  # cm, km, cm: the best Matérn-3/2, rounded
KERNELS = {
    "matern12": lambda d: np.exp(-d),
    "matern32": lambda d: (1 + 3**0.5 * d) * np.exp(-(3**0.5) * d),
    "matern52": lambda d: (1 + 5**0.5 * d + 5 * d**2 / 3) * np.exp(-(5**0.5) * d),
    "rbf": lambda d: np.exp(-(d**2) / 2),
}


def distance(one, two):
    """The short way round, km, (len(one), len(two))."""
    apart = np.abs(one[:, None] - two[None]) % RING
    return np.minimum(apart, RING - apart)


def score(settings, y, kernel):
    """log p(y) of the evenly spaced readings: one Fourier transform."""
    sd, length, noise = settings
    column = sd**2 * KERNELS[kernel](
        distance(np.arange(N) * RING / N, np.zeros(1))[:, 0] / length
    )
    variance = np.fft.fft(column).real + noise**2
    return -0.5 * np.sum(
        np.abs(np.fft.fft(y)) ** 2 / N / variance + np.log(2 * np.pi * variance)
    )


def best(y, kernel):
    """The settings with the highest score, and that score."""
    runs = [
        minimize(lambda p: -score(np.exp(p), y, kernel), np.log([8.4, start, 2.2]), method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
        for start in (60, 150, 600)
    ]  # fmt: skip
    run = min(runs, key=lambda r: r.fun)
    return np.r_[np.exp(run.x), -run.fun]


def predict(x, y, there):
    """Mean and standard deviation of the height at `there`, cm."""
    sd, length, noise = SETTINGS.values()

    def k(one, two):
        return sd**2 * KERNELS["matern32"](distance(one, two) / length)

    factor, cross = cho_factor(k(x, x) + noise**2 * np.eye(len(x))), k(there, x)
    return cross @ cho_solve(factor, y), np.sqrt(
        sd**2 - np.sum(cross * cho_solve(factor, cross.T).T, axis=1)
    )


if __name__ == "__main__":
    table = pd.read_csv(HERE / "data/crossings.csv")
    two = table["satellite"].isin(PAIR)
    pair, others = table[two], table[~two]
    turns = np.radians(pair["longitude"].to_numpy() * N)
    offset = (
        np.degrees(np.angle(np.exp(1j * turns).mean())) / N
    )  # degrees east of the first place
    cell = np.round((pair["longitude"] - offset) * N / 360).astype(int) % N
    pair = pair.assign(cell=cell).sort_values("cell")
    assert (pair["cell"].to_numpy() == np.arange(N)).all()
    mean_height = pair["height_cm"].mean()

    x, y = np.arange(N) * RING / N, pair["height_cm"].to_numpy() - mean_height
    x_others = ((others["longitude"].to_numpy() - offset) % 360) * RING / 360
    y_others = others["height_cm"].to_numpy() - mean_height
    fine = np.arange(4 * N) * RING / (4 * N)
    mean, sd = predict(x, y, fine)
    mean_all, sd_all = predict(np.r_[x, x_others], np.r_[y, y_others], fine)
    guess, spread = predict(x, y, x_others)

    (HERE / "fits").mkdir(exist_ok=True)
    np.savez(
        HERE / "fits/ring.npz",
        offset=offset, ring_km=RING, mean_height=mean_height, settings=np.array(list(SETTINGS.values())),
        x=x, y=y, day=pair["day"].to_numpy(), sentinel6=(pair["satellite"] == "s6a-lr").to_numpy(),
        x_others=x_others, y_others=y_others, guess_others=guess, sd_others=spread,
        fine=fine, mean=mean, sd=sd, mean_all=mean_all, sd_all=sd_all,
    )  # fmt: skip
    rows = {kernel: best(y, kernel) for kernel in KERNELS}
    scores = pd.DataFrame.from_dict(
        rows, orient="index", columns=["sd_cm", "length_km", "noise_cm", "score"]
    )
    scores.loc["matern32, rounded"] = [
        *SETTINGS.values(),
        score(list(SETTINGS.values()), y, "matern32"),
    ]
    scores.to_csv(HERE / "fits/scores.csv", index_label="kernel")
    miss, promised = y_others - guess, np.sqrt(spread**2 + SETTINGS["noise"] ** 2)
    print(scores)
    print(
        f"others: miss {np.sqrt(np.mean(miss**2)):.2f} cm, promised {np.sqrt(np.mean(promised**2)):.2f} cm, inside 2 sd {np.mean(np.abs(miss) < 2 * promised):.0%}"
    )
    print(f"mean sd {sd.mean():.2f} cm, with all seven {sd_all.mean():.2f} cm")
