"""The whole Arctic on 1 March 2019 from windows of 200 km, each with its own settings. A minute on four cores.

Writes `fits/arctic.npz` and `fits/arctic.json`.
"""

import time
from multiprocessing import get_context

import numpy as np
from model import (
    BORROW,
    FEWEST,
    FIT,
    HERE,
    SEATS,
    START,
    WIDTH,
    away,
    fade,
    fit,
    posterior,
    published,
    write,
)
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEP = CONFIG["step"]  # km
EAST, NORTH = (
    np.arange(CONFIG["east"][0] + STEP / 2, CONFIG["east"][1], STEP),
    np.arange(CONFIG["north"][0] + STEP / 2, CONFIG["north"][1], STEP),
)
CENTRES = np.array(
    [
        (x, y)
        for x in range(*CONFIG["centres_east"])
        for y in range(*CONFIG["centres_north"])
    ],
    float,
)
HALF = WIDTH / 2


def pixels():
    """The map's pixels, and which of them have a reading within 45 km or lie in the hole at the pole."""
    east, north = np.meshgrid(EAST, NORTH)
    places = np.stack(
        [east.ravel(), north.ravel(), 0 * east.ravel(), 0 * east.ravel() - 1], axis=1
    )
    return places, (cKDTree(X[:, :2]).query(places[:, :2])[0] < 45) | (
        np.hypot(places[:, 0], places[:, 1]) < 240
    )


def window(centre):
    inside = np.flatnonzero(away(X, centre) <= HALF + BORROW)
    near = np.flatnonzero(shown & (away(places, centre) < HALF + BORROW))
    if len(inside) < FEWEST or not len(near):
        return None
    draw, level = (
        np.random.default_rng(int(centre[0] * 7 + centre[1] + 9e5)),
        y[inside].mean(),
    )
    some = draw.permutation(inside)[:FIT]
    theta = fit(X[some], y[some] - level, START[:4])
    some = draw.permutation(inside)[:SEATS]
    mean, variance, _ = posterior(theta, X[some], y[some] - level, places[near])
    return (
        np.concatenate([centre, [level], theta, [len(inside)]]),
        near,
        level + mean,
        variance,
    )


X, y = published()
places, shown = pixels()

if __name__ == "__main__":
    clock = time.perf_counter()
    with get_context("fork").Pool(4) as pool:
        found = [f for f in pool.map(window, list(CENTRES), chunksize=2) if f]
    seconds = time.perf_counter() - clock
    windows = np.array([f[0] for f in found])
    total, mean, square, inner = (np.zeros(len(places)) for _ in range(4))
    cut, home = np.full(len(places), np.nan), np.full(len(places), -1)
    for number, (row, near, m, v) in enumerate(found):
        weight = fade(places[near], row[:2], HALF, BORROW) + 1e-9
        for field, value in ((total, 1), (mean, m), (square, m**2), (inner, v)):
            field[near] += weight * value
        mine = near[away(places[near], row[:2]) < HALF]
        cut[mine], home[mine] = m[away(places[near], row[:2]) < HALF], number
    with np.errstate(invalid="ignore"):
        mean, inner, square = mean / total, inner / total, square / total
    bar = np.sqrt(inner + square - mean**2)
    jump, owner = (
        np.abs(np.diff(cut.reshape(len(NORTH), -1), axis=1)),
        home.reshape(len(NORTH), -1),
    )
    border = (owner[:, 1:] != owner[:, :-1]) & np.isfinite(jump)
    named = dict(
        zip(
            ("mean", "size", "reach", "memory", "noise"), windows[:, 2:7].T, strict=True
        )
    )
    out = dict(
        readings=len(y), windows=len(windows), seconds=seconds, fullest=windows[:, 7].max(), cubes=(windows[:, 7] ** 3).sum() / 3,
        settings={k: dict(zip(("lowest", "quarter", "middle", "three_quarters", "highest"), np.percentile(v, [0, 25, 50, 75, 100]), strict=True)) for k, v in named.items()},
        border=dict(typical=np.median(jump[border]), high=np.percentile(jump[border], 95), highest=jump[border].max()),
        elsewhere=np.nanmedian(jump[~border]),
    )  # fmt: skip
    np.savez_compressed(
        HERE / "fits/arctic.npz",
        shown=shown,
        cut=cut.astype("f4"),
        fade=mean.astype("f4"),
        bar=bar.astype("f4"),
        windows=windows,
    )
    write("arctic.json", out)
    print((HERE / "fits/arctic.json").read_text())
