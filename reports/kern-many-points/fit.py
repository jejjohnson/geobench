"""Rounding, memory and neighbours for about 100,000 readings of the sea level. Writes `fits/points.json`.

pixi run dvc repro reports/kern-many-points/dvc.yaml:fit
"""

import json

import numpy as np
from points import (
    EARTH,
    HERE,
    by_angle,
    expanded,
    guess,
    in_space,
    neighbours,
    readings,
    subtracted,
)

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LEARN, TEST = (
    "h2b",
    CONFIG["test"],
)  # the satellite that chooses the settings, and the one that is guessed in the end
LENGTHS, NOISES, SETTLED = CONFIG["lengths"], CONFIG["noises"], CONFIG["settled"]
KS, EVERY = CONFIG["ks"], CONFIG["every"]
APART = np.geomspace(*CONFIG["apart"])  # km
PAIRS, ROW = CONFIG["pairs"], CONFIG["row"]
WAYS = dict(expanded=expanded, centred=expanded, angle=by_angle, subtracted=subtracted)


def needed(K):
    """The smallest noise, a power of ten, with which the Cholesky decomposition works."""
    for noise in 10.0 ** np.arange(-16, 1):
        try:
            np.linalg.cholesky(K + noise * np.eye(len(K)))
        except np.linalg.LinAlgError:
            continue
        return float(noise)


def rounding(places, X):
    """Relative error of each way in float32 and float64, for pairs at a known distance: the median, and what 19 of 20 pairs stay below."""
    rng, out = (
        np.random.default_rng(CONFIG["seed"]),
        {f: {w: [] for w in WAYS} for f in ("float32", "float64")},
    )
    middle = X.mean(0)
    for km in APART:
        a = X[rng.choice(len(X), PAIRS)]
        way = np.cross(a, rng.normal(size=a.shape))
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        angle = 2 * np.arcsin(km / 2 / EARTH)  # so that the chord is exactly `km`
        b = np.cos(angle) * a + np.sin(angle) * EARTH * way
        for name, kind in (("float32", np.float32), ("float64", np.float64)):
            for w, distance in WAYS.items():
                shift = middle if w == "centred" else 0
                got = distance(
                    (a - shift).astype(kind), (b - shift).astype(kind)
                ).astype(float)
                true = EARTH * angle if w == "angle" else km
                out[name][w].append(
                    np.quantile(np.abs(got - true) / true, [0.5, 0.95]).tolist()
                )
    return out


if __name__ == "__main__":
    places, X, y, satellite, time = readings()
    with np.load(HERE / "data/tracks.npz") as d:
        names = d["names"].tolist()
    said = dict(
        readings=len(X),
        names=names,
        counts=np.bincount(satellite).tolist(),
        spread=float(y.std()),
        days=float(np.ptp(time)),
    )
    # 1. rounding: known distances, and the real steps along a track
    said["apart"], said["rounding"] = APART.tolist(), rounding(places, X)
    step = (np.diff(satellite) == 0) & (np.diff(time) * 86400 < 1.5)
    a, b = X[:-1][step], X[1:][step]
    true, said["steps"] = subtracted(a, b), {}
    said["step"] = float(np.median(true))
    for w, distance in WAYS.items():
        shift = X.mean(0) if w == "centred" else 0
        got = distance(
            (a - shift).astype(np.float32), (b - shift).astype(np.float32)
        ).astype(float)
        said["steps"][w] = [rms(got - true), float(np.abs(got - true).max())]
    # the kernel matrix of the longest pass: its smallest eigenvalue, when only the distances are in float32
    ends = np.flatnonzero(~step)
    first = ends[:-1][np.argmax(np.diff(ends))] + 1
    row = X[first : first + ROW]
    said["pass"] = dict(
        places=places[first : first + ROW][[0, -1]].tolist(), lowest={}, needed={}
    )
    for w, distance in WAYS.items():
        shift = X.mean(0) if w == "centred" else 0
        for kind in (np.float32, np.float64):
            Z = (row - shift).astype(kind)
            d = distance(Z[:, None], Z[None]).astype(float)
            K = np.exp(-0.5 * (d / 100) ** 2)
            said["pass"]["lowest"][f"{w} {kind.__name__}"] = float(
                np.linalg.eigvalsh(K)[0]
            )
            said["pass"]["needed"][f"{w} {kind.__name__}"] = needed(K)
    # 2. how many neighbours does a guess need?
    learn, test = (satellite == names.index(n) for n in (LEARN, TEST))
    train, new = ~(learn | test), np.flatnonzero(learn)[::EVERY]
    grid = {
        (l, n): rms(guess(X[train], y[train], X[new], SETTLED, l, n) - y[new])
        for l in LENGTHS
        for n in NOISES
    }
    length, noise = min(grid, key=grid.get)
    said["settings"] = [length, noise]
    train, new = ~test, np.flatnonzero(test)[::EVERY]
    said["guessed"], said["zero"] = len(new), rms(0 - y[new])
    d, i = neighbours(X[train], X[new], 1)
    said["nearest"], said["nearest_km"] = (
        rms(y[train][i[:, 0]] - y[new]),
        float(np.median(d)),
    )
    said["errors"] = {
        str(k): rms(guess(X[train], y[train], X[new], k, length, noise) - y[new])
        for k in KS
    }
    said["middle"] = float(
        np.median(
            np.abs(guess(X[train], y[train], X[new], SETTLED, length, noise) - y[new])
        )
    )
    d, i = neighbours(X[train], X[new], max(KS))
    said["reach"] = {str(k): float(np.median(d[:, k - 1])) for k in KS}
    passes = np.cumsum(np.r_[0, ~step])[train]
    said["passes"] = {
        str(k): float(np.mean([len(np.unique(passes[q])) for q in i[:, :k]]))
        for k in KS
    }
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/points.json").write_text(json.dumps(said))
    print({k: v for k, v in said.items() if k not in ("apart", "rounding")})
    for f, ways in said["rounding"].items():
        print(
            f,
            {
                w: [f"{v[q][0]:.1e}" for q in (0, 20, 28, 40, 57)]
                for w, v in ways.items()
            },
            APART[[0, 20, 28, 40, 57]].round(2),
        )
