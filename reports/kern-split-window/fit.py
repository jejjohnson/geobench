"""The numbers of the page: which bend is needed, both routes, the random waves, and the tree that resists. About a minute."""

import json
import time

import numpy as np
from model import (
    HERE,
    columns,
    left_days,
    pixels,
    polynomial,
    powers,
    tree,
    waves,
    with_columns,
    with_kernel,
)

from geobench.tutorials.kernels import rbf
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RIDGES = CONFIG["ridges"]
LENGTHS = CONFIG["lengths"]
WAVES = CONFIG["waves"]
DRAWS = CONFIG["draws"]
INNER = CONFIG["inner"]
ANGLES = range(*CONFIG["angles"])


def chosen(d, fits):
    """Each day from the others, with the setting that is best among the others: they guess each other in `INNER` groups of days. The day itself has no say."""
    out, names = np.empty(len(d["y"])), []
    for day in np.unique(d["day"]):
        old, new = d["day"] != day, d["day"] == day
        others = {k: d[k][old] for k in ("X", "y")} | dict(
            day=np.unique(d["day"][old], return_inverse=True)[1] % INNER
        )
        names.append(
            min(fits, key=lambda k: rms(left_days(others, fits[k]) - others["y"]))
        )
        out[new] = left_days(d, fits[names[-1]], days=[day])[new]
    return out, names


if __name__ == "__main__":
    began = time.perf_counter()
    d = pixels()
    y, N = d["y"], len(d["y"])
    said = dict(
        N=N,
        drifters=len(set(d["drifter"])),
        days=int(d["day"].max()) + 1,
        scenes=len(set(d["time"])),
        cold=float((y - d["X"][:, 0]).mean()),
        coldest=[float(v) for v in np.percentile(y - d["X"][:, 0], [2, 98])],
    )
    said["sea"] = [float(y.min()), float(y.max())]

    guess, names = {}, {}
    for p in (1, 2, 3, 4):
        guess[f"p{p}"], names[f"p{p}"] = chosen(
            d, {r: with_columns(r, lambda Z, p=p: columns(Z, p)) for r in RIDGES[2:]}
        )
    # somebody who knows how the way through the air grows with the slant
    known = d | dict(X=np.c_[d["X"][:, :3], 1 / np.cos(np.radians(d["slant"]))])
    guess["path"], names["path"] = chosen(
        known, {r: with_columns(r, lambda Z: columns(Z, 1)) for r in RIDGES[2:]}
    )
    bells = {
        (length, r): with_kernel(r, lambda a, b, length=length: rbf(a, b, length))
        for length in LENGTHS
        for r in RIDGES[:4]
    }
    guess["rbf"], names["rbf"] = chosen(d, bells)
    table = {k: left_days(d, fit) for k, fit in bells.items()}
    length, ridge = min(table, key=lambda k: rms(table[k] - y))
    said["rbf"] = dict(
        length=length,
        ridge=ridge,
        error=rms(table[length, ridge] - y),
        table={f"{a:g} {b:g}": rms(g - y) for (a, b), g in table.items()},
    )
    guess["tree"], guess["agency"] = left_days(d, tree), d["agency"]
    slanted = d["slant"] >= 60
    said["error"] = {
        k: dict(
            all=rms(g - y),
            middle=float(1.4826 * np.median(abs(g - y))),
            slanted=rms((g - y)[slanted]),
            lean=float((g - y)[slanted].mean()),
            days=[rms((g - y)[d["day"] == t]) for t in range(said["days"])],
            setting=[str(v) for v in names.get(k, [])],
        )
        for k, g in guess.items()
    }
    said["slanted"] = int(slanted.sum())

    # the two routes on all pixels: the same guesses
    X = d["X"]
    Z, z = (X - X.mean(0)) / X.std(0), y - y.mean()
    said["routes"] = {}
    for p in (1, 2, 3):
        a = time.perf_counter()
        one = with_columns(0.1, lambda Z, p=p: columns(Z, p))(Z, z, Z)
        b = time.perf_counter()
        two = with_kernel(0.1, lambda s, t, p=p: polynomial(s, t, p))(Z, z, Z)
        said["routes"][p] = dict(
            columns=len(powers(4, p)),
            largest=float(abs(one - two).max()),
            seconds=[b - a, time.perf_counter() - b],
        )

    # random waves instead of the RBF, with the settings that each day's RBF got from the other days
    rng, K = np.random.default_rng(CONFIG["seed"]), rbf(Z[:1000], Z[:1000], length)
    said["waves"] = []
    for many in WAVES:
        errors, apart, off = [], [], []
        for _ in range(DRAWS):
            W, g = rng.normal(size=(many, 4)), np.empty(N)
            for day, (own, r) in enumerate(names["rbf"]):
                new = d["day"] == day
                g[new] = left_days(
                    d, with_columns(r, lambda Z, W=W / own: waves(Z, W)), days=[day]
                )[new]
            F = waves(Z[:1000], W / length)
            (
                errors.append(rms(g - y)),
                apart.append(rms(g - guess["rbf"])),
                off.append(rms(F @ F.T - K)),
            )
        said["waves"].append(dict(waves=many, errors=errors, apart=apart, kernel=off))

    # turn the first two columns into each other: nothing that only sees dot products can notice
    said["turned"] = []
    for angle in ANGLES:
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        said["turned"].append(
            dict(
                angle=angle,
                tree=rms(left_days(d, tree, T) - y),
                p1=rms(left_days(d, with_columns(0.1, lambda Z: columns(Z, 1)), T) - y),
                p3=rms(left_days(d, with_columns(0.1, lambda Z: columns(Z, 3)), T) - y),
            )
        )
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/routes.json").write_text(json.dumps(said) + "\n")
    np.savez_compressed(
        HERE / "fits/guesses.npz", **{k: v.astype(np.float32) for k, v in guess.items()}
    )
    for k, v in said.items():
        print(
            k,
            {a: {q: w for q, w in b.items() if q != "days"} for a, b in v.items()}
            if k == "error"
            else v,
        )
