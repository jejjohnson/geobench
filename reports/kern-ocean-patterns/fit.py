"""The numbers of the page on how much a kernel holds."""

import json
import sys

import numpy as np
from patterns import (
    HERE,
    NAMES,
    NOISE,
    few_places,
    held,
    kernel,
    off,
    readings,
    solve_map,
)

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-world-map"))
from globe import LEARN, TEST  # noqa: E402


CONFIG = read_settings(__file__)


LENGTHS = CONFIG["lengths"]  # 1,000 km
SIZES = CONFIG["sizes"]  # °C
COUNTS = CONFIG["counts"]
KEEP = CONFIG["keep"]
SHOWN = CONFIG["shown"]
YEAR = CONFIG["year"]


def split(year, n):
    """The readings, and every seventh of the other cells to look at the error."""
    places, warmer, seen, y = readings(year, n)
    rest = np.setdiff1d(np.arange(len(places)), seen)[::7]
    return places[seen], y, places[rest], warmer[rest]


def choose(name):
    """Length and size with the best maps from 1,000 readings, 2001 to 2010."""
    sets = [split(year, 1000) for year in LEARN]
    wrong = {
        (ell, s): np.mean(
            [
                off(
                    solve_map(
                        kernel(name, X, X, ell, s), kernel(name, new, X, ell, s), y
                    ),
                    truth,
                    new,
                )
                for X, y, new, truth in sets
            ]
        )
        for ell in LENGTHS[name]
        for s in SIZES
    }
    return min(wrong, key=wrong.get)


def compress(name, ell, size, n=3000):
    """The error with only some of the patterns, of the places for the bumps, or of the readings."""
    out = {k: [] for k in ("patterns", "places", "readings", "all", "believed", "real")}
    for year in TEST:
        X, y, new, truth = split(year, n)
        _, warmer, seen, _ = readings(year, n)
        K, across = kernel(name, X, X, ell, size), kernel(name, new, X, ell, size)
        values, U = (v[..., ::-1] for v in np.linalg.eigh(K))
        left, right = across @ U / (values + NOISE**2), U.T @ (y - y.mean())
        out["all"].append(off(y.mean() + left @ right, truth, new))
        # variances at the readings: what the kernel believes, and the real error
        out["believed"].append(NOISE**2 * held(values) / n)
        out["real"].append(
            np.mean(
                (y.mean() + U @ (values / (values + NOISE**2) * right) - warmer[seen])
                ** 2
            )
        )
        out["patterns"].append(
            [off(y.mean() + left[:, :m] @ right[:m], truth, new) for m in KEEP]
        )
        # the places are in a random order, so the first m are a random draw
        out["places"].append(
            [
                off(few_places(name, X[:m], X, new, y, ell, size), truth, new)
                for m in KEEP
            ]
        )
        out["readings"].append(
            [off(solve_map(K[:m, :m], across[:, :m], y[:m]), truth, new) for m in KEEP]
        )
    return {k: np.mean(v, axis=0).tolist() for k, v in out.items()}


if __name__ == "__main__":
    said, maps = dict(noise=NOISE, counts=COUNTS, keep=KEEP, shown=SHOWN), {}
    for name in NAMES:
        ell, size = choose(name)
        one = dict(ell=ell, size=size, held=[], above=[], error=[], values={})
        for n in COUNTS:
            X, *_ = split(YEAR, n)
            values = np.linalg.eigvalsh(kernel(name, X, X, ell, size))[::-1]
            one["held"].append(held(values))
            one["above"].append(int((values > NOISE**2).sum()))
            one["values"][n] = values.tolist()
            one["error"].append(
                float(
                    np.mean(
                        [
                            off(
                                solve_map(
                                    kernel(name, X, X, ell, size),
                                    kernel(name, new, X, ell, size),
                                    y,
                                ),
                                truth,
                                new,
                            )
                            for X, y, new, truth in (split(year, n) for year in TEST)
                        ]
                    )
                )
            )
        one["less"] = compress(name, ell, size)
        # how the eigenvalues fall from number 300 to 1,000, as a power of the number
        one["slope"] = float(
            np.polyfit(np.log(np.arange(300, 1001)), np.log(values[299:1000]), 1)[0]
        )
        said[name] = one
        # the map of 2015 from 3,000 readings, and some patterns at every cell
        places, _, seen, y = readings(YEAR, 3000)
        across = kernel(name, places, places[seen], ell, size)
        values, U = (
            v[..., ::-1]
            for v in np.linalg.eigh(kernel(name, places[seen], places[seen], ell, size))
        )
        right = U.T @ (y - y.mean())
        maps[name] = y.mean() + across @ (U @ (right / (values + NOISE**2)))
        if name == "matern32":
            show = np.array(SHOWN) - 1
            maps["patterns"] = across @ U[:, show] / values[show] * np.sqrt(len(seen))
        print(
            name,
            ell,
            size,
            np.round(one["held"], 1),
            one["above"],
            np.round(one["error"], 3),
            flush=True,
        )
        print({k: np.round(v, 3).tolist() for k, v in one["less"].items()}, flush=True)
    (HERE / "fits/patterns.json").write_text(json.dumps(said) + "\n")
    np.savez_compressed(
        HERE / "fits/maps.npz", **{k: v.astype(np.float32) for k, v in maps.items()}
    )
