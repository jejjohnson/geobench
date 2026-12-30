"""The whole deep basin on 1 January 2008 from all visits: 200 possible warm layers, and the one of the best map.

The same without the prior's part of the samples (`places only`), and with shared waves instead of places.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
from hide import F, M, cores
from model import (
    HERE,
    Places,
    Samples,
    Visits,
    Waves,
    Weights,
    choose,
    gram,
    inputs,
    ripples,
    settings,
    whitened,
)
from scipy.linalg import cholesky, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAY, S, SEED, CELL, SHOWN = (
    365,
    CONFIG["s"],
    CONFIG["seed"],
    CONFIG["cell"],
    CONFIG["shown"],
)  # CELL in million km²
WARM, SHALLOW = CONFIG["warm"], CONFIG["shallow"]  # °C and m


def main():
    visits, theta, rng = Visits(), settings(), np.random.default_rng(SEED)
    z, L = visits.z, len(visits.z)
    squares = np.loadtxt(HERE / "data/basin.csv", delimiter=",", skiprows=1)
    there = inputs(np.c_[squares, np.full(len(squares), DAY)], z)
    white = solve_triangular(
        cholesky(ripples(theta, z), lower=True), visits.g.T, lower=True
    ).T.ravel()
    clock = perf_counter()
    places = Places(theta, choose(theta, inputs(visits.place, z[::3]), M))
    seconds = {"choose": perf_counter() - clock}
    maps, numbers = {}, {}
    for name, way in (
        ("places", places),
        ("places only", places),
        ("waves", Waves(theta, M, SEED)),
    ):
        clock = perf_counter()
        U = whitened(theta, way.features, visits.place, z).reshape(-1, M)
        solved = Weights(gram(U), U.T @ white)
        del U
        seconds[name + ", summary"] = perf_counter() - clock
        blocks = [there[i : i + 13 * 200] for i in range(0, len(there), 13 * 200)]
        weights = solved.draw(rng, S)
        clock = perf_counter()
        sample = (
            Samples(theta, F, S, rng, places, solved)
            if name == "places"
            else lambda x, way=way, weights=weights: (way.features(x) @ weights).T
        )
        with ThreadPoolExecutor(4) as pool:
            draws = np.concatenate(
                list(pool.map(lambda x: sample(x).astype("f4"), blocks)), axis=1
            )
        seconds[name + ", draws"] = perf_counter() - clock
        best = np.concatenate([way.features(x) @ solved.mean for x in blocks])
        for key, g in ((name, draws), ("map, " + name, best[None])):
            warm, deep = cores(
                (visits.m + visits.s * g.reshape(len(g), -1, L)).astype("f4"), z
            )
            maps[key + " celsius"], maps[key + " metres"] = warm, deep
            total = dict(
                warm=(warm > WARM).sum(axis=1) * CELL,
                shallow=(deep < SHALLOW).sum(axis=1) * CELL,
                mean=warm.mean(axis=1),
                coldest=warm.min(axis=1),
            )
            numbers[key] = {k: v.tolist() for k, v in total.items()}
            print(
                key,
                {
                    k: [round(float(q), 3) for q in np.quantile(v, [0.025, 0.5, 0.975])]
                    for k, v in total.items()
                },
                flush=True,
            )
    print(seconds)
    return (
        squares,
        maps,
        dict(
            area=len(squares) * CELL,
            numbers=numbers,
            seconds=seconds,
            squares=len(squares),
        ),
    )


if __name__ == "__main__":
    squares, maps, out = main()
    (HERE / "fits/region.json").write_text(json.dumps(out))
    keep = {"squares": squares}
    for what in ("celsius", "metres"):
        for name in ("places", "waves"):
            draws = maps[f"{name} {what}"]
            keep |= {
                f"{name} {what}": draws[:SHOWN],
                f"{name} {what} map": maps[f"map, {name} {what}"][0],
            }
            (
                keep[f"{name} {what} low"],
                keep[f"{name} {what} middle"],
                keep[f"{name} {what} high"],
            ) = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
    keep["warm"], keep["shallow"] = (
        (maps["places celsius"] > WARM).mean(axis=0),
        (maps["places metres"] < SHALLOW).mean(axis=0),
    )
    np.savez_compressed(
        HERE / "fits/region.npz", **{k: v.astype("f4") for k, v in keep.items()}
    )
