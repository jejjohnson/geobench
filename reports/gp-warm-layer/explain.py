"""Against the exact GP on 130 visits (8,450 numbers): the summary at M places, and as many shared waves.

The judge is a set of 60 squares of the basin on 1 January 2008, at every depth. The variances are computed and not
counted from draws; `core` compares the draws themselves, with the exact ones, in what we want to know.

`growing` has no judge: all visits, more and more places, and what the bound and the best map of the basin make of it.
"""

import json

import numpy as np
from hide import cores
from model import (
    HERE,
    Places,
    Samples,
    Visits,
    Waves,
    Weights,
    bound,
    choose,
    covariance,
    gram,
    inputs,
    kernel,
    ripples,
    settings,
    whitened,
)
from scipy.linalg import cholesky, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAY, VISITS, SQUARES, COUNTS, F, S = (
    365,
    CONFIG["visits"],
    CONFIG["squares"],
    CONFIG["counts"],
    CONFIG["f"],
    CONFIG["s"],
)
MORE = CONFIG["more"]


def main():
    visits, theta, rng = Visits(), settings(), np.random.default_rng(CONFIG["seed"])
    z, L = visits.z, len(visits.z)
    some = rng.choice(len(visits.g), VISITS, replace=False)
    place, g = visits.place[some], visits.g[some]
    squares = rng.permutation(
        np.loadtxt(HERE / "data/basin.csv", delimiter=",", skiprows=1)
    )[:SQUARES]
    there = inputs(np.c_[squares, np.full(SQUARES, DAY)], z)
    x = inputs(place, z)
    size = theta["size"] ** 2

    factor = cholesky(covariance(theta, place, z), lower=True, overwrite_a=True)
    half = solve_triangular(factor, g.ravel(), lower=True)
    score = (
        -0.5 * half @ half
        - np.log(np.diag(factor)).sum()
        - 0.5 * g.size * np.log(2 * np.pi)
    )
    cross = solve_triangular(factor, kernel(theta, x, there), lower=True)
    mean, spread = cross.T @ half, np.sqrt(size - (cross**2).sum(axis=0))
    left = kernel(theta, there, there) - cross.T @ cross
    left[np.diag_indices_from(left)] += 1e-6
    draws = mean + rng.normal(size=(S, len(there))) @ cholesky(left, lower=True).T
    celsius = lambda one: visits.m + visits.s * one.reshape(-1, SQUARES, L)
    exact_core = np.sort(cores(celsius(draws), z)[0], axis=0)

    white = solve_triangular(
        cholesky(ripples(theta, z), lower=True), g.T, lower=True
    ).T.ravel()
    order = choose(theta, x[::3], max(COUNTS))
    out = dict(score=score, spread=float(spread.mean()), rows=[])
    for M in COUNTS:
        row = dict(M=M)
        for name, way in (
            ("places", Places(theta, order[:M])),
            ("waves", Waves(theta, M, 0)),
        ):
            U = whitened(theta, way.features, place, z).reshape(-1, M)
            solved = Weights(gram(U), U.T @ white)
            features = way.features(there)
            its_mean, seen = solved.map(features)
            shares = {name: seen}
            if name == "places":
                row["gap"] = float(score - bound(theta, U, white, z, VISITS)[0])
                shares = {
                    "places": seen + size - (features**2).sum(axis=1),
                    "places only": seen,
                }
                core = cores(celsius(Samples(theta, F, S, rng, way, solved)(there)), z)[
                    0
                ]
            else:
                core = cores(celsius((features @ solved.draw(rng, S)).T), z)[0]
            row[name + " mean"] = float(np.sqrt(((its_mean - mean) ** 2).mean()))
            row[name + " core"] = float(
                np.abs(np.sort(core, axis=0) - exact_core).mean()
            )
            for key, variance in shares.items():
                row[key + " spread"] = float(
                    np.sqrt(np.maximum(variance, 0)).mean() / spread.mean()
                )
        out["rows"].append(row)
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
    again = np.sort(
        cores(
            celsius(
                mean + rng.normal(size=(S, len(there))) @ cholesky(left, lower=True).T
            ),
            z,
        )[0],
        axis=0,
    )
    out["core by chance"] = float(np.abs(again - exact_core).mean())
    return out


def growing():
    """All visits with M places: the bound, and the best map's area above 1 °C (million km²) and mean core (°C)."""
    visits, theta = Visits(), settings()
    z = visits.z
    squares = np.loadtxt(HERE / "data/basin.csv", delimiter=",", skiprows=1)
    white = solve_triangular(
        cholesky(ripples(theta, z), lower=True), visits.g.T, lower=True
    ).T.ravel()
    order = choose(theta, inputs(visits.place, z[::3]), max(MORE))
    out = []
    for M in MORE:
        places = Places(theta, order[:M])
        U = whitened(theta, places.features, visits.place, z).reshape(-1, M)
        solved = Weights(gram(U), U.T @ white)
        score = float(bound(theta, U, white, z, len(visits.g))[0])
        del U
        there = (
            inputs(np.c_[some, np.full(len(some), DAY)], z)
            for some in np.array_split(squares, 16)
        )
        best = np.concatenate(
            [places.features(x) @ solved.mean for x in there]
        ).reshape(-1, len(z))
        warm = cores(visits.m + visits.s * best, z)[0]
        out.append(
            dict(
                M=M,
                bound=score,
                area=float((warm > 1).sum() * 0.05**2),
                core=float(warm.mean()),
            )
        )
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    out = main() | {"growing": growing()}
    (HERE / "fits/explain.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("rows", "growing")})
