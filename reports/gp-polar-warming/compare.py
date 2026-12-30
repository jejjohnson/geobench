"""How far the summary is from the full table, where the full table still fits: `python compare.py <which>`.

    day     5 January, the whole globe without the time: 3,767 readings. The gap in nats against M, for the harmonics and
            for four ways to choose as many places; the settings that each number of harmonics would choose, as a summary
            and as a prior; and the map against the exact one.
    north   the same day north of 40° N: all harmonics, the mixtures of a cap, and the best of the places.
    line    the readings within 500 km of 80° N 90° E, as a function of the time only: the waves with and without room.

Writes `fits/compare_<which>.json`, and for the day also `fits/compare_day.npz`, its maps.
"""

import sys
from math import log, pi

import numpy as np
from model import (
    EARTH,
    HERE,
    NORTH,
    Cap,
    Waves,
    apart,
    day_of,
    exact,
    grid,
    harmonics,
    in_time,
    kernel,
    readings,
    roots,
    save,
)
from scipy.cluster.vq import kmeans2
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DAY = CONFIG["day"]  # 5 January
DEGREES = CONFIG["degrees"]
SHOWN = CONFIG["shown"]
FLAT = ("size", "reach", "noise")


def weigh(U, y, size, noise):
    """The bound, the score with the features as the prior, and the weights, for the whitened features U."""
    B = U.T @ U / noise**2 + np.eye(U.shape[1])
    L = np.linalg.cholesky(B)
    c = solve_triangular(L, U.T @ y, lower=True) / noise**2
    prior = (
        -0.5 * (y @ y / noise**2 - c @ c)
        - np.log(np.diag(L)).sum()
        - len(y) * (log(noise) + 0.5 * log(2 * pi))
    )
    return (
        prior - (len(y) * size**2 - (U**2).sum()) / (2 * noise**2),
        prior,
        L,
        solve_triangular(L.T, c),
    )


def best(score, start):
    found = minimize(
        lambda logs: -score(np.exp(logs)),
        np.log(start),
        method="L-BFGS-B",
        options={"ftol": 1e-9},
    )
    return np.exp(found.x).tolist(), -float(found.fun)


def from_places(theta, Z, p):
    zero = np.zeros(len(Z))
    K = kernel(theta, Z, zero, Z, zero)
    L = np.linalg.cholesky(K + 1e-9 * theta["size"] ** 2 * np.eye(len(Z)))
    return solve_triangular(
        L, kernel(theta, Z, zero, p, np.zeros(len(p))), lower=True
    ).T, float(np.linalg.cond(K))


def spiral(M):
    """Places spread evenly over the sphere (Fibonacci)."""
    i = np.arange(M) + 0.5
    z = 1 - 2 * i / M
    return on_globe(np.degrees(np.arcsin(z)), np.degrees(pi * (1 + 5**0.5) * i))


def greedy(theta, p, M):
    """One reading after the other, always the one that the places so far see worst."""
    lost, C, chosen = np.full(len(p), theta["size"] ** 2), np.zeros((M, len(p))), []
    for j in range(M):
        i = int(lost.argmax())
        chosen.append(i)
        row = kernel(theta, p[i : i + 1], np.zeros(1), p, np.zeros(len(p)))[0]
        C[j] = (row - C[:j, i] @ C[:j]) / np.sqrt(lost[i])
        lost = np.maximum(lost - C[j] ** 2, 0)
    return p[chosen]


def clusters(p, M):
    """The middles of M clusters of readings (k-means)."""
    middles = kmeans2(p, M, iter=15, minit="++", seed=CONFIG["seed"])[0]
    return middles / np.linalg.norm(middles, axis=1)[:, None]


def one_day(p, y):
    zero, Y = np.zeros(len(p)), harmonics(p, max(DEGREES))
    features = lambda theta, L: Y[:, : (L + 1) ** 2] * roots(theta, L)  # noqa: E731
    make = lambda x: dict(zip(FLAT, x, strict=True), memory=1.0)  # noqa: E731
    chosen, top = best(lambda x: exact(make(x), p, zero, y), [9.7, 0.48, 1.9])
    theta = make(chosen)
    print("exact", chosen, top, flush=True)
    rng, gaps, fitted = np.random.default_rng(CONFIG["seed_one_day"]), [], []
    for L in DEGREES:
        M = (L + 1) ** 2
        rows = dict(harmonics=(features(theta, L), 1.0))
        for name, Z in dict(
            random=p[rng.choice(len(p), M, replace=False)],
            clusters=clusters(p, M),
            spiral=spiral(M),
            greedy=greedy(theta, p, M),
        ).items():
            rows[name] = from_places(theta, Z, p)
        gaps.append(
            dict(L=L, M=M)
            | {
                k: float(top - weigh(U, y, theta["size"], theta["noise"])[0])
                for k, (U, _) in rows.items()
            }
            | {f"{k}_condition": c for k, (_, c) in rows.items()}
        )
        row = dict(L=L, M=M)
        for i, way in enumerate(("bound", "prior")):
            row[way], row[f"{way}_score"] = best(
                lambda x, i=i, L=L: weigh(features(make(x), L), y, x[0], x[2])[i],
                chosen,
            )
        fitted.append(row)
        print(gaps[-1], row, flush=True)

    # the maps, on a grid of 4 degrees
    lat, lon = np.arange(-88, 89, 4.0), np.arange(-180, 180, 4.0)
    spots = grid(lat, lon)
    _, mean, variance = exact(theta, p, zero, y, spots, np.zeros(len(spots)))
    area = np.repeat(np.cos(np.radians(lat)), len(lon))
    maps, close, G = [mean], [], harmonics(spots, max(SHOWN))
    bars = [np.sqrt(variance)]
    for L in SHOWN:
        U = features(theta, L)
        bound, _, triangle, w = weigh(U, y, theta["size"], theta["noise"])
        V = G[:, : (L + 1) ** 2] * roots(theta, L)
        maps.append(V @ w)
        bars.append(
            np.sqrt(
                theta["size"] ** 2
                - (V**2).sum(1)
                + (solve_triangular(triangle, V.T, lower=True) ** 2).sum(0)
            )
        )
        off = lambda a, b: float(np.sqrt(np.average((a - b) ** 2, weights=area)))  # noqa: E731
        close.append(
            dict(
                L=L,
                M=(L + 1) ** 2,
                gap=float(top - bound),
                mean=off(maps[-1], mean),
                bar=off(bars[-1], bars[0]),
                exact_bar=off(bars[0], 0),
            )
        )
        print(close[-1], flush=True)
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/compare_day.npz",
        lat=lat,
        lon=lon,
        means=np.float32(maps),
        bars=np.float32(bars),
        L=[0, *SHOWN],
    )
    return dict(
        readings=len(y),
        settings=dict(zip(FLAT, chosen, strict=True)),
        score=top,
        gaps=gaps,
        fitted=fitted,
        maps=close,
    )


def one_region(p, y):
    zero = np.zeros(len(p))
    make = lambda x: dict(zip(FLAT, x, strict=True), memory=1.0)  # noqa: E731
    chosen, top = best(lambda x: exact(make(x), p, zero, y), [10, 0.4, 2])
    theta, rows, once = make(chosen), [], Waves(0, 1, 0)
    for L in (12, 16, 20, 24, 28):
        everything = harmonics(p, L) * roots(theta, L)
        cap = harmonics(p, L) @ Cap(L, once, theta).mix
        M = cap.shape[1]
        even = spiral(
            round(2 * M / (1 - np.cos(np.radians(50))))
        )  # M of them inside the cap
        gap = lambda U: float(top - weigh(U, y, theta["size"], theta["noise"])[0])  # noqa: E731
        rows.append(
            dict(
                L=L,
                everything=(L + 1) ** 2,
                everything_gap=gap(everything),
                M=M,
                cap=gap(cap),
                greedy=gap(from_places(theta, greedy(theta, p, M), p)[0]),
                spiral=gap(
                    from_places(theta, even[even[:, 2] > np.cos(np.radians(50))], p)[0]
                ),
            )
        )
        print(rows[-1], flush=True)
    return dict(
        readings=len(y),
        settings=dict(zip(FLAT, chosen, strict=True)),
        score=top,
        rows=rows,
    )


def one_line(t, y):
    """Time only: the bound of the waves against the room at both ends, for F pairs of waves for every 25 days."""
    lag = np.abs(np.subtract.outer(t, t))
    eye, two_pi = np.eye(len(t)), 0.5 * len(t) * log(2 * pi)

    def full(x):
        L = np.linalg.cholesky(x[0] ** 2 * in_time(lag / x[1]) + x[2] ** 2 * eye)
        return (
            -0.5 * (solve_triangular(L, y, lower=True) ** 2).sum()
            - np.log(np.diag(L)).sum()
            - two_pi
        )

    chosen, top = best(full, [15, 4, 3])
    size, memory, noise = chosen
    new, rows = np.linspace(0, 25, 126), []
    K = size**2 * in_time(lag / memory) + noise**2 * eye
    cross = size**2 * in_time(np.abs(np.subtract.outer(new, t)) / memory)
    out = dict(
        place=[80, 90],
        days=t.tolist(),
        kelvin=y.tolist(),
        settings=chosen,
        score=top,
        new=new.tolist(),
    )
    out["exact"] = [
        (cross @ np.linalg.solve(K, y)).tolist(),
        np.sqrt(size**2 - (cross.T * np.linalg.solve(K, cross.T)).sum(0)).tolist(),
    ]
    for room in (0.0, 8.0):
        for F in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
            waves = Waves(-room, 25 + room, F)
            triangle = np.linalg.cholesky(waves.covariance(memory))
            U, V = (
                size * solve_triangular(triangle, waves(s).T, lower=True).T
                for s in (t, new)
            )
            bound, _, L, w = weigh(U, y, size, noise)
            bar = np.sqrt(
                np.maximum(
                    size**2
                    - (V**2).sum(1)
                    + (solve_triangular(L, V.T, lower=True) ** 2).sum(0),
                    0,
                )
            )
            rows.append(
                dict(
                    room=room,
                    F=F,
                    M=waves.T,
                    gap=top - bound,
                    mean=(V @ w).round(2).tolist(),
                    bar=bar.round(2).tolist(),
                )
            )
        print(room, [round(r["gap"], 2) for r in rows if r["room"] == room], flush=True)
    return out | dict(rows=rows)


if __name__ == "__main__":
    places, days, kelvin, _ = readings()
    y, today, north = kelvin - kelvin.mean(), day_of(days) == DAY, places[:, 2] > NORTH
    if sys.argv[1] == "day":
        out = one_day(places[today], y[today])
    elif sys.argv[1] == "north":
        out = one_region(
            places[today & north], kelvin[today & north] - kelvin[today & north].mean()
        )
    else:
        near = (
            apart(places, on_globe(np.array([80.0]), np.array([90.0])))[:, 0]
            < 500 / EARTH
        )
        out = one_line(days[near], kelvin[near] - kelvin[near].mean()) | dict(
            middle=float(kelvin[near].mean())
        )
    save(f"compare_{sys.argv[1]}", out)
