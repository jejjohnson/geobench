"""The storm of 2 November 2023: the finished map, the map after every step of three solvers, and what they cost."""

import json
import time

import numpy as np
from model import (
    EARTH,
    HERE,
    STORM,
    Stopped,
    covariance,
    finish,
    kernel,
    readings,
    scaled,
    settings,
)
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, eigsh

from geobench.tutorials.globe import on_globe
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


# directions of each kind, readings first: (readings, steps), and the counts that the page can show
WAYS = CONFIG["ways"]
SHOWN = CONFIG["shown"]
FEWER = CONFIG["fewer"]  # every so many readings
EXTRA = CONFIG["extra"]  # steps that BayesCG looks ahead
SHIP = CONFIG["ship"]
TOO_HIGH = CONFIG["too_high"]  # m
LAT, LON = (
    axis.ravel()
    for axis in np.meshgrid(
        np.arange(40.25, 62, 0.5), np.arange(-39.75, 0, 0.5), indexing="ij"
    )
)


def route(places=81):
    """The great circle of the ship: latitude, longitude and the distance sailed, km."""
    start, end = on_globe(*np.array(SHIP).T)
    whole = np.arccos(start @ end)
    u = np.linspace(0, 1, places)[:, None]
    path = (np.sin((1 - u) * whole) * start + np.sin(u * whole) * end) / np.sin(whole)
    return (
        np.degrees(np.arcsin(path[:, 2])),
        np.degrees(np.arctan2(path[:, 1], path[:, 0])),
        u[:, 0] * whole * EARTH,
    )


def condition(A, factor):
    """Largest over smallest eigenvalue."""
    smallest = (
        1
        / eigsh(
            LinearOperator(A.shape, lambda v: cho_solve(factor, v)),
            k=1,
            return_eigenvectors=False,
            tol=1e-3,
        )[0]
    )
    return float(eigsh(A, k=1, return_eigenvectors=False, tol=1e-3)[0] / smallest)


if __name__ == "__main__":
    theta = settings()
    rows, _ = readings(STORM)
    typical = rows[:, 3].mean()
    y, a = rows[:, 3] / typical - 1, scaled(theta, rows)
    with np.load(HERE / "data/land.npz") as saved:
        sea = saved["height"] < 0
    lat, lon, _ = route()
    places = scaled(
        theta,
        np.stack(
            [
                np.zeros(sea.sum() + len(lat)),
                np.append(LAT[sea], lat),
                np.append(LON[sea], lon),
            ],
            axis=1,
        ),
    )
    G = sea.sum()

    start = time.perf_counter()
    mean, variance = finish(theta, a, y, places)
    out = dict(
        readings=len(y),
        mean_height=typical,
        places=int(G),
        seconds=dict(finish=time.perf_counter() - start),
        ways={},
        fewer=[],
    )
    start = time.perf_counter()
    cross = kernel(theta, places, a)
    seconds_cross = time.perf_counter() - start
    out["data_sd"] = typical * rms(np.sqrt(variance[:G]))

    def compare(m, v):
        """How far the guess is off, the part of the bar from stopping, the whole bar, and how often two of the parts hold it; the sea only."""
        work = np.sqrt(np.maximum(v - variance, 0))[:G]
        off = np.abs(m - mean)[:G]
        return dict(
            off=typical * rms(off),
            work=typical * rms(work),
            total=typical * rms(np.sqrt(v[:G])),
            inside=float((off < 2 * work + 1e-12).mean()),
        )

    maps = dict(mean=mean, sd=np.sqrt(variance), sea=sea)
    for way, (reads, steps) in WAYS.items():
        solve, taken = Stopped(theta, a, y, reads + steps), [0.0]
        residual = [1.0]
        start = time.perf_counter()
        for _ in range(reads):
            solve.read()
            taken.append(time.perf_counter() - start)
            residual.append(np.linalg.norm(solve.residual) / np.linalg.norm(y))
        if steps:
            A = covariance(theta, a)
        for _ in range(steps):
            solve.step(A)
            taken.append(time.perf_counter() - start)
            residual.append(np.linalg.norm(solve.residual) / np.linalg.norm(y))
        start = time.perf_counter()
        means, totals = solve.map(cross)
        seconds_map = (time.perf_counter() - start) / solve.count
        means = np.concatenate([np.zeros((len(places), 1)), means], axis=1)
        totals = np.concatenate(
            [np.full((len(places), 1), theta["size"] ** 2), totals], axis=1
        )
        curve = [compare(means[:, j], totals[:, j]) for j in range(solve.count + 1)]
        out["ways"][way] = {
            name: [round(row[name], 5) for row in curve] for name in curve[0]
        }
        out["ways"][way] |= dict(
            seconds=[
                round(t + seconds_cross + seconds_map * j, 3)
                for j, t in enumerate(taken)
            ],
            residual=[float(f"{r:.3g}") for r in residual],
            shown=SHOWN[way],
        )
        maps |= {
            f"{way}_mean": means[:, SHOWN[way]].T,
            f"{way}_sd": np.sqrt(np.maximum(totals[:, SHOWN[way]], 0)).T,
        }
        if way == "cg":
            ahead = (means[:, 11 : 11 + EXTRA] - means[:, 10 : 10 + EXTRA])[:G]
            out["bayescg"] = dict(
                after=10,
                extra=EXTRA,
                said=typical * rms(np.sqrt((ahead**2).sum(axis=1))),
                off=curve[10]["off"],
            )
    for every in FEWER:
        start = time.perf_counter()
        m, v = finish(theta, a[::every], y[::every], places)
        out["fewer"].append(
            dict(
                every=every,
                readings=len(y[::every]),
                seconds=time.perf_counter() - start,
            )
            | compare(m, v)
        )

    out["condition"] = condition(A, cho_factor(A, lower=True))
    # where the usual bar would be the most wrong after ten steps
    ten = maps["cg_mean"][SHOWN["cg"].index(10)][:G]
    worst = int((np.abs(ten - mean[:G]) / np.sqrt(variance[:G])).argmax())
    out["ghost"] = dict(
        lat=float(LAT[sea][worst]), lon=float(LON[sea][worst]), guess=typical * (1 + ten[worst]), finished=typical * (1 + mean[worst]),
        data_sd=typical * np.sqrt(variance[worst]), total_sd=typical * float(maps["cg_sd"][SHOWN["cg"].index(10)][worst]),
    )  # fmt: skip
    np.savez_compressed(
        HERE / "fits/storm.npz",
        **{k: v if k == "sea" else v.astype(np.float32) for k, v in maps.items()},
    )
    (HERE / "fits/storm.json").write_text(json.dumps(out) + "\n")
    print({k: v for k, v in out.items() if k != "ways"})
