"""The maps of every day at noon, and how warm the cap north of 60° N was. Writes `fits/pole.npz` and `fits/pole.json`.

The mean of the cap is an average of the field, so its error bar comes from the same summary: with a the average of U
over the cap, the variance is aᵀ B⁻¹ a plus what the waves cannot see, wᵀ K w − aᵀ a.
"""

import numpy as np
from model import (
    DAYS,
    HERE,
    NORTH,
    cap_summary,
    day_of,
    grid,
    kernel,
    readings,
    save,
    settings,
    summary,
)
from scipy.linalg import solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CAP = CONFIG["cap"]


def cap_mean(solved, times):
    z, w = np.polynomial.legendre.leggauss(8)
    low = np.sin(np.radians(CAP))
    lat, lon = (
        np.degrees(np.arcsin(low + (z + 1) / 2 * (1 - low))),
        np.arange(0, 360, 15.0),
    )
    spots, weights = grid(lat, lon), np.repeat(w / 2 / len(lon), len(lon))
    zero, out = np.zeros(len(spots)), []
    whole = weights @ kernel(solved.theta, spots, zero, spots, zero) @ weights
    for t in times:
        a = weights @ solved.summary.whiten(
            solved.theta, solved.summary.bare(spots, zero + t)
        )
        half = solve_triangular(solved.factor[0], a, lower=True)
        out.append((a @ solved.mean, np.sqrt(half @ half + whole - a @ a)))
    return np.array(out).T


if __name__ == "__main__":
    places, days, kelvin, _ = readings()
    noon, times = np.arange(DAYS) + 0.5, np.arange(0, DAYS + 0.01, 0.25)
    saved, told = dict(noon=noon, times=times), {}
    for way, size, chosen, lat, lon in (
        ("north", "north", "north", np.arange(90, 39, -2.5), np.arange(0, 360, 5.0)),
        (
            "globe",
            "large",
            "thin",
            np.arange(-87.5, 88, 5.0),
            np.arange(-177.5, 180, 5.0),
        ),
    ):
        theta = settings(chosen)
        mine = places[:, 2] > NORTH if way == "north" else np.ones(len(kelvin), bool)
        waves, middle = (
            cap_summary(theta) if way == "north" else summary(size),
            kelvin[mine].mean(),
        )
        solved = waves.solve(
            theta, waves.pass_over(places[mine], days[mine], kelvin[mine] - middle)
        )
        spots = grid(lat, lon)
        maps = [solved.map(spots, np.full(len(spots), t)) for t in noon]
        saved |= {
            f"{way}_lat": lat,
            f"{way}_lon": lon,
            f"{way}_mean": np.float32([m + middle for m, _ in maps]),
            f"{way}_bar": np.float32([np.sqrt(v) for _, v in maps]),
        }
        mean, bar = cap_mean(solved, times)
        saved[f"{way}_cap"] = np.float32([mean + middle, bar])
        told[way] = dict(
            numbers=waves.M,
            readings=int(mine.sum()),
            bound=solved.score,
            lost=solved.lost / int(mine.sum()),
            settings=theta,
            coldest=float(mean.min() + middle),
            warmest=float(mean.max() + middle),
            warmest_day=float(times[mean.argmax()]),
            bar=float(np.median(bar)),
        )
        print(way, told[way], np.round(mean[2::4] + middle, 1), flush=True)
    # the plain mean of the readings in the cap, day by day
    inside = places[:, 2] > np.sin(np.radians(CAP))
    day = day_of(days[inside])
    saved["counted"] = (
        np.bincount(day, minlength=DAYS),
        np.bincount(day, kelvin[inside], DAYS) / np.bincount(day, minlength=DAYS),
    )
    np.savez_compressed(HERE / "fits/pole.npz", **saved)
    save("pole", told)
    print(np.round(saved["counted"][1], 1))
