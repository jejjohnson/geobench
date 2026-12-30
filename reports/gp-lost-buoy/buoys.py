"""All 17 buoys, for 20 days after day 0, into `fits/buoys.json` and `fits/clouds.npz`.

Every buoy starts at its real place and drifts on the best map and on 500 possible seas, the same ones for
all of them. The two simple guesses: it stays, or it goes on as on its last day. A second cloud also gets what
a slope can't explain, as a random current that forgets. How strong it is and how long it lasts comes from the
16 other buoys: their real speed against the speed of the seas at the same place and time.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from model import (
    HERE,
    LOST,
    STEP,
    Seas,
    by_factor,
    data,
    draw,
    factor,
    flat,
    forgetful,
    readings,
)
from scipy.optimize import least_squares
from scipy.stats import gaussian_kde

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else CONFIG["draws"]
F, SEED, DAYS = CONFIG["f"], CONFIG["seed"], CONFIG["days"]
CELL = CONFIG["cell"]  # km, for the area of a cloud
WAYS = ("stays", "goes on", "best map", "slope", "slope and rest")
WINDOW = CONFIG["window"]  # days between the two places that give one real speed
PAIRS = CONFIG["pairs"]  # the seas that are used to find the rest


def tracks():
    """Buoy -> (days, places) from day -3 to 20."""
    table = pd.read_csv(HERE / "data/buoys.csv").sort_values(["buoy", "day"])
    return {
        int(name): (
            np.round(part["day"].to_numpy() * 4) / 4,
            flat(part["lon"], part["lat"]),
        )
        for name, part in table.groupby("buoy")
    }


def left_over(name):
    """The products of (real speed - speed on the best map) at two times, and how much of it the seas expect: lag (in 12 hours) -> both sums and the count."""
    days, places = TRACKS[name]
    j = (
        np.flatnonzero(
            (days[1:-1] >= 0) & (days[2:] - days[:-2] < 0.51) & (days[1:-1] % 0.5 == 0)
        )
        + 1
    )
    speed = (places[j + 1] - places[j - 1]) / (days[j + 1] - days[j - 1])[:, None]
    many = np.stack(
        [
            SEAS.current(np.tile(places[i], (PAIRS, 1)), days[i], np.arange(PAIRS))
            for i in j
        ]
    )
    best = np.stack(
        [BEST.current(places[i][None], days[i], np.array([0]))[0] for i in j]
    )
    miss, spread = speed - best, many - best[:, None]
    out = np.zeros((3, 3))
    for a in range(len(j)):
        for b in range(a, len(j)):
            lag = round(2 * (days[j[b]] - days[j[a]]))
            if lag < 3:
                out[lag] += (
                    miss[a] @ miss[b] / 2,
                    (spread[a] * spread[b]).sum() / 2 / PAIRS,
                    1,
                )
    return out


def averaged(size, memory):
    """s² exp(-|t - t'| / T) at lags 0, ½ and 1 day, after both ends became means over WINDOW: a real speed is one."""
    u, lag = WINDOW / memory, np.array([0.5, 1.0])
    return (size / u) ** 2 * np.r_[
        2 * (u - 1 + np.exp(-u)), 2 * (np.cosh(u) - 1) * np.exp(-lag / memory)
    ]


def rest(sums):
    """The size (km a day) and the memory (days) of the current that no slope explains, from the three lags."""
    total, seas, count = sums.T
    left = (total - seas) / count
    fit = least_squares(
        lambda t: (averaged(*np.exp(t)) - left) * np.sqrt(count / count.sum()),
        np.log([12.0, 1.0]),
    )
    size, memory = np.exp(fit.x)
    return dict(
        size=float(size),
        memory=float(memory),
        total=(total / count).tolist(),
        seas=(seas / count).tolist(),
        fitted=averaged(size, memory).tolist(),
    )


def rank(cloud, place):
    """The share of the cloud that lies where it is denser than at `place`, and the area (km²) that holds 90 %."""
    kernel = gaussian_kde(cloud.T)
    own = kernel(cloud.T)
    own = (
        own * len(cloud) - 1 / (2 * np.pi * np.sqrt(np.linalg.det(kernel.covariance)))
    ) / (len(cloud) - 1)  # without the place itself
    low, high = cloud.min(axis=0) - 100, cloud.max(axis=0) + 100
    grid = np.stack(
        np.meshgrid(*(np.arange(a, b, CELL) for a, b in zip(low, high, strict=True))),
        axis=-1,
    ).reshape(-1, 2)
    area = float((kernel(grid.T) > np.quantile(own, 0.1)).sum() * CELL**2)
    return float((own > kernel(place)[0]).mean()), area


def one(name):
    days, places = TRACKS[name]
    start = places[days == 0][0]
    before = (days >= -1) & (days <= 0)
    speed = (
        (start - places[before][0]) / -days[before][0]
        if before.sum() > 1
        else np.full(2, np.nan)
    )
    own = rest(sum(s for k, s in SUMS.items() if k != name))
    rng = np.random.default_rng([SEED, name])
    draws = np.arange(DRAWS)
    clouds = {
        "slope": SEAS.drift(start, DAYS, draws),
        "slope and rest": SEAS.drift(
            start, DAYS, draws, forgetful(own["size"], own["memory"], DAYS, DRAWS, rng)
        ),
    }
    best = BEST.drift(start, DAYS, np.array([0]))[0]
    rows = []
    for day in range(1, DAYS + 1):
        if day not in days:
            continue
        real, j = places[days == day][0], round(day / STEP)
        far = lambda p: float(np.hypot(*(p - real)))
        row = dict(day=day, stays=far(start), best=far(best[j]))
        row["goes on"] = far(start + day * speed) if np.isfinite(speed).all() else None
        for way, cloud in clouds.items():
            c = cloud[:, j]
            share, area = rank(c, real)
            row[way] = dict(middle=far(c.mean(axis=0)), typical=float(np.hypot(*(c - real).T).mean()), spread=float(np.sqrt(c.var(axis=0).sum())), share=share, area=area,
                            energy=float(np.hypot(*(c - real).T).mean() - 0.5 * np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)).sum() / (DRAWS * (DRAWS - 1))))  # fmt: skip
        rows.append(row)
    keep = slice(None, None, round(1 / STEP))
    return (
        name,
        dict(rest=own, rows=rows),
        best[keep],
        {way: cloud[:, keep] for way, cloud in clouds.items()},
    )


if __name__ == "__main__":
    theta = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    X, y, mean = data(readings())
    solve = by_factor(factor(X, theta))
    SEAS, BEST, TRACKS = (
        draw(X, y, theta, solve, DRAWS, F, SEED),
        Seas(theta, X, solve(y)[None]),
        tracks(),
    )
    del solve
    with Pool(os.cpu_count()) as pool:
        SUMS = dict(zip(TRACKS, pool.map(left_over, TRACKS, chunksize=1), strict=True))
    with Pool(os.cpu_count()) as pool:  # a new pool, so that it knows SUMS
        found = pool.map(one, TRACKS, chunksize=1)
    out = dict(
        draws=DRAWS,
        waves=F,
        rest=rest(sum(SUMS.values())),
        buoys={name: about for name, about, _, _ in found},
    )
    (HERE / "fits/buoys.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(
        HERE / "fits/clouds.npz",
        **{
            f"{name} {way}": cloud.astype(np.float32)
            for name, _, best, clouds in found
            for way, cloud in {"best map": best, **clouds}.items()
        },
    )
    print(out["rest"])
    for day in (1, 2, 5, 10, 20):
        rows = [r for b in out["buoys"].values() for r in b["rows"] if r["day"] == day]
        middle = lambda values: round(
            float(np.median([v for v in values if v is not None]))
        )
        print(
            day,
            len(rows),
            {
                w: middle(
                    [
                        r["best" if w == "best map" else w]
                        if w in WAYS[:3]
                        else r[w]["middle"]
                        for r in rows
                    ]
                )
                for w in WAYS
            },
        )
        for w in WAYS[3:]:
            print(
                "   ",
                w,
                "in 90 %:",
                sum(r[w]["share"] <= 0.9 for r in rows),
                "in 50 %:",
                sum(r[w]["share"] <= 0.5 for r in rows),
                "area",
                middle([r[w]["area"] for r in rows]),
                "energy",
                round(np.mean([r[w]["energy"] for r in rows]), 1),
                "best",
                round(np.mean([r["best"] for r in rows]), 1),
            )
