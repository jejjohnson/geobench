"""How good is the map where nobody looked: under the clouds, against six buoys, and in twelve holes that we cut ourselves.

    pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:hide

A hole is a circle of 250 km for three nights. The readings in it are taken away from every method, and the mean of each
square of 40 km and night has to be predicted. Every method finds its settings and places again, without the holes.
"""

import json

import jax.numpy as jnp
import numpy as np
from explain import climb_settings
from model import (
    BUOYS,
    HERE,
    HOURS,
    MIDNIGHT,
    NIGHTS,
    PLACES,
    SEED,
    SIDE,
    Sea,
    celsius,
    exact_predict,
    exact_score,
    first_places,
    flat,
    guess,
    in_blocks,
    load,
    predict,
    read_buoy,
    train,
    write_json,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HOLES, RADIUS, LONG = CONFIG["holes"], CONFIG["radius"], CONFIG["long"]
FEW = CONFIG["few"]


def between(night, clear, warm):
    """The straight line in time between the last and the next clear night (or the one that there is)."""
    return np.interp(night, clear, warm) if len(clear) else np.nan


def summary_of(rows, kind):
    miss, bar = (np.array([row[kind][k] for row in rows], float) for k in (0, 1))
    miss, bar = miss[np.isfinite(miss)], bar[np.isfinite(miss)]
    return dict(
        rmse=np.sqrt((miss**2).mean()),
        mean=miss.mean(),
        inside=(np.abs(miss) < 2 * bar).mean() if np.isfinite(bar).all() else None,
        bar=bar.mean() if np.isfinite(bar).all() else None,
        count=len(miss),
    )


def models(sea, level, rng, again=False):
    """The ways to predict: each a function of new places that gives the mean and the variance.

    `again` trains on the readings that `sea` still has, instead of reading what `fit.py` found."""
    ways = {}
    for name in ("grouped", "alone"):
        if again:
            start = first_places(sea, PLACES, rng, guess())
            theta, places, state, _ = train(
                sea, level, guess(), start, rng, grouped=name == "grouped"
            )
        else:
            theta, places, state = load(name)
        ways[name] = (
            lambda z, a=(theta, places, state): predict(*a, z),
            float(jnp.exp(theta[3])),
        )
    x, y = sea.batch(rng, FEW, True)
    x, y = jnp.asarray(x), jnp.asarray(y - level)
    theta, _ = climb_settings(lambda t: exact_score(t, x, y), guess())
    ways["exact"] = (lambda z: exact_predict(theta, x, y, z), float(jnp.exp(theta[3])))
    return ways, np.exp(theta).tolist()


def ask(function, new):
    pad = np.resize(new, (-(-len(new) // 2000) * 2000, 3))
    mean, var = in_blocks(function, pad, 2000)
    return mean[: len(new)], np.sqrt(var[: len(new)])


def with_shared(bar, way, ways):
    """The error bar of the water in a square: what a square shares is a part of the sea, unless every pixel has its own error."""
    return float(np.hypot(bar, 0.0 if way == "alone" else ways[way][1]))


def code(sea, rows):
    """One number for the night and the square of each reading."""
    return sea.night[rows].astype("i8") * 10**7 + sea.square[sea.row[rows]]


def squares(sea, rows):
    """Mean place, time and temperature of the readings `rows` by night and square, with their number."""
    x, y = sea.at(rows)
    kinds, at, count = np.unique(
        code(sea, rows), return_inverse=True, return_counts=True
    )
    mean = lambda v: np.bincount(at, v) / count
    return (
        kinds // 10**7,
        kinds % 10**7,
        np.stack([mean(x[:, k]) for k in range(3)], 1),
        mean(y),
        count,
    )


def buoys(sea, level, rng):
    ways, settings = models(sea, level, rng)
    rows, places = [], {}
    for name in BUOYS:
        (lat, lon), water = read_buoy(name)
        places[name] = (lat, lon)
        here = flat(lat, lon)
        far = np.hypot(*(sea.pixel - here).T)
        near, wide = np.flatnonzero(far < 20), np.flatnonzero(far < 50)
        looks = sea.sst.reshape(len(sea.time), -1)
        night = np.arange(len(sea.time)) // HOURS
        warm = [looks[night == n][:, near] for n in range(NIGHTS)]
        clear = [n for n in range(NIGHTS) if (warm[n] > 0).sum() > 50]
        seen = [celsius(warm[n][warm[n] > 0]).mean() for n in clear]
        new = np.stack(
            [
                np.full(NIGHTS, here[0]),
                np.full(NIGHTS, here[1]),
                np.arange(NIGHTS) + MIDNIGHT,
            ],
            1,
        )
        said = {way: ask(function, new) for way, (function, _) in ways.items()}
        for n in np.flatnonzero(np.isfinite(water)):
            row = dict(
                buoy=name,
                night=int(n),
                water=water[n],
                cloudy=bool((looks[night == n][:, wide] > 0).sum() == 0),
                clear=int(n) in clear,
            )
            row |= {
                way: [float(m[n] + level - water[n]), with_shared(s[n], way, ways)]
                for way, (m, s) in said.items()
            }
            # the satellite's own mean on a clear night, and between the clear nights otherwise
            row["line"] = [between(n, clear, seen) - water[n], None]
            rows.append(row)
    kinds = {
        "all": rows,
        "cloudy": [r for r in rows if r["cloudy"]],
        "clear": [r for r in rows if r["clear"]],
    }
    return dict(
        places=places,
        rows=rows,
        exact_settings=settings,
        table={
            k: {
                way: summary_of(v, way) for way in ("grouped", "alone", "exact", "line")
            }
            for k, v in kinds.items()
        },
    )


def holes(sea, rng):
    """Cut the holes where at least two thirds of the squares have readings."""
    found, hidden, spot = [], np.zeros(len(sea), bool), sea.pixel
    while len(found) < HOLES:
        night, centre = (
            int(rng.integers(1, NIGHTS - LONG - 1)),
            rng.uniform([-750, -650], [950, 750]),
        )
        inside = np.hypot(*(spot - centre).T) < RADIUS
        rows = np.flatnonzero(
            inside[sea.row] & (sea.night >= night) & (sea.night < night + LONG)
        )
        apart = all(
            abs(night - n) >= LONG or np.hypot(*(centre - c)) > 2 * RADIUS
            for n, c in found
        )
        full = len(np.unique(code(sea, rows))) / (LONG * np.pi * RADIUS**2 / SIDE**2)
        if apart and full > 2 / 3:
            found.append((night, centre))
            hidden[rows] = True
            print("hole", len(found), night, centre.round(), round(full, 2), flush=True)
    truth = [squares(sea, np.flatnonzero(hidden))]
    night, square, place, warm, count = truth[0]
    known = squares(sea, np.flatnonzero(~hidden))
    by_square = {}
    for n, q, w in zip(known[0], known[1], known[3], strict=True):
        by_square.setdefault(int(q), []).append((n, w))
    sea.keep = ~hidden
    sea.sort()
    level = float(sea.batch(rng, FEW, True)[1].mean())
    ways, settings = models(sea, level, rng, again=True)
    said = {way: ask(function, place) for way, (function, _) in ways.items()}
    rows = []
    for i in range(len(warm)):
        if count[i] < 100:
            continue
        hole = min(
            range(HOLES),
            key=lambda h: (
                np.hypot(*(place[i, :2] - found[h][1]))
                + 1e4 * (not 0 <= night[i] - found[h][0] < LONG)
            ),
        )
        row = dict(hole=hole, night=int(night[i]))
        for way, (m, s) in said.items():
            row[way] = [float(m[i] + level - warm[i]), with_shared(s[i], way, ways)]
        pairs = by_square.get(int(square[i]), [])
        row["line"] = [
            between(night[i], [p[0] for p in pairs], [p[1] for p in pairs]) - warm[i],
            None,
        ]
        rows.append(row)
    names = ("grouped", "alone", "exact", "line")
    each = {
        way: [
            summary_of([r for r in rows if r["hole"] == h], way)["rmse"]
            for h in range(HOLES)
        ]
        for way in names
    }
    # how sure is the difference? draw the holes again
    draws = rng.integers(HOLES, size=(4000, HOLES))
    more = {
        way: np.array(each[way]) - np.array(each["grouped"])
        for way in names
        if way != "grouped"
    }
    gain = {
        way: dict(
            mean=m.mean(),
            low=np.percentile(m[draws].mean(1), 2.5),
            high=np.percentile(m[draws].mean(1), 97.5),
        )
        for way, m in more.items()
    }
    return dict(
        squares=len(rows),
        hidden=int(hidden.sum()),
        holes=[dict(night=n, centre=c.tolist()) for n, c in found],
        exact_settings=settings,
        trained={way: noise for way, (_, noise) in ways.items()},
        table={way: summary_of(rows, way) for way in names},
        by_hole=each,
        gain=gain,
    )


if __name__ == "__main__":
    level = json.loads((HERE / "fits/fit.json").read_text())["level"]
    sea, rng = Sea(), np.random.default_rng([SEED, 4])
    said = dict(buoys=buoys(sea, level, rng))
    print(json.dumps(said["buoys"]["table"], indent=1, default=float), flush=True)
    said["holes"] = holes(sea, rng)
    print(
        json.dumps(
            {k: v for k, v in said["holes"].items() if k != "holes"},
            indent=1,
            default=float,
        )
    )
    write_json("hidden", said)
