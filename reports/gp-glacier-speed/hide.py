"""Weeks that nobody saw, and a radar as an outside judge: writes `fits/hidden.json`.

One window of 45 days a year is hidden at every place, with every pair of images that touches it, and predicted from the
rest. A tenth of the pairs, anywhere in time, is hidden too, to judge the map between its readings. The radar of
Sentinel-1 is never used in a fit. It sees the glacier in the polar night, when the others are blind.

The hidden readings don't help to clean the others, and not to find the settings. False matches among them are found
with all readings and left out of the scores (`with_false` has them in).
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import (
    HERE,
    HIDDEN,
    exact,
    grid,
    group_sizes,
    in_window,
    load,
    noise,
    one_in_ten,
    predict,
    saved_settings,
    solve,
    split,
    summarise,
    windows,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FEW = CONFIG["few"]
GRIDS = CONFIG["grids"]
WINTER = CONFIG[
    "winter"
]  # from the start of November to the middle of February, in months


def between(train, x, t):
    """The mean of each month and place, and a straight line in time between them."""
    out = np.zeros(len(t))
    month = np.floor(train.t * 12).astype(int)
    for at in np.unique(x):
        here = train.x == at
        found, which = np.unique(month[here], return_inverse=True)
        weight = 1 / (train.var[here] + 1)
        mean = np.bincount(which, weight * train.y[here]) / np.bincount(which, weight)
        when = np.bincount(which, weight * train.t[here]) / np.bincount(which, weight)
        out[x == at] = np.interp(t[x == at], when, mean)
    return out


def season(train, x, t):
    """The mean of the same place in the same month of the other years."""
    first, years = 2013, 13
    slot = lambda when: (
        np.floor(when).astype(int) - first,
        np.floor(when % 1 * 12).astype(int),
    )
    out, (year, month), (own, wanted) = np.zeros(len(t)), slot(train.t), slot(t)
    for at in np.unique(x):
        here, asked = train.x == at, x == at
        table = lambda weight: np.bincount(
            year[here] * 12 + month[here], weight, years * 12
        ).reshape(years, 12)
        total, count = table(train.y[here]), table(None)
        others = lambda part: (
            part.sum(0)[wanted[asked]] - part[own[asked], wanted[asked]]
        )
        out[asked] = others(total) / np.maximum(others(count), 1)
    return out


def every_way(settings, train, x, t):
    """Mean and variance at (x, t) for each method."""
    out = {"season": (season(train, x, t), None), "line": (between(train, x, t), None)}
    few = train.take(
        np.sort(
            np.random.default_rng(CONFIG["seed"]).choice(
                len(train.y), FEW, replace=False
            )
        )
    )
    # with so few readings, hardly two of them share their error
    few = few._replace(group=group_sizes(few.pair, few.place))
    out["few"] = exact(settings, few, x, t)[1:]
    for name, every in GRIDS.items():
        Z = grid(*every)
        L_B, m_w, _ = solve(summarise(settings, Z, train))
        parts = [
            predict(settings, Z, L_B, m_w, x[at], t[at])
            for at in np.array_split(np.arange(len(t)), len(t) // 5000 + 1)
        ]
        out[name] = tuple(np.concatenate(part) for part in zip(*parts, strict=True))
    return out


def one_window(job):
    span, settings = job
    train, test, false, _ = split(in_window(*span))
    inside = (test.t > span[0]) & (test.t < span[1])
    test, false = test.take(inside), false[inside]
    return test, every_way(settings, train, test.x, test.t), false


def a_tenth(settings):
    """How good is the map in the weeks that have other readings?"""
    train, test, false, _ = split(one_in_ten)
    return judged([(test, every_way(settings, train, test.x, test.t), false)], settings)


def part(test, ways, rows):
    """Only some of the readings, with what each method says there."""
    return test.take(rows), {
        name: tuple(None if v is None else v[rows] for v in both)
        for name, both in ways.items()
    }


def judged(results, settings):
    """The scores without the false matches, and with them."""
    test, ways, false = join(results)
    out = dict(
        N=int((~false).sum()), pairs=len(np.unique(test.pair)), false=int(false.sum())
    )
    for name, rows in (
        ("scores", ~false),
        ("with_false", np.ones(len(false), bool)),
        ("near", ~false & (test.x < 20)),
    ):
        some, theirs = part(test, ways, rows)
        out[name] = score(some, theirs, noise(settings, some))
    return out


def score(test, ways, own):
    """Typical error, with each pair of images counting by what it is worth, and the share inside two error bars."""
    weight = 1 / own
    out = {}
    for name, (mean, var) in ways.items():
        miss = test.y - mean
        inside = (
            None
            if var is None
            else float(
                np.average(
                    np.abs(miss) < 2 * np.sqrt(var + own / test.group), weights=weight
                )
            )
        )
        out[name] = dict(
            rms=float(np.sqrt(np.average(miss**2, weights=weight))), inside=inside
        )
    return out


def join(results):
    test = type(results[0][0])(
        *(
            np.concatenate(part)
            for part in zip(*(test for test, _, _ in results), strict=True)
        )
    )
    glue = lambda name, k: (
        None
        if results[0][1][name][k] is None
        else np.concatenate([ways[name][k] for _, ways, _ in results])
    )
    ways = {name: (glue(name, 0), glue(name, 1)) for name in results[0][1]}
    return test, ways, np.concatenate([false for _, _, false in results])


def polar_night(settings, data):
    """The radar in winter. What it reads differently from the others all year is taken out, place by place."""
    radar, _ = load(radar=True)
    radar = radar.take((radar.t > 2016.5) & (radar.t < 2022))
    radar = radar.take(
        np.random.default_rng(CONFIG["seed_polar_night"]).random(len(radar.y)) < 0.5
    )
    month = radar.t % 1 * 12
    dark = (month > WINTER[0] - 1) | (month < WINTER[1])
    ways, offset = every_way(settings, data, radar.x, radar.t), {}
    for name, (mean, var) in ways.items():
        shift = np.zeros(len(mean))
        for p in np.unique(radar.place):
            here = radar.place == p
            shift[here] = np.median((radar.y - mean)[here & ~dark])
        ways[name], offset[name] = (
            (mean + shift, var),
            float(np.median(shift[radar.x < 10])),
        )
    night = radar.take(dark)
    own = noise(settings, night)
    return dict(
        N=len(night.y),
        pairs=len(np.unique(night.pair)),
        offset=offset,
        scores=score(
            night,
            {
                n: (m[dark], None if v is None else v[dark])
                for n, (m, v) in ways.items()
            },
            own,
        ),
    )


if __name__ == "__main__":
    # the settings of the hidden weeks and of the hidden tenth have seen neither of them
    spans, blind = windows(), saved_settings("without_hidden")
    with ProcessPoolExecutor(4) as pool:
        night = pool.submit(polar_night, saved_settings(), load()[0])
        tenth = pool.submit(a_tenth, blind)
        results = list(pool.map(one_window, [(span, blind) for span in spans]))
        said = dict(
            days=HIDDEN,
            windows=judged(results, blind),
            tenth=tenth.result(),
            night=night.result(),
            by_window=[],
        )
    for span, result in zip(spans, results, strict=True):
        said["by_window"].append(dict(span=span, **judged([result], blind)))
    (HERE / "fits/hidden.json").write_text(json.dumps(said, indent=1))
    show = lambda rows: {
        k: (round(v["rms"], 2), v["inside"] and round(v["inside"], 3))
        for k, v in rows.items()
    }
    for name in ("windows", "tenth"):
        print(
            name,
            said[name]["N"],
            said[name]["false"],
            *(show(said[name][k]) for k in ("scores", "with_false", "near")),
            sep="\n",
        )
    print("night", said["night"]["offset"], show(said["night"]["scores"]))
