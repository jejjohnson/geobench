"""Tutorial 5.3: the return level from a rate and a tail, what each of them adds to its range, and what the first half of the record says of the second. Writes `fits/rate.json`."""

import json

import numpy as np
from peaks import (
    CONFIG as SHARED,
    ENDS,
    HERE,
    YEARS,
    line_of,
    posterior,
    rain,
    storms,
    weigh,
)
from pyrox_xtreme.primitives import gpd_icdf, gpd_return_level, gpd_survival

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def draws(grid, excess, years, rng, size):
    """Draws of the yearly rate and of the scale and the shape of the excess. The rate has a Jeffreys prior, and its posterior is a Gamma law."""
    pick = rng.choice(len(grid.cells["scale"]), size, p=weigh(grid, excess))
    rate = rng.gamma(len(excess) + 0.5, size=size) / years
    return rate, grid.cells["scale"][pick], grid.cells["shape"][pick]


def level(u, period, rate, scale, shape):
    """The storm that comes once in so many years on average, mm."""
    return u + np.asarray(gpd_return_level(period * rate, scale, shape))


def ends(values):
    return np.quantile(values, ENDS, axis=0).T.tolist()


def parts(u, periods, rate, scale, shape):
    """The level at every period, with everything unknown, and with the rate or the tail fixed at its middle."""
    t = np.asarray(periods, float)[None]
    r, s, x = (v[:, None] for v in (rate, scale, shape))
    middle = [float(np.median(v)) for v in (rate, scale, shape)]
    # with one part fixed at its middle, the other one moves alone
    return dict(
        both=ends(level(u, t, r, s, x)),
        rate=ends(level(u, t, r, *middle[1:])),
        tail=ends(level(u, t, middle[0], s, x)),
        middle=middle,
    )


def halves(days, u, grid, rng):
    """The first half of the record says how many storms the second half has above each level."""
    year = days.time.dt.year.values
    peaks, place = storms(days, u)
    late = year[place] >= CONFIG["half"]
    first = CONFIG["half"] - SHARED["years"][0]
    left = YEARS - first
    out = {}
    for name, known, years, ahead in (
        ("first", ~late, first, left),
        ("second", late, left, first),
    ):
        rate, scale, shape = draws(grid, peaks[known] - u, years, rng, CONFIG["draws"])
        rows = []
        for v in CONFIG["above"]:
            mean = rate * ahead * np.asarray(gpd_survival(max(v - u, 0), scale, shape))
            rows.append(
                dict(
                    level=v,
                    said=ends(rng.poisson(mean)),
                    seen=int((peaks[~known] > v).sum()),
                )
            )
        out[name] = dict(
            years=[years, ahead],
            many=int(known.sum()),
            rate=ends(rate),
            scale=ends(scale),
            shape=ends(shape),
            level=ends(level(u, SHARED["period"], rate, scale, shape)),
            rows=rows,
        )
    return out


def made(first):
    """How often each range holds the truth, on records from one known law."""
    asked = CONFIG["made"]
    grid = posterior(dict(prior=CONFIG["prior"], grid=asked["grid"]))
    t = np.array(asked["periods"], float)
    true = level(0.0, t, asked["rate"], asked["scale"], asked["shape"])
    held = []
    for k in range(first, first + asked["batch"]):
        rng = np.random.default_rng([CONFIG["seed"], 1, k])
        many = rng.poisson(asked["rate"] * YEARS)
        e = gpd_icdf(rng.uniform(size=many), asked["scale"], asked["shape"])
        found = parts(0.0, t, *draws(grid, np.asarray(e), YEARS, rng, asked["draws"]))
        held.append(
            [
                [
                    low <= z <= high
                    for (_, low, high), z in zip(found[w], true, strict=True)
                ]
                for w in ("both", "rate", "tail")
            ]
        )
    return dict(held=held)


if __name__ == "__main__":
    days, rng, grid = rain(), np.random.default_rng(CONFIG["seed"]), posterior(CONFIG)
    u = line_of(days)
    peaks, place = storms(days, u)
    year = days.time.dt.year.values
    law = draws(grid, peaks - u, YEARS, rng, CONFIG["draws"])
    rate, scale, shape = law
    seen = float((~np.isnan(days.values)).sum() / days.size)
    counts = np.bincount(year[place] - SHARED["years"][0], minlength=YEARS)
    jobs = [(k,) for k in range(0, CONFIG["made"]["records"], CONFIG["made"]["batch"])]
    done = run_jobs(made, jobs, cores=CONFIG["cores"])
    held = np.concatenate([r["held"] for r in done])
    low, high, many = CONFIG["periods"]
    periods = np.geomspace(low, high, many)
    out = dict(
        line=u,
        years=YEARS,
        half=CONFIG["half"],
        rate=ends(rate),
        scale=ends(scale),
        shape=ends(shape),
        measured=seen,
        counts=dict(
            mean=float(counts.mean()),
            var=float(counts.var(ddof=1)),
            none=int((counts == 0).sum()),
            most=int(counts.max()),
            all=counts.tolist(),
        ),
        together=[float(np.corrcoef(rate, scale)[0, 1])],
        periods=periods.tolist(),
        curve=parts(u, periods, *law),
        asked=CONFIG["asked"],
        table=parts(u, CONFIG["asked"], *law),
        # what you get when the library's period, which counts storms, is given years
        trap=float(
            level(
                u, SHARED["period"], 1.0, *(float(np.median(v)) for v in (scale, shape))
            )
        ),
        # how long you wait for a storm like that of 1956
        rare=dict(
            level=CONFIG["rare"],
            periods=ends(
                1 / (rate * np.asarray(gpd_survival(CONFIG["rare"] - u, scale, shape)))
            ),
        ),
        kept=dict(
            rate=rate[: CONFIG["kept"]].tolist(),
            scale=scale[: CONFIG["kept"]].tolist(),
            shape=shape[: CONFIG["kept"]].tolist(),
        ),
        halves=halves(days, u, grid, rng),
        made=dict(
            periods=CONFIG["made"]["periods"],
            held={
                w: held[:, i].mean(0).tolist()
                for i, w in enumerate(("both", "rate", "tail"))
            },
        ),
    )
    (HERE / "fits/rate.json").write_text(json.dumps(out, indent=1))
    show = {k: v for k, v in out.items() if k not in ("periods", "curve", "kept")}
    for k, v in show.items():
        print(k, v if not isinstance(v, dict) else json.dumps(v))
