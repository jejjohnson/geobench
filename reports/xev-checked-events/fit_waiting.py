"""Tutorial 18.3: the mean wait until the next storm in València from every date, against the waits of the record. Writes `fits/waiting.json`.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:fit_waiting
"""

import json

import jax.numpy as jnp
import numpy as np
from season import (
    CONFIG as SEASON,
    HERE as SEASON_HERE,
    YEARS,
    fit_waves,
    phase_of,
    storms,
)
from waiting import (
    DAYS,
    EDGES,
    HERE,
    clock,
    make,
    mean_wait,
    place_of,
    rate_of,
    real_waits,
    wait_quantile,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIRST = SEASON["years"][0]
SHARES = (0.05, 0.25, 0.5, 0.75, 0.9, 0.95)
FIRSTS = np.array([phase_of(f"{m:02d}-01") for m in range(1, 13)])


def range_of(values):
    return np.quantile(values, [0.5, 0.05, 0.95], axis=0).tolist()


def refitted(times, years):
    """The most likely coefficients of the seasonal rate."""
    phase = jnp.asarray(times % 1)
    beta, _ = fit_waves(
        phase, jnp.ones(len(phase), bool), float(years), SEASON["waves"]
    )
    return np.asarray(beta)


def fitted_many(records, years):
    """The same for many made records, filled up to one length."""
    room = max(len(r) for r in records)
    phase = np.array([np.pad(r % 1, (0, room - len(r))) for r in records])
    mask = np.array([np.arange(room) < len(r) for r in records])
    return np.array(
        [
            fit_waves(jnp.asarray(p), jnp.asarray(m), float(years), SEASON["waves"])[0]
            for p, m in zip(phase, mask, strict=True)
        ]
    )


def by_date(times, years, every):
    """The mean of the real waits from some dates of the year, days."""
    return np.array(
        [real_waits(times, s, years).mean() * DAYS for s in EDGES[:-1:every]]
    )


def crps(rate, start, real):
    """The CRPS of the law of the wait, in days, for each real wait: the integral of the squared distance between the law and the step at the wait."""
    now, step = clock(rate), DAYS * EDGES[1]
    ahead = np.arange(CONFIG["years_ahead"] * (len(EDGES) - 1)) * EDGES[1]
    place, whole = start % 1 + ahead, now[-1]
    turns = np.floor(place)
    gone = turns * whole + np.interp(place - turns, EDGES, now)
    came = -np.expm1(-(gone - np.interp(start, EDGES, now)))
    return np.array([((came - (ahead >= w)) ** 2).sum() * step for w in real])


def gained(better, rng):
    """The mean gain over the asked months and years, days, and its range when the years are drawn again."""
    years = better.mean(0)
    picks = rng.integers(len(years), size=(CONFIG["redrawn"], len(years)))
    return [
        float(years.mean()),
        *np.quantile(years[picks].mean(1), [0.05, 0.95]).tolist(),
    ]


def scored(times, rng):
    """Fitted to the first years, and asked at the first of each month of the later ones: how far the law of the wait is from the wait that came."""
    split = CONFIG["split"] - FIRST
    early, late = times[times < split], times[times >= split] - split
    flat = np.full(len(EDGES) - 1, len(early) / split)
    rates = dict(season=rate_of(refitted(early, split)), constant=flat)
    out, each = {k: [] for k in rates}, {k: [] for k in rates}
    for start in FIRSTS:
        real = real_waits(late, start, YEARS - split)
        for k, rate in rates.items():
            each[k].append(crps(rate, start, real))
            out[k].append(float(each[k][-1].mean()))
    # a row for each month, a column for each year
    fewest = min(len(v) for v in each["season"])
    better = np.array(
        [
            c[:fewest] - s[:fewest]
            for s, c in zip(each["season"], each["constant"], strict=True)
        ]
    )
    asked = [real_waits(late, s, YEARS - split) * DAYS for s in FIRSTS]
    said = {
        k: (mean_wait(r)[place_of(FIRSTS)] * DAYS).tolist() for k, r in rates.items()
    }
    return dict(
        asked=int(sum(len(a) for a in asked)),
        crps=out,
        # how much less with the season, all months, and with whole years drawn again
        gain={
            name: gained(better[list(months)], rng)
            for name, months in dict(all=range(12), **CONFIG["parts"]).items()
        },
        mean={k: float(np.mean(v)) for k, v in out.items()},
        said=said,
        came=[float(a.mean()) for a in asked],
    )


def rarer(rate, table):
    """The mean wait for storms that are rarer, if they have the same season."""
    out = {}
    for heavy in CONFIG["heavier"]:
        n = int((table.rain >= heavy).sum())
        wait = mean_wait(rate * n / len(table)) * DAYS
        out[str(heavy)] = dict(
            storms=n,
            usual=DAYS * YEARS / n,
            longest=[float(wait.max()), float(EDGES[wait.argmax()] * DAYS)],
            shortest=[float(wait.min()), float(EDGES[wait.argmin()] * DAYS)],
        )
    return out


if __name__ == "__main__":
    table = storms()
    times = (table.year - FIRST + table.phase).to_numpy()
    rng = np.random.default_rng(CONFIG["seed"])
    beta = np.array(json.loads((SEASON_HERE / "fits/fit.json").read_text())["beta"])
    rate = rate_of(beta)
    wait = mean_wait(rate) * DAYS
    draws = np.load(SEASON_HERE / "fits/draws.npz")["all"][:: CONFIG["thin"]]
    many = mean_wait(rate_of(draws)) * DAYS
    usual = DAYS / rate.mean()
    every = CONFIG["every"]
    # made records, each with its own fit: how far the mean of the real waits may be from the wait of the fit
    records = [make(rate, YEARS, rng) for _ in range(CONFIG["copies"])]
    fits = mean_wait(rate_of(fitted_many(records, YEARS))) * DAYS
    off = np.array([by_date(r, YEARS, every) for r in records]) - fits[:, ::every]
    real = by_date(times, YEARS, every)
    ours = real - wait[::every]
    size = np.abs(off / off.std(0)).max(1)
    gaps = np.diff(times) * DAYS
    made_gaps = [np.diff(r) * DAYS for r in records]
    regular = lambda g: float(g.std() / g.mean())
    months = place_of(FIRSTS)
    autumn = phase_of(CONFIG["long_from"])
    long = lambda t: int((real_waits(t, autumn, YEARS) > 1).sum())
    empty = lambda t: int(YEARS - len(np.unique(t[(t % 1 >= phase_of("09-01"))] // 1)))
    out = dict(
        storms=len(table),
        usual=usual,
        wait=wait[::every].tolist(),
        band=range_of(many[:, ::every]),
        longest=[float(wait.max()), float(EDGES[wait.argmax()] * DAYS)],
        shortest=[float(wait.min()), float(EDGES[wait.argmin()] * DAYS)],
        extremes=dict(
            longest=range_of(many.max(1)),
            longest_day=range_of(many.argmax(1) * DAYS / many.shape[1]),
            shortest=range_of(many.min(1)),
            shortest_day=range_of(many.argmin(1) * DAYS / many.shape[1]),
        ),
        peak=float(EDGES[rate.argmax()] * DAYS),
        # averaged over the dates, and over the storms themselves
        over_time=float(wait.mean()),
        over_storms=float((wait * rate).sum() / rate.sum()),
        months=dict(
            wait=wait[months].tolist(),
            band=range_of(many[:, months]),
            quantiles=[
                (wait_quantile(rate, q)[months] * DAYS).tolist() for q in SHARES
            ],
            real=[float(real_waits(times, s, YEARS).mean() * DAYS) for s in FIRSTS],
            real_median=[
                float(np.median(real_waits(times, s, YEARS)) * DAYS) for s in FIRSTS
            ],
        ),
        real=real.tolist(),
        off=np.quantile(off, [0.05, 0.95], axis=0).tolist(),
        worst=dict(
            ours=float(np.abs(ours / off.std(0)).max()),
            chance=float((size >= np.abs(ours / off.std(0)).max()).mean()),
            day=float(EDGES[::every][np.abs(ours / off.std(0)).argmax()] * DAYS),
        ),
        # the mean over all dates, and how often made records are as low
        lower=dict(
            ours=float(ours.mean()),
            below=int((ours < 0).sum()),
            chance=float((off.mean(1) <= ours.mean()).mean()),
        ),
        # waits of more than a year from one date
        long=dict(
            said=float(np.exp(-rate.mean())),
            real=long(times),
            made=range_of([long(r) for r in records]),
            chance=float(np.mean([long(r) <= long(times) for r in records])),
        ),
        gaps=dict(
            mean=float(gaps.mean()),
            spread=regular(gaps),
            made=range_of([regular(g) for g in made_gaps]),
            chance=float(np.mean([regular(g) <= regular(gaps) for g in made_gaps])),
            real_over_time=float(np.mean(real)),
        ),
        # autumns, from 1 September on, without a storm
        empty=dict(real=empty(times), made=range_of([empty(r) for r in records])),
        scored=scored(times, rng),
        rarer=rarer(rate, table),
        beta=beta.tolist(),
    )
    (HERE / "fits/waiting.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("wait", "band", "real", "off")})
