"""A rate that is off or on: regimes behind the wet days of València, their scores on hidden years, what each story says after so many dry days, and whether a fit finds the numbers of made records. Writes `fits/regimes.json`.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:fit_regimes
"""

import json
from itertools import pairwise

import hidden
import jax.numpy as jnp
import numpy as np
from hidden import FITS, HERE
from rain import closeness, design, fit, lows, season, split, triple
from regimes import (
    data,
    forward,
    made,
    numbers_of,
    peak,
    posterior,
    switched_on,
)
from scipy.special import logsumexp

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CURVE = hidden.CONFIG
DRIVERS = HERE.parent / "xev-valencia-rain-drivers"
NEAR = read_settings(DRIVERS / "fit.py")["near"]
FIRST = tuple(CONFIG["kinds"][0])


def plain(states, q, waves):
    """The numbers that a reader wants: the rates a day, the days in each state over the year, and the share of the time that it's on."""
    rates, beta, moves = numbers_of(states, q)
    lift = np.exp(waves @ beta)
    rise, fall = float(moves[0, 1]), float(moves[1, 0])
    # the switch is much faster than the season, so each day has the shares of its own rates
    share = rise * lift / (rise * lift + fall)
    still = 1 - share
    return dict(
        off=float(rates[0]),
        on=float(rates[1]),
        stay_on=1 / fall,
        # the time off over the number of times that it goes on
        stay_off=float(still.sum() / (still * rise * lift).sum()),
        share=float(share.mean()),
        # spells that are over before anything happens
        empty=fall / (fall + float(rates[1])),
    )


def top_of(states, where):
    """The most likely numbers of one kind on the seen years."""
    waves, day, wet, there, late = data()
    return dict(peak=peak(states, where, waves, day, wet, there & ~late)[0])


def judged(seed, top):
    """The numbers that a fit finds in a record made with the ones of the real record."""
    waves, day, _, there, _ = data()
    states, where = FIRST
    rng = np.random.default_rng([CONFIG["seed"], seed])
    new = made(numbers_of(states, top), where, waves, day, rng).astype(float)
    found, _ = peak(states, where, waves, day, new, there)
    return plain(states, found, waves)


if __name__ == "__main__":
    waves, day, wet, there, late = data()
    rain = hidden.record()[0]
    seen, unseen = there & ~late, there & late
    done = dict(
        zip(
            (True, False),
            run_jobs(posterior, [(*FIRST, True), (*FIRST, False)], cores=2),
            strict=True,
        )
    )
    before = json.loads((DRIVERS / "fits/fit.json").read_text())["models"]
    still = before["constant"]["hidden"]

    def told(q, states, where):
        """The log of the chance of the hidden years, given the days before each day."""
        found = forward(numbers_of(states, q), where, waves, day, wet, there)[0]
        return float(found[unseen].sum())

    each = [told(q, *FIRST) for q in done[True]["draws"][: CONFIG["scored"]]]
    score = float(logsumexp(each) - np.log(len(each))) - still
    # every kind at its most likely numbers: with three states the posterior has several peaks, too far apart for the weighted draws
    scores = {}
    tops = run_jobs(top_of, [tuple(k) for k in CONFIG["kinds"]], cores=CONFIG["cores"])
    for (states, where), top in zip(CONFIG["kinds"], tops, strict=True):
        scores[f"{states} {where}"] = told(top["peak"], states, where) - still
    print(score, scores, {k: round(v["worth"]) for k, v in done.items()}, flush=True)

    # the numbers of the first kind, from the whole record
    states, where = FIRST
    draws = done[False]["draws"]
    each = [plain(states, q, waves) for q in draws]
    numbers = {k: triple([one[k] for one in each]) for k in each[0]}
    print(numbers, flush=True)

    # what each story says for tomorrow, by the days since the last wet one
    q = np.median(done[True]["draws"], 0)
    said = dict(
        regimes=forward(numbers_of(states, q), where, waves, day, wet, there)[1]
    )
    x = design("season", rain.index)
    for name, children in (("season", False), ("hawkes", True)):
        found = fit("season", x, wet, seen, children)
        said[name] = -np.expm1(-sum(split(found, x, wet)))
    top = hidden.peak(season(rain.index), wet, seen, CURVE["fit_cells"])
    said["cox"] = hidden.day_by_day(
        *hidden.unpacked(jnp.asarray(top)), season(rain.index), wet, there
    )[1]
    last = np.where(wet > 0, np.arange(len(wet)), -1)
    last = np.maximum.accumulate(last)
    since = np.append(0, np.arange(1, len(wet)) - last[:-1])
    groups = []
    for a, b in CONFIG["dry"]:
        inside = unseen & (since >= a) & (since <= b)
        came = wet[inside]
        groups.append(
            dict(
                days=int(inside.sum()),
                came=float(came.mean()),
                error=float(came.std() / np.sqrt(inside.sum())),
                **{k: float(np.asarray(v)[inside].mean()) for k, v in said.items()},
            )
        )
        print(a, b, {k: round(v, 3) for k, v in groups[-1].items()}, flush=True)

    # the regime of each day, given all days
    some = draws[np.linspace(0, len(draws) - 1, CONFIG["paths"]).astype(int)]
    on = np.array(
        [
            switched_on(numbers_of(states, q), where, waves, day, wet, there)
            for q in some
        ]
    )
    middle = on.mean(0)

    # the lows, which this model has never seen either, on dry days
    place = json.loads((DRIVERS / "fits/fit.json").read_text())["place"]
    near = closeness(lows(), rain.index, place["lat"], place["lon"], place["width"])
    dry = there & (wet == 0)
    cuts = [0, *np.quantile(middle[dry], CONFIG["groups"]), np.inf]
    dry_days = [
        dict(
            low=float((near > NEAR)[dry & (middle >= a) & (middle < b)].mean()),
            on=float(middle[dry & (middle >= a) & (middle < b)].mean()),
        )
        for a, b in pairwise(cuts)
    ]
    print(dry_days, flush=True)

    # does a fit find its own numbers?
    top = done[False]["peak"]
    rows = run_jobs(
        judged, [(k, top) for k in range(CONFIG["records"])], cores=CONFIG["cores"]
    )
    truth = plain(states, top, waves)
    found = {k: triple([row[k] for row in rows]) for k in truth}
    print(truth, found, flush=True)

    (FITS / "regimes.json").write_text(
        json.dumps(
            dict(
                score=score,
                scores=scores,
                worth={str(k): v["worth"] for k, v in done.items()},
                numbers=numbers,
                groups=groups,
                dry=CONFIG["dry"],
                on=middle.tolist(),
                low=dry_days,
                truth=truth,
                found=found,
            )
        )
    )
