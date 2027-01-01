"""Tutorial 26.4: how long until the next leak, the chance in a shift, and what a quiet
spell means, at one source and over the whole basin."""

import json

import jax
import numpy as np
from counts import TAILS, save, well
from fit_rate import HOURS
from looks import all_looks
from plant import HERE
from plumax.population import expected_wait_time, occurrence_probability
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta, gamma

from geobench.tutorials.settings import read_settings


jax.config.update("jax_enable_x64", True)
CONFIG = read_settings(__file__)
EDGES = np.linspace(0, 1, CONFIG["own"] + 1)
OWN = (EDGES[:-1] + EDGES[1:]) / 2  # the chances that a source can have


def one_source(source):
    """Waits at the source of 26.3, if its rate were known, and as well as we know it."""
    fit = source["used"]
    shape, scale, rate = (fit[k] for k in ("shape", "scale", "rate"))
    last, points = CONFIG["waits"]
    hours = np.linspace(0, last, int(points))
    days, shift = hours / HOURS, CONFIG["shift"] / HOURS
    # the mean of exp(−λ t) over the gamma law of λ
    unsure = lambda t: (scale / (scale + t)) ** shape
    return dict(
        rate=rate,
        range=fit["range"],
        hours=hours,
        known=np.exp(-rate * days),
        unsure=unsure(days),
        band=np.exp(-gamma.ppf(TAILS[:, None], shape, scale=1 / scale) * days),
        wait=dict(
            known=HOURS * float(expected_wait_time("constant", 0.0, lambda_0=rate)),
            unsure=HOURS * scale / (shape - 1),
            ends=[HOURS / r for r in fit["range"][::-1]],
            middle=dict(
                known=HOURS * np.log(2) / rate,
                unsure=HOURS * scale * (2 ** (1 / shape) - 1),
            ),
        ),
        shift=dict(
            hours=CONFIG["shift"],
            known=float(occurrence_probability("constant", 0.0, shift, lambda_0=rate)),
            unsure=1 - unsure(shift),
            ends=[
                float(occurrence_probability("constant", 0.0, shift, lambda_0=r))
                for r in fit["range"]
            ],
        ),
        # if a leak can only begin when none is on, it has to fit into the pauses
        pauses=dict(
            on=source["on"],
            wait=HOURS * (1 - source["on"]) / rate,
            shift=1 - np.exp(-rate / (1 - source["on"]) * shift),
        ),
        # the same plumes, if a leak lasts longer or shorter than we think
        spells=[
            dict(
                spell=r["spell"],
                wait=HOURS * r["scale"] / (r["shape"] - 1),
                shift=1 - (r["scale"] / (r["scale"] + shift)) ** r["shape"],
            )
            for r in source["rates"]
        ],
        # after a quiet stretch of so many hours: the chance that the next shift sees a leak
        after=1 - unsure(days + shift) / unsure(days),
    )


def histories(table):
    """For each source the days with looks after the first one that saw it, and if they saw
    it again: a list of arrays, and where the sources are."""
    seen, east = [], []
    for _, g in table.groupby("source"):
        days = g.groupby(np.floor(g.days)).seen.any().to_numpy(bool)
        after = days[days.argmax() + 1 :]
        if len(after):
            seen.append(after)
            east.append(g.east.iloc[0])
    return seen, np.array(east)


def forecasts(p, seen):
    """The chance that each day sees the source, from the days before it. A source has a
    chance of its own that never changes, and between two days it may end for good. One
    array a source."""
    # the law of the chances, on a grid
    law = np.diff(beta.cdf(EDGES, *np.exp(p[:2])))
    ends = expit(p[2]) if len(p) == 3 else 0.0
    out = []
    for days in seen:
        on, over, now = law / law.sum(), 0.0, []
        for s in days:
            over, on = over + ends * on.sum(), (1 - ends) * on
            hit = on @ OWN
            now.append(hit / (on.sum() + over))
            # what is left of each belief after this day
            on, over = (on * OWN, 0.0) if s else (on * (1 - OWN), over)
        out.append(np.array(now))
    return out


def remembers(p, seen):
    """The same for sources that are all alike, but whose leaks last: from one day to the
    next a leak stays, or a new one begins, and a day with a leak may still miss it."""
    stays, begins, sees = expit(p)
    out = []
    for days in seen:
        on, now = 1.0, []
        for s in days:
            on = on * stays + (1 - on) * begins
            hit = on * sees
            now.append(hit)
            on = 1.0 if s else on * (1 - sees) / (1 - hit)
        out.append(np.array(now))
    return out


def log_score(chances, seen):
    """The log of the chance that each source's days were given."""
    return np.array(
        [
            (np.log(np.where(s, c, 1 - c))).sum()
            for c, s in zip(chances, seen, strict=True)
        ]
    )


def fitted(seen, name):
    """The best numbers of a model."""
    model, start = MODELS[name], CONFIG["start"][name]
    best = minimize(
        lambda p: -log_score(model(p, seen), seen).sum(),
        start,
        method="Nelder-Mead",
        options=CONFIG["stop"],
    )
    assert best.success, best.message
    return best.x


MODELS = dict(own=forecasts, ends=forecasts, memory=remembers)


def basin(seen, east, one, rng):
    """How the chance falls with every empty day, against one chance for all. Each strip of
    the basin is forecast by the others."""
    edges = np.quantile(east, np.linspace(0, 1, CONFIG["parts"] + 1)[1:-1])
    part = np.searchsorted(edges, east)
    guess = {k: [None] * len(seen) for k in ("same", *MODELS)}
    for k in range(CONFIG["parts"]):
        here = np.flatnonzero(part == k)
        rest = [seen[i] for i in np.flatnonzero(part != k)]
        mine, mean = [seen[i] for i in here], np.concatenate(rest).mean()
        made = dict(
            same=[np.full(len(s), mean) for s in mine],
            **{name: of(fitted(rest, name), mine) for name, of in MODELS.items()},
        )
        for name, chances in made.items():
            for i, c in zip(here, chances, strict=True):
                guess[name][i] = c
    score = {k: log_score(c, seen) for k, c in guess.items()}
    drawn = rng.integers(len(seen), size=(CONFIG["draws"], len(seen)))
    # the empty days in a row before each day
    empty = []
    for days in seen:
        m = 0
        for s in days:
            empty.append(m)
            m = 0 if s else m + 1
    empty, flat = np.array(empty), np.concatenate(seen)
    given = {k: np.concatenate(c) for k, c in guess.items()}
    best = {name: fitted(seen, name) for name in MODELS}
    two, three = best["own"], best["ends"]
    # the source of 26.3: the chance that it is seen on the day after its last look
    next_day = [np.append(one, True)]
    return dict(
        sources=len(seen),
        days=len(flat),
        same=flat.mean(),
        empty=[
            dict(
                empty=k,
                days=(empty == k).sum(),
                seen=flat[empty == k].sum(),
                share=flat[empty == k].mean(),
                **{name: c[empty == k].mean() for name, c in given.items()},
            )
            for k in range(CONFIG["most_empty"] + 1)
            if (empty == k).any()
        ],
        beta=np.exp(two),
        part_over=expit(three[2]),
        nats={k: s.sum() for k, s in score.items()},
        gain={
            k: np.quantile((score[k] - score["same"])[drawn].sum(1), TAILS)
            for k in MODELS
        },
        memory=expit(best["memory"]),
        one=dict(
            days=len(one),
            seen=one.sum(),
            empty=len(one) - 1 - np.flatnonzero(one).max(initial=-1),
            **{name: of(best[name], next_day)[0][-1] for name, of in MODELS.items()},
        ),
        more=np.quantile((score["ends"] - score["own"])[drawn].sum(1), TAILS),
    )


def quiet_at(record):
    """Quiet stretches at the well while it leaked, and what we'd expect if each look missed
    it on its own."""
    here = record["leaking"] & record["usable"]
    hit = record["hit"][here]
    marks = np.flatnonzero(np.r_[True, hit, True])
    gaps = np.diff(marks) - 1
    miss, n = 1 - hit.mean(), len(hit)
    each = np.arange(1, CONFIG["quiet"] + 1)
    return dict(
        looks=n,
        empty=each,
        runs=[(gaps >= k).sum() for k in each],
        # stretches of at least k empty looks that begin after a hit, or with the record
        expected=[miss**k * (1 + (n - k) * (1 - miss)) for k in each],
        chance=miss**each,
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    source = json.loads((HERE / "fits/rate.json").read_text())["source"]
    table = all_looks()
    (one,), _ = histories(table[table.source == source["name"]])
    save(
        "wait",
        dict(
            source=one_source(source),
            basin=basin(*histories(table), one, rng),
            well=quiet_at(well()),
        ),
    )
