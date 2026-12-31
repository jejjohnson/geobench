"""Tutorial 24.5: forecasts of the next seven days in Central Italy, made some hours after a strong quake with numbers from older sequences, with a fit, and with both. Writes `fits/aftershocks.json`."""

import numpy as np
from aftershocks import (
    AHEAD,
    CONFIG as SHARED,
    SHOCKS,
    SMALLEST,
    all_quakes,
    births,
    borrowed,
    days_since,
    edge,
    filled,
    fitted,
    futures,
    moments,
    numbers,
    posterior,
    prior,
    published,
    published_births,
    quakes_after,
    rates,
    richer,
    score,
    share_seen,
    what_came,
)
from cases import HERE, save, three

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def told(draws, past, day, seed, many, ends=True):
    """The quakes that a forecast expects in the next seven days, and the chance of a strong one."""
    rng = np.random.default_rng([CONFIG["seed"], seed])
    count, largest = futures(draws, past, day, day + AHEAD, many, rng, ends)
    return dict(
        range=np.quantile(count, SHARED["range"], method="nearest").tolist(),
        ran_away=float((count >= SHARED["most_counted"]).mean()),
        strong=[float((largest >= m - SMALLEST).mean()) for m in SHARED["strong"]],
    )


def shown(draws, ends=True):
    """The range of each number of the model, and of n."""
    q = np.asarray(draws).T
    v = numbers(q, np, ends)
    return {k: three(n) for k, n in v._asdict().items()} | dict(n=three(v.children * richer(v.by_size, v.beta, np)))


def moment(day, seed, belief, year, ways, many=CONFIG["futures"]):
    """One forecast, made in each way."""
    record = all_quakes()
    past, data = record.before(day), filled(record, day)
    out = dict(day=float(day), read=len(past.time)) | what_came(record, day)
    rng = np.random.default_rng([CONFIG["seed"], seed, 1])
    for way in ways:
        worth = None
        if way == "borrowed":
            draws = rng.multivariate_normal(*belief, many)
        elif way == "year":
            draws = year
        else:
            draws, worth = fitted(way, belief, data, (CONFIG["seed"], seed))
        ends = way not in SHARED["ways"]["endless"]
        out[way] = told(draws, past, day, seed, many, ends) | dict(worth=worth)
        if way in SHARED["ways"]["fitted"]:
            out[way]["numbers"] = shown(draws, ends)
    return out


def missing(draws, record, start):
    """The quakes that are expected and those that are seen in the first hours, with the numbers of the fit."""
    end = start + CONFIG["missing"][-1] / 24
    past = record.before(end)
    data = filled(record, end)
    v = numbers(np.median(draws, 0), np)
    _, between = rates(v, data)
    middle = (data.time[1:] + data.time[:-1]) / 2
    m = np.asarray(edge(v, data, middle))
    share = np.asarray(share_seen(v, m))
    hours = (middle - start) * 24
    steps = CONFIG["missing"]
    rows = []
    for a, b in zip(steps[:-1], steps[1:], strict=True):
        now = (hours > a) & (hours <= b)
        when = (past.time - start) * 24
        rows.append(
            dict(
                hours=[a, b],
                expected=float(np.asarray(between)[:-1][now].sum()),
                expected_seen=float((np.asarray(between)[:-1] * share)[now].sum()),
                seen=int(((when > a) & (when <= b)).sum()),
            )
        )
    return rows


def larger_one(rng):
    """The published law: the chance of a quake of a size in the next seven days, some time after a shock, and until Norcia."""
    says, p4 = CONFIG["published"], published(SHARED["borrow"]["draws"], rng)
    low, high, many = says["days"]
    days = np.geomspace(low, high, many)
    chance = lambda m, start, end: float(
        -np.expm1(-quakes_after(p4, says["shock"] - m, start, end)).mean()
    )
    late = SHOCKS["Norcia"] - SHOCKS["Amatrice"]
    return dict(
        days=days.tolist(),
        above=says["above"],
        chance=[[chance(m, d, d + AHEAD) for d in days] for m in says["above"]],
        until_norcia=[chance(m, low, late) for m in says["above"]],
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    middle, spread, kept = borrowed(rng)
    belief, record = (middle, spread), all_quakes()
    year, _ = posterior(prior("vague"), filled(record, CONFIG["year"]), (CONFIG["seed"], 2001))
    starts = [(name, h, SHOCKS[name] + h / 24) for name, h in moments()]
    ways = ("borrowed", *SHARED["ways"]["fitted"], "year")
    first, last = (int(days_since(d)) for d in CONFIG["daily"])
    tasks = [(day, i, belief, year, ways) for i, (_, _, day) in enumerate(starts)]
    tasks += [(float(d), 1000 + d, belief, year, ("both",), CONFIG["daily_futures"]) for d in range(first, last)]
    found = run_jobs(moment, tasks, **CONFIG["jobs"])
    rows = [dict(shock=n, hours=h) | r for (n, h, _), r in zip(starts, found, strict=False)]
    begin = SHOCKS["Amatrice"]
    ten, _ = posterior(belief, filled(record, begin + CONFIG["missing"][-1] / 24), (CONFIG["seed"], 2002))
    from_prior = rng.multivariate_normal(*belief, CONFIG["futures"])
    spans = lambda logs: [three(np.exp(v)) for v in logs.T]
    out = dict(
        prior=dict(
            numbers=shown(from_prior),
            kept=kept,
            families=spans(births(from_prior)),
            published=spans(published_births(SHARED["borrow"]["draws"], rng)),
        ),
        year=shown(year),
        larger=larger_one(rng),
        moments=rows,
        score={w: score(rows, w) for w in ways},
        without_visso={w: score([r for r in rows if r["shock"] != "Visso"], w) for w in ways},
        each={s: {w: score([r for r in rows if r["shock"] == s], w) for w in ways} for s in SHOCKS},
        daily=found[len(starts) :],
        missing=missing(ten, record, begin),
    )
    save("aftershocks", **out)
    np.savez_compressed(
        HERE / "fits/aftershocks.npz", time=record.time, size=(record.size + SMALLEST).astype("f4")
    )
