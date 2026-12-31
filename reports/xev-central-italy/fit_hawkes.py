"""Tutorial 16.1: three models fitted to the first two months and scored on the ten months after, what the Hawkes process says about each hour, and its made years. Writes `fits/hawkes.json`."""

import json

import jax.numpy as jnp
import numpy as np
from quakes import (
    CONFIG as KEPT,
    DAYS,
    HERE,
    KERNELS,
    SEEN,
    best,
    counted,
    expected_until,
    log_likelihood,
    make,
    quakes,
    rate_at,
    table_of_quakes,
    triple,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
MODELS = ("constant", "yesterday", "exponential")
MIDNIGHTS = np.arange(KEPT["days"] + 1.0)


def look(counts):
    """The busiest day, the share of days without a quake, and the variance of the days over their mean."""
    counts = np.atleast_2d(counts)
    return dict(
        total=counts.sum(1),
        most=counts.max(1),
        quiet=(counts == 0).mean(1),
        spread=counts.var(1, ddof=1) / counts.mean(1),
    )


def chance_soon(kernel, p, start, times):
    """The chance of a quake in the next hours, from the quakes before the start: 1 − exp(−∫λ), with no new quake in between."""
    step = CONFIG["ahead"] / 24
    expected = p[0] * step
    if (law := KERNELS[kernel]) is not None:
        gap = start - times[times < start]
        come = law.before(gap + step, p[2:], np) - law.before(gap, p[2:], np)
        expected += p[1] * come.sum()
    return -np.expm1(-expected)


def each_hour(kernel, p, times):
    """What the model says at the start of each hidden block of hours, and whether a quake came."""
    step = CONFIG["ahead"] / 24
    starts = np.arange(round((DAYS - SEEN) / step)) * step + SEEN
    chance = np.array([chance_soon(kernel, p, start, times) for start in starts])
    happened = np.histogram(times, np.append(starts, starts[-1] + step))[0] > 0
    return chance, happened


def in_groups(chance, happened):
    """Hours that got about the same chance: how many, the mean chance, and how often a quake came."""
    place = np.digitize(chance, CONFIG["groups"][1:-1])
    return [
        dict(
            hours=int((place == g).sum()),
            said=float(chance[place == g].mean()),
            came=float(happened[place == g].mean()),
        )
        for g in np.unique(place)
    ]


def busy_weeks(rng):
    """The share of weeks with many events, for a Hawkes process and for a Poisson process with the same mean."""
    w = CONFIG["weeks"]
    p = [w["mean"] * (1 - w["children"]), w["children"], w["delay"]]
    _, time = make("exponential", p, 0.0, float(w["weeks"]), 1, rng)
    n = np.histogram(time, np.arange(w["weeks"] + 1))[0]
    poisson = rng.poisson(w["mean"], w["weeks"])
    return dict(
        mean=float(n.mean()),
        hawkes=float((n >= w["many"]).mean()),
        poisson=float((poisson >= w["many"]).mean()),
    )


def before_the_large(p, times):
    """Just before each large quake: the chance of any quake in the next hours. And how many came in the day after it."""
    table = table_of_quakes()
    large = table[table.mw >= CONFIG["large"]]
    # of a quake that was counted twice only one time was kept, and here the larger size
    kept = large.day.map(lambda day: times[times <= day + 1e-9].max())
    large = (
        large.assign(kept=kept).sort_values("mw").drop_duplicates("kept", keep="last")
    )
    large, days = large.sort_values("kept"), np.sort(large.kept)
    return [
        dict(
            time=str(time)[:16],
            size=float(size),
            chance=float(chance_soon("exponential", p, day, times)),
            after=int(((times > day) & (times <= day + 1)).sum()),
        )
        for time, size, day in zip(large.time, large.mw, days, strict=True)
    ]


if __name__ == "__main__":
    rng, times = np.random.default_rng(CONFIG["seed"]), quakes()
    hidden = int((times >= SEEN).sum())
    days = np.histogram(times, MIDNIGHTS)[0]
    models = {}
    for name in MODELS:
        p, whole = best(name, times, SEEN), best(name, times, DAYS)
        chance, happened = each_hour(name, p, times)
        copy, time = make(name, whole, 0.0, DAYS, CONFIG["copies"], rng)
        made = look(counted(copy, time, CONFIG["copies"], MIDNIGHTS))
        models[name] = dict(
            seen=p.tolist(),
            whole=whole.tolist(),
            score=float(log_likelihood(name, jnp.asarray(p), times, SEEN, DAYS)),
            hours=in_groups(chance, happened),
            made={k: triple(v) for k, v in made.items()},
        )
        print(name, json.dumps(models[name]))
    base = models["constant"]["score"]
    for m in models.values():
        m["gain"] = (m["score"] - base) / hidden
    whole = jnp.asarray(models["exponential"]["whole"])
    own = np.asarray(whole[0] / rate_at("exponential", whole, times, times))
    out = dict(
        quakes=len(times),
        hidden=hidden,
        days=days.tolist(),
        record={k: float(v[0]) for k, v in look(days).items()},
        # the share of the quakes that came by themselves, and the expected number in the whole record
        own=float(own.mean()),
        expected=float(expected_until("exponential", whole, [DAYS], times)[0]),
        models=models,
        hours=dict(all=len(happened), with_quake=int(happened.sum())),
        large=before_the_large(np.asarray(whole), times),
        weeks=busy_weeks(rng),
    )
    (HERE / "fits/hawkes.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("days", "models")})
    print({k: m["gain"] for k, m in models.items()})
