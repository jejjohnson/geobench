"""The fits of tutorial 10.3: what we knew about the 100-year level of Seville in each year, with a bank of filters that carry two numbers each, against the grid of tutorial 10.1."""

import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from fit_random_walk import made
from jax.scipy.stats import norm
from laws import ENDS
from pyrox_xtreme.primitives import (
    gev_icdf,
    gev_log_prob,
    gev_return_level,
    gev_survival,
)
from trends import later_years, record
from walk import (
    HERE,
    PERIOD,
    PRIOR,
    curves,
    fits,
    grid,
    heights,
    scores,
    told,
    walked,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NODES = jnp.linspace(-CONFIG["nodes"][0], CONFIG["nodes"][0], int(CONFIG["nodes"][1]))
SHARES = jax.nn.log_softmax(-0.5 * NODES**2)


class Bank(NamedTuple):
    """A filter for each step size and each law: a Gaussian for the location, and how well the filter did so far."""

    mean: jax.Array  # (step, law) °C
    var: jax.Array  # (step, law) °C²
    score: jax.Array  # (step, law) log p(step, law) + log p(years so far | step, law)


def begin(g):
    shape = len(g.steps), len(g.scale)
    belief = jax.nn.log_softmax(g.belief)[:, None] + g.laws
    return Bank(
        jnp.full(shape, float(PRIOR["centre"])),
        jnp.full(shape, float(PRIOR["reach"]) ** 2),
        belief,
    )


def moved(bank, g):
    """A year passes: the location may have walked."""
    return bank._replace(var=bank.var + g.steps[:, None] ** 2)


def spots(bank):
    """Where the location can be: (step, law, node)."""
    return bank.mean[..., None] + jnp.sqrt(bank.var)[..., None] * NODES


def updated(bank, y, g):
    """The hottest day of a year arrives: the mean and the variance of belief times likelihood."""
    at = spots(bank)
    each = gev_log_prob(y, at, g.scale[:, None], g.shape[:, None])
    each = SHARES + jnp.where(jnp.isfinite(each), each, -jnp.inf)
    part = jax.nn.logsumexp(each, -1)
    # a filter that rules the year out keeps its state, and gets no weight
    w = jnp.where(jnp.isfinite(part)[..., None], each - part[..., None], SHARES)
    w = jnp.exp(w)
    mean = (w * at).sum(-1)
    var = (w * (at - mean[..., None]) ** 2).sum(-1)
    return Bank(mean, var, bank.score + part)


@jax.jit
def passed(y, g):
    """All years in turn: the bank before each one, and after it."""

    def one(bank, now):
        first, y = now
        ahead = jax.tree.map(lambda a, b: jnp.where(first, a, b), bank, moved(bank, g))
        after = updated(ahead, y, g)
        return after, (ahead, after)

    return jax.lax.scan(one, begin(g), (jnp.arange(len(y)) == 0, y))[1]


def weights_of(bank):
    return jax.nn.softmax(bank.score.reshape(-1)).reshape(bank.score.shape)


def mixture(bank, axis, up=0.0):
    """p(location + up ≤ x) on an axis, with every filter weighed."""
    z = (axis[:, None, None] - bank.mean - up) / jnp.sqrt(bank.var)
    return (weights_of(bank) * norm.cdf(z)).sum((1, 2))


def ranges(cdf, axis, shares=ENDS):
    """Quantiles from a distribution function on an axis."""
    return np.array([np.interp(shares, row, np.asarray(axis)) for row in cdf])


@jax.jit
def said(bank, g, axis):
    """What a bank says of the location and of the return level: two distribution functions."""
    up = gev_return_level(PERIOD, 0.0, g.scale, g.shape)
    return mixture(bank, axis), mixture(bank, axis, up)


@jax.jit
def expects(bank, g, axis):
    """The chance that the coming year passes each height."""
    at, w = spots(bank), weights_of(bank)[..., None] * jnp.exp(SHARES)

    def above(x):
        return (w * gev_survival(x, at, g.scale[:, None], g.shape[:, None])).sum()

    return jax.lax.map(above, axis)


def turned(before, g, axis, ys):
    """One year with another maximum: the location and the level that we'd believe after it."""
    each = jax.lax.map(lambda y: said(updated(before, y, g), g, axis), ys)
    return [ranges(c, axis).tolist() for c in each]


def judged(kind, g, axis, rng):
    """Made-up records: the level that the filter says after some years, against the one of the truth in that year."""
    asked = CONFIG["judge"]
    start, scale, shape = asked["law"]
    n, many = max(asked["after"]), asked["records"]
    after = np.maximum(np.arange(n) - asked["begins"], 0)
    place = start + (asked["slope"] * after / 10 if kind == "climbs" else 0 * after)
    y = gev_icdf(jnp.asarray(rng.uniform(size=(many, n))), place, scale, shape)
    true = np.asarray(gev_return_level(PERIOD, place, scale, shape))
    at = jnp.array(asked["after"]) - 1

    def one(row):
        after = jax.tree.map(lambda v: v[at], passed(row, g)[1])
        return jax.vmap(lambda b: said(b, g, axis)[1])(after)

    cdf = np.asarray(jax.lax.map(one, y))
    q = np.array([ranges(c, axis) for c in cdf])  # (record, after, share)
    off = q[..., 0] - true[np.asarray(at)]
    inside = (q[..., 1] < true[np.asarray(at)]) & (q[..., 2] > true[np.asarray(at)])
    return dict(
        after=asked["after"],
        typical=np.median(abs(off), 0).tolist(),
        middle=np.median(off, 0).tolist(),
        inside=inside.mean(0).tolist(),
        width=np.median(q[..., 2] - q[..., 1], 0).tolist(),
    )


if __name__ == "__main__":
    years, y = record()
    more, tops = later_years(CONFIG["last"])
    years, y = np.append(years, more), np.append(y, tops)
    n, g = len(years), grid()
    axis = jnp.arange(*CONFIG["levels"])
    before, after = passed(jnp.asarray(y), g)
    at = lambda bank, t: jax.tree.map(lambda v: v[t], bank)
    out = dict(years=years.tolist(), y=y.tolist(), line=CONFIG["line"])

    # what we knew in each year, and what we know now
    knew = [said(at(after, t), g, axis) for t in range(n)]
    out["then"] = {
        k: ranges([c[i] for c in knew], axis).tolist()
        for i, k in enumerate(("location", "level"))
    }
    seen = jnp.ones(n, bool)
    out["now"] = curves(walked(jnp.asarray(y), seen, g), g)

    places = jnp.arange(*CONFIG["places"])
    rise = lambda bank: np.diff(np.asarray(mixture(bank, places))) / np.diff(places)
    out["belief"] = dict(
        places=((places[1:] + places[:-1]) / 2).tolist(),
        before=[rise(at(before, t)).tolist() for t in range(n)],
        after=[rise(at(after, t)).tolist() for t in range(n)],
    )

    # against the grid, where the location has its whole distribution
    whole = walked(jnp.asarray(y), seen, g, smooth=False)
    exact = curves(whole, g, smooth=False)
    total = jax.nn.logsumexp(after.score, axis=(1, 2))
    late = years >= CONFIG["first"]
    out["check"] = dict(
        score=float(abs(np.diff(total) - scores(whole, g))[late[1:]].max()),
        **{
            k: abs(np.array(out["then"][k]) - np.array(exact[k]))[late].max(0).tolist()
            for k in exact
        },
    )
    print("bank against grid", out["check"])

    # the forecast of each year, before it came
    coming = jnp.arange(*CONFIG["axis"])
    above = np.array([expects(at(before, t), g, coming) for t in range(1, n)])
    out["ahead"] = dict(
        years=years[1:].tolist(),
        ranges=ranges(1 - above, coming).tolist(),
        tenth=ranges(1 - above, coming, CONFIG["passed"]).tolist(),
        above=[
            float(np.interp(v, coming, c)) for v, c in zip(y[1:], above, strict=True)
        ],
        line=[float(np.interp(CONFIG["line"], coming, c)) for c in above],
    )
    pit = np.array(out["ahead"]["above"])[late[1:]]
    print(
        "above",
        np.histogram(pit, 5, (0, 1))[0],
        (pit < 0.1).sum(),
        (pit < 0.01).sum(),
        len(pit),
    )

    ys = jnp.arange(*CONFIG["turned"])
    out["turned"] = dict(y=ys.tolist(), years=[])
    for year in CONFIG["asked"]:
        t = int(year - years[0])
        place, level = turned(at(before, t), g, axis, ys)
        old = said(at(before, t), g, axis)
        out["turned"]["years"].append(
            dict(
                year=year,
                true=float(y[t]),
                location=place,
                level=level,
                without=[ranges([c], axis)[0].tolist() for c in old],
            )
        )
        print(
            year,
            y[t],
            out["turned"]["years"][-1]["without"][1],
            np.round(np.array(level)[::3], 2).tolist(),
        )
    jump = np.diff(np.array(out["then"]["level"])[:, 0])
    for t in np.argsort(-abs(jump))[:12]:
        print("moved", int(years[t + 1]), y[t + 1], round(jump[t], 2))
    for year in (1960, 1970, 1980, 1990, 2000, 2010, 2022, 2026):
        t = int(year - years[0])
        print(
            year,
            *(
                np.round(out[a][k][t], 2)
                for k in ("location", "level")
                for a in ("then", "now")
            ),
            round(out["ahead"]["line"][t - 1], 3),
        )

    small = grid(CONFIG["judge"]["thin"])
    out["judge"] = {
        kind: judged(kind, small, axis, np.random.default_rng(CONFIG["seed"]))
        for kind in ("stands", "climbs")
    }
    for k, v in out["judge"].items():
        print(k, {a: np.round(b, 2).tolist() for a, b in v.items()})
    (HERE / "fits/filtering.json").write_text(json.dumps(out))
