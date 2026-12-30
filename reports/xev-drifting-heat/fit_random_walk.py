"""Tutorial 10.1: the location of Seville's yearly maxima is a random walk. What a step size claims, what 72 summers say about it, what a walk says about the years after the last one, and how it does on made-up records whose truth stands still, walks, climbs or jumps. Writes `fits/random_walk.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import walk
from curves import lines, shaped
from fit_gp_trend import places
from laws import ENDS
from moving import Law, posterior, quantiles, told as told_draws, worth
from pyrox_xtreme.primitives import gev_icdf, gev_return_level
from trends import NOTHING, PRIOR, decades, later_years, record, straight
from walk import HERE, PERIOD, curves, grid, heights, scores, told, walked, weights

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY = jax.random.key(CONFIG["seed"])
LINE_SD = read_settings(HERE.parent / "xev-moving-heat/fit_linear_trend.py")["slope_sd"]


def around_a_line(years, middle, slope_sd, steps, belief):
    """μₜ = μ₀ + β xₜ + a walk that starts at zero, for each step size: linear in its coefficients, as the curves of chapter 8."""
    n, many = len(years), CONFIG["waves"]
    after = np.arange(n, dtype=float)
    size, turn = np.linalg.eigh(np.minimum(after[:, None], after))
    waves = (turn * np.sqrt(np.maximum(size, 0)))[:, ::-1][:, :many]
    rest = np.c_[np.ones(n), decades(years, middle), np.zeros((n, 2))]
    place = np.stack([np.c_[s * waves, rest] for s in steps])
    tight = [PRIOR["reach"] ** -2, slope_sd**-2, 1e-8, PRIOR["shape"] ** -2]
    precision = np.diag(np.r_[np.ones(many), tight])
    law = shaped(
        place, np.broadcast_to(precision, (len(steps), *precision.shape)), belief
    )
    return law._replace(centre=jnp.zeros(many + 4).at[many].set(PRIOR["centre"]))


def leaning(span, y, seen, middle, g):
    """The walk around a line: its curve, its slope, and what its draws are worth."""
    law = around_a_line(
        span, middle, LINE_SD, np.asarray(g.steps), np.asarray(g.belief)
    )
    draws, w = posterior(y, law, CONFIG["draws"], KEY, seen)
    return dict(
        worth=float(worth(w)),
        slope=told_draws(draws[:, -3], w),
        **lines(places(law, draws), draws, w, PERIOD),
    )


def made(kind, n, rng):
    """The location of each year in some made-up records: (record, year)."""
    asked = CONFIG["judge"]
    many, start = asked["records"], asked["law"][0]
    if kind in ("small", "large"):
        steps = asked[kind] * rng.normal(size=(many, n))
        steps[:, 0] = 0
        return start + steps.cumsum(1)
    after = np.arange(n)
    bend = dict(
        still=np.zeros(n),
        line=asked["slope"] * after / 10,
        jump=asked["jump"] * (after >= n // 2),
    )[kind]
    return np.broadcast_to(start + bend, (many, n))


def judge(kind, years, g, rng):
    """The 100-year level of the last year in made-up records, with a law that stands still, on a line and on a walk."""
    asked, n = CONFIG["judge"], len(years)
    _, scale, shape = asked["law"]
    place = made(kind, n, rng)
    y = gev_icdf(
        jnp.asarray(rng.uniform(size=place.shape)), jnp.asarray(place), scale, shape
    )
    true = np.asarray(gev_return_level(PERIOD, place[:, -1], scale, shape))
    seen = jnp.ones(n, bool)

    def walks(v):
        p = walked(v, seen, g, smooth=False, every=False)
        w = weights(p.evidence, g)[:, 0]
        return w @ p.level[:, 0]

    got = dict(walk=told(heights(g), jax.lax.map(walks, y, batch_size=8)))
    keys = jax.random.split(KEY, len(y))
    x = decades(years[-1], years.mean())
    for name, sd in dict(still=0.0, line=LINE_SD).items():
        law = straight(years, years.mean(), sd)

        def one(asked, law=law):
            draws, w = posterior(asked[0], law, CONFIG["draws_many"], asked[1])
            up = gev_return_level(
                PERIOD, draws[:, 0] + draws[:, 1] * x, jnp.exp(draws[:, 2]), draws[:, 3]
            )
            return quantiles(up, w, ENDS)

        got[name] = np.asarray(jax.lax.map(one, (y, keys), batch_size=16))
    said = {}
    for name, q in got.items():
        off = q[:, 0] - true
        said[name] = dict(
            middle=float(np.median(off)),
            typical=float(np.median(abs(off))),
            bad=float(np.quantile(abs(off), 0.9)),
            inside=float(((q[:, 1] < true) & (q[:, 2] > true)).mean()),
            width=float(np.median(q[:, 2] - q[:, 1])),
        )
    return said, np.asarray(y), place


def spread(values, chance):
    """Quantiles of a number of the law, whose values repeat over the grid."""
    apart, where = np.unique(np.asarray(values), return_inverse=True)
    total = np.cumsum(np.bincount(where, chance))
    return np.interp(ENDS, total - np.diff(total, prepend=0) / 2, apart).tolist()


def one_curve(y, g):
    """The location of each year and the step size of a record, from all of its years."""
    p = walked(jnp.asarray(y), jnp.ones(len(y), bool), g)
    return curves(p, g)["location"], weights(p.evidence, g)[:, -1].tolist()


if __name__ == "__main__":
    years, y = record()
    n, g = len(years), grid()
    span = np.arange(years[0], CONFIG["until"] + 1)
    full = jnp.asarray(np.r_[y, np.zeros(len(span) - n)])
    seen = jnp.arange(len(span)) < n
    at = [int(v - span[0]) for v in CONFIG["asked"]]
    out = dict(years=span.tolist(), rate=float(walk.rate()))

    rng = np.random.default_rng(CONFIG["seed"])
    path = rng.normal(size=(CONFIG["shown"], n - 1)).cumsum(1)
    out["prior"] = np.c_[
        np.zeros(CONFIG["shown"]), path
    ].tolist()  # times the step size

    out["dial"] = []
    for s in CONFIG["dial"]:
        some = grid(steps=[s])
        found = curves(walked(jnp.asarray(y), jnp.ones(n, bool), some), some)
        out["dial"].append(dict(step=s, **found))

    p = walked(full, seen, g)
    w = np.asarray(weights(p.evidence, g))[:, -1]
    before = np.exp(np.asarray(g.belief))
    laws = w @ np.asarray(p.laws)
    steps = np.asarray(g.steps)
    edges = np.r_[steps[1] / np.sqrt(2), np.sqrt(steps[2:] * steps[1:-1])]
    out["steps"] = dict(
        steps=steps.tolist(),
        before=(before / before.sum()).tolist(),
        after=w.tolist(),
        evidence=(p.evidence[:, -1] - p.evidence[0, -1]).tolist(),
        said=[
            np.interp(ENDS, np.cumsum(v / v.sum())[:-1], edges).tolist()
            for v in (before, w)
        ],
    )
    out["scale"], out["shape"] = spread(g.scale, laws), spread(g.shape, laws)
    out["walk"] = curves(p, g)
    out["leaning"] = leaning(span, full, seen, years.mean(), g)
    print("steps", np.round(steps, 2), "\n", np.round(w, 3), out["steps"]["said"])
    print("scale", out["scale"], "shape", out["shape"])
    for k in ("walk", "leaning"):
        for q in ("location", "level"):
            print(k, q, np.round(np.array(out[k][q])[at], 2).tolist())
    print("worth", out["leaning"]["worth"], "slope", out["leaning"]["slope"])

    more, tops = later_years(CONFIG["last"])
    every, all_y = np.append(years, more), jnp.asarray(np.append(y, tops))
    old = json.loads(
        (HERE.parent / "xev-moving-heat/fits/linear_trend.json").read_text()
    )["ahead"]
    curve = json.loads(
        (HERE.parent / "xev-moving-heat/fits/gp_trend.json").read_text()
    )["ahead"]
    later = every[1:] > CONFIG["first_end"]
    ahead = dict(
        years=every[1:][later].tolist(),
        walk=scores(walked(all_y, jnp.ones(len(every), bool), g, smooth=False), g)[
            later
        ].tolist(),
        line=old["moves"],
        still=old["stands"],
        gp=curve["gp"],
    )
    assert ahead["years"] == old["years"] == curve["years"]
    out["ahead"] = ahead
    for k in ("walk", "line", "still", "gp"):
        lead = np.array(ahead[k]) - np.array(ahead["still"])
        print(
            "ahead",
            k,
            round(sum(ahead[k]), 2),
            "lead",
            round(lead.sum(), 2),
            "give or take",
            round(lead.std(ddof=1) * np.sqrt(len(lead)), 2),
        )

    small = grid(CONFIG["judge"]["thin"])
    out["judge"] = {}
    for kind in ("still", "small", "large", "line", "jump"):
        out["judge"][kind], made_y, place = judge(
            kind, years, small, np.random.default_rng(CONFIG["seed"])
        )
        for k, v in out["judge"][kind].items():
            print(kind, k, {a: round(b, 2) for a, b in v.items()})
    off = (
        np.array([one_curve(v, small)[0] for v in made_y[: CONFIG["judge"]["curves"]]])[
            ..., 0
        ]
        - place[0]
    )
    turn = n // 2
    after = CONFIG["judge"]["after"]
    out["notices"] = dict(
        after=list(after), off=np.median(off[:, [turn + k for k in after]], 0).tolist()
    )
    print("after the jump", out["notices"])
    i = CONFIG["judge"]["shown"]
    location, w = one_curve(made_y[i], g)
    law = straight(years, years.mean(), LINE_SD)
    draws, v = posterior(jnp.asarray(made_y[i]), law, CONFIG["draws"], KEY)
    line = lines(
        draws[:, :1] + draws[:, 1:2] * decades(years, years.mean()), draws, v, PERIOD
    )
    out["jump"] = dict(
        y=made_y[i].tolist(),
        true=place[i].tolist(),
        walk=location,
        line=line["location"],
        steps=w,
    )
    print("jump", np.round(np.array(location)[25:48, 0], 1), np.round(w, 2))
    (HERE / "fits/random_walk.json").write_text(json.dumps(out))
