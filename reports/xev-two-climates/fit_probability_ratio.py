"""Tutorial 9.1: how much more likely the warming made the hottest day of Madrid's record, and one event in every cell of Iberia. Writes `fits/probability_ratio.json` and `fits/probability_ratio.npz`."""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from climates import HERE, NEVER, ends, ratio
from laws import (
    ENDS,
    both,
    chance,
    each,
    level,
    posterior,
    posteriors,
    shift,
    three,
)
from maps import YEARS, cell_of, heat, hottest, warming
from pyrox_xtreme.primitives import gev_cdf, gev_icdf
from scipy.stats import genextreme

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = read_settings(HERE.parent / "xev-iberia-drivers/fit_warming.py")["prior"]
KEY = jax.random.PRNGKey(CONFIG["seed"])
MANY, BEFORE = len(YEARS), CONFIG["before"]


# points between 0 and 1, for the integral below
AT, SHARE = np.polynomial.legendre.leggauss(CONFIG["points"])
AT, SHARE = (AT + 1) / 2, SHARE / 2


def last_is_highest(loc, scale, shape):
    """The chance that the last year of a record beats all others: ∫ ∏ₜ Fₜ(Fₙ⁻¹(u)) du over the years t < n, with u = s¹ᐟᵏ."""
    k = CONFIG["power"]
    u = AT ** (1 / k)
    top = gev_icdf(u, loc[-1], scale[-1], shape)
    below = gev_cdf(top[:, None], loc[:-1], scale[:-1], shape).prod(1)
    return (SHARE * below * u ** (1 - k)).sum() / k


def stopped(v, y, x, law):
    """log p of each year for a study that starts because the last year beat all others: the whole likelihood, divided by the chance of that."""
    fit = each(v, y, x, law)
    return fit.at[-1].add(-jnp.log(last_is_highest(*law(v, x))))


def compared(v, height, now, law=shift):
    """The chances of a height in two climates, their ratio, and the share of it that the warming is to blame for."""
    p1, p0 = (chance(height, v, [x], law) for x in (now, BEFORE))
    r = ratio(p1, p0)
    return dict(
        height=float(height),
        now=three(p1),
        before=three(p0),
        ratio=ends(r),
        far=ends(1 - 1 / r),
        never=float((p0 <= NEVER).mean()),
        # the chances averaged over the draws first, then compared
        average=[float(p1.mean()), float(p0.mean())],
        period=ends(1 / np.maximum(p1, NEVER)),
        period_before=ends(np.where(p0 > NEVER, 1 / np.maximum(p0, NEVER), np.inf)),
    )


def one_event(y, x):
    """The hottest year of the record, and easier events, with two laws; and what a study in that same year would have said."""
    i = int(y.argmax())
    out, kept = dict(year=int(YEARS[i]), height=float(y[i]), warming=float(x[i])), {}
    fits = dict(
        page=(shift, np.ones(MANY)),
        without=(shift, (np.arange(MANY) != i).astype(float)),
        both=(both, np.ones(MANY)),
    )
    for name, (law, seen) in fits.items():
        v, worth = posterior(
            KEY, y, x[:, None], seen, prior=PRIOR, law=law, many=CONFIG["draws"]
        )
        v = np.asarray(v)
        out[name] = dict(
            worth=float(worth),
            shape=three(v[:, -1]),
            events=[compared(v, z, x[i], law) for z in (*CONFIG["asked"], y[i])],
        )
        kept[name] = v
        grid = np.linspace(*CONFIG["heights"][:2], CONFIG["heights"][2])
        out[name]["curve"] = [compared(v, z, x[i], law)["ratio"] for z in grid]
    v = kept["page"]
    r = np.log10(ratio(chance(y[i], v, [x[i]]), chance(y[i], v, [BEFORE])))
    # where the law ends, and what the ratio of ever hotter events would settle at with a shape of zero
    scale, shape = np.exp(v[:, 2]), v[:, 3]
    end = np.where(shape < 0, v[:, 0] - scale / shape, np.inf)
    out["ceiling"] = dict(before=ends(end), now=ends(end + v[:, 1] * x[i]))
    out["settles"] = three(np.exp(v[:, 1] * (x[i] - BEFORE) / scale))
    low, high, bins = CONFIG["bins"]
    out["bins"] = np.histogram(r, np.linspace(low, high, bins + 1))[0].tolist()
    out["endless"] = float(np.isinf(r).mean())
    # in any climate
    out["worlds"] = [
        three(chance(y[i], v, [w]))
        for w in np.linspace(*CONFIG["worlds"][:2], CONFIG["worlds"][2])
    ]
    out["kept"] = v[: CONFIG["kept"]].tolist()
    # a study in the week after the event has no later years
    n = i + 1
    for name, terms, seen in (
        ("then_in", each, np.ones(n)),
        ("then_out", each, (np.arange(n) != i).astype(float)),
        ("then_stopped", stopped, np.ones(n)),
    ):
        v, worth = posterior(
            KEY,
            y[:n],
            x[:n, None],
            seen,
            prior=PRIOR,
            many=CONFIG["draws"],
            terms=terms,
        )
        out[name] = compared(np.asarray(v), y[i], x[i]) | dict(worth=float(worth))
    return out, kept["page"]


def made(v, x):
    """Records that end with their hottest year, from a known law: what three ways to treat that year say about it."""
    asked = CONFIG["made"]
    start, _, spread, shape = np.median(v, 0)
    scale, out = np.exp(spread), {}
    for effect in asked["effects"]:
        rng = np.random.default_rng(CONFIG["seed"])
        y = genextreme.rvs(
            -shape,
            loc=start + effect * x,
            scale=scale,
            size=(asked["tried"], MANY),
            random_state=rng,
        )
        last = y[:, -1] > y[:, :-1].max(1)
        y = y[last][: asked["records"]]
        if len(y) < asked["records"]:
            raise RuntimeError(f"only {len(y)} records end with their hottest year")
        top = y[:, -1]
        true = [
            genextreme.sf(top, -shape, loc=start + effect * w, scale=scale)
            for w in (x[-1], BEFORE)
        ]
        true_ratio = ratio(*true)
        finite = np.isfinite(true_ratio)
        n = len(y)
        keys = jax.random.split(KEY, n)
        wide = np.broadcast_to(x[:, None], (n, MANY, 1))
        full, cut = np.ones((n, MANY)), np.ones((n, MANY))
        cut[:, -1] = 0
        row = dict(
            picked=float(last.mean()),
            true_period=float(np.median(1 / true[0])),
            endless=float(np.isinf(true_ratio).mean()),
        )
        for name, seen, terms in (
            ("inside", full, each),
            ("left_out", cut, each),
            ("stopped", full, stopped),
        ):
            u, worth = posteriors(
                keys, y, wide, seen, prior=PRIOR, many=asked["draws"], terms=terms
            )
            u = np.asarray(u)
            p1 = np.array([chance(z, w, x[-1:]) for z, w in zip(top, u, strict=True)])
            p0 = np.array([chance(z, w, [BEFORE]) for z, w in zip(top, u, strict=True)])
            low, high = np.quantile(p1, ENDS[1:], axis=1)
            r = np.nanquantile(ratio(p1, p0), ENDS, axis=1, method="inverted_cdf")
            row[name] = dict(
                worth=float(np.min(worth)),
                # above 1: the event looks more frequent than it is
                times=float(np.median(np.median(p1, 1) / true[0])),
                # the fit says that what just happened (practically) cannot happen
                denied=float((np.median(p1, 1) <= NEVER).mean()),
                held=float(((low <= true[0]) & (true[0] <= high)).mean()),
                too_rare=float((high < true[0]).mean()),
                too_often=float((low > true[0]).mean()),
                least=float((r[1] <= true_ratio)[finite].mean())
                if finite.any()
                else None,
            )
        out[str(effect)] = row
    return out


def everywhere(tops, x):
    """In each cell: the event of today that comes once in 100 years, and how rare it was before; and a forecast of the ratio from the years before the split."""
    many = tops.shape[1]
    keys = jax.random.split(KEY, many)
    wide = np.broadcast_to(x[:, None], (many, MANY, 1))
    run = partial(posteriors, keys, tops.T, wide, prior=PRIOR, many=CONFIG["map_draws"])
    v, worth = run(np.ones((many, MANY)))
    v = np.asarray(v)
    out = dict(worth=np.asarray(worth))
    level_now = np.array([np.median(level(CONFIG["often"], u, x[-1:])) for u in v])
    p1 = np.array([chance(z, u, x[-1:]) for z, u in zip(level_now, v, strict=True)])
    p0 = np.array([chance(z, u, [BEFORE]) for z, u in zip(level_now, v, strict=True)])
    r = np.nanquantile(ratio(p1, p0), ENDS, axis=1, method="inverted_cdf")
    out |= dict(
        level=level_now, ratio=r.T, never=(p0 <= NEVER).mean(1), before=p0.mean(1)
    )

    early = CONFIG["split"] > YEARS
    v, out["early_worth"] = run(np.tile(early.astype(float), (many, 1)))
    v = np.asarray(v)
    middle = x[early].mean()
    heights = np.array([np.median(level(CONFIG["period"], u, [middle])) for u in v])
    out["event"] = heights
    p = np.array(
        [[chance(z, u, [w]).mean() for w in x] for z, u in zip(heights, v, strict=True)]
    )
    out["foreseen_early"], out["foreseen_late"] = (
        p[:, early].sum(1),
        p[:, ~early].sum(1),
    )
    over = tops.T > heights[:, None]
    out["came_early"], out["came_late"] = over[:, early].sum(1), over[:, ~early].sum(1)
    out["by_year"] = over.mean(0)
    out["foreseen_by_year"] = p.mean(0)
    return out


if __name__ == "__main__":
    days, when = heat()
    tops, x = hottest(days, when), warming()
    y = tops[:, cell_of(CONFIG["place"])]
    out, v = one_event(y, x)
    cube = {k: np.asarray(u) for k, u in everywhere(tops, x).items()}
    low, late = cube["ratio"][:, 1], int((CONFIG["split"] <= YEARS).sum())
    rates = {
        k: [
            float(cube[f"{k}_early"].mean() / (MANY - late)),
            float(cube[f"{k}_late"].mean() / late),
        ]
        for k in ("foreseen", "came")
    }
    pieces = {}
    for first, last in CONFIG["pieces"]:
        part = (first <= YEARS) & (last >= YEARS)
        pieces[f"{first} to {last}"] = [
            float(cube[k][part].mean()) for k in ("foreseen_by_year", "by_year")
        ]
    out |= dict(
        maxima=y.tolist(),
        x=x.tolist(),
        made=made(v, x),
        test=rates
        | dict(pieces=pieces)
        | {k: cube[k].tolist() for k in ("by_year", "foreseen_by_year")},
        map=dict(
            years_before=ends(1 / np.maximum(cube["before"], NEVER)),
            above_one=float((low > 1).mean()),
            above_ten=float((low > 10).mean()),
            endless=float((cube["never"] > 0.5).mean()),
            low=ends(low),
        ),
    )
    worth = [out[k]["worth"] for k in ("page", "without", "both", "then_in")]
    worth += [out["then_out"]["worth"], out["then_stopped"]["worth"]]
    worth += [cube["worth"].min(), cube["early_worth"].min()]
    worth += [
        r[k]["worth"]
        for r in out["made"].values()
        for k in ("inside", "left_out", "stopped")
    ]
    print("worth", np.round(worth))
    if min(worth) < CONFIG["least"]:
        raise RuntimeError(f"some draws are worth too few: {worth}")
    (HERE / "fits/probability_ratio.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/probability_ratio.npz", **cube)
    skip = ("kept", "maxima", "x", "worlds", "test")
    for k, r in out.items():
        if k not in skip:
            print(
                k,
                {a: b for a, b in r.items() if a != "curve"}
                if isinstance(r, dict)
                else r,
            )
    print(rates)
