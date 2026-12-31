"""Tutorial 7.1: the hottest day of the year in a GEV whose location follows the warming of the globe, in one cell and in all of them. Writes `fits/warming.json` and `fits/warming.npz`."""

import json

import jax
import numpy as np
from laws import (
    ENDS,
    HERE,
    both,
    chance,
    foreseen,
    level,
    posterior,
    posteriors,
    shift,
    three,
)
from maps import YEARS, cell_of, heat, hottest, warming
from scipy.stats import genextreme

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR = CONFIG["prior"]
MANY = len(YEARS)
KEY = jax.random.PRNGKey(CONFIG["seed"])


def covariates():
    """What the location may follow, one column each: nothing, the warming, the warming of the single year, and the calendar."""
    middle, span = CONFIG["calendar"]
    return dict(
        still=np.zeros((MANY, 0)),
        warming=warming()[:, None],
        single=warming(1)[:, None],
        calendar=((YEARS - middle) / span)[:, None],
    )


def hidden(y, x, law=shift):
    """The log-score of each year, from the fit that didn't see it: every eighth year is hidden at the same time."""
    folds = CONFIG["folds"]
    part = np.arange(MANY) % folds
    seen = (part[None] != np.arange(folds)[:, None]).astype(float)
    v, _ = posteriors(
        jax.random.split(KEY, folds),
        np.tile(y, (folds, 1)),
        np.tile(x, (folds, 1, 1)),
        seen,
        prior=PRIOR,
        law=law,
    )
    return np.array(
        [foreseen(v[part[i]], y[i : i + 1], x[i : i + 1], law)[0] for i in range(MANY)]
    )


def later(y, x):
    """The draws of a fit to the years before the split, and the log-score of the years after it."""
    seen = (CONFIG["split"] > YEARS).astype(float)
    v, _ = posterior(KEY, y, x, seen, prior=PRIOR)
    return np.asarray(v), foreseen(v, y, x)[seen == 0]


def passed(y, v, x, law=shift):
    """How many years pass the level that each year passes with a chance of 1 / 10: in the first half, and in the second."""
    period = CONFIG["often"]
    over = np.array(
        [y[t] > np.median(level(period, v, x[t], law)) for t in range(MANY)]
    )
    return [int(over[: MANY // 2].sum()), int(over[MANY // 2 :].sum())]


def one_place(y):
    out = {}
    for name, x in covariates().items():
        v, worth = posterior(KEY, y, x, prior=PRIOR)
        v = np.asarray(v)
        ahead, score = later(y, x)
        out[name] = dict(
            worth=float(worth),
            effect=three(v[:, 1]) if x.shape[1] else None,
            scale=three(np.exp(v[:, -2])),
            shape=three(v[:, -1]),
            level=three(level(CONFIG["period"], v, x[-1])),
            first=three(level(CONFIG["period"], v, x[0])),
            hidden=float(hidden(y, x).sum()),
            later=float(score.sum()),
            passed=passed(y, v, x),
            kept=v[: CONFIG["kept"]].tolist(),
            ahead=[
                three(level(p, ahead, x[t]))
                for p in (2, CONFIG["period"])
                for t in (0, -1)
            ],
            kept_ahead=ahead[: CONFIG["kept"]].tolist(),
        )
    x = covariates()["warming"]
    v, _ = posterior(KEY, y, x, prior=PRIOR, law=both)
    out["wider"] = dict(
        level=three(level(CONFIG["period"], v, x[-1], both)),
        effect=three(v[:, 1]),
        stretch=three(v[:, 3]),
        hidden=float(hidden(y, x, both).sum()),
    )
    # a bend: the slope before and after the split, as two covariates
    bend = np.maximum(x - x[CONFIG["bend"] == YEARS], 0)
    v, _ = posterior(KEY, y, np.c_[x, bend], prior=PRIOR)
    out["bend"] = dict(
        before=three(v[:, 1]),
        after=three(v[:, 1] + v[:, 2]),
        hidden=float(hidden(y, np.c_[x, bend]).sum()),
    )
    return out


def every_place(tops):
    """The effect in every cell, and the level of today, with and without it."""
    many = tops.shape[1]
    keys, out = jax.random.split(KEY, many), {}
    for name in ("still", "warming"):
        x = covariates()[name]
        wide, ones = np.broadcast_to(x, (many, *x.shape)), np.ones((many, MANY))
        v, worth = posteriors(
            keys, tops.T, wide, ones, prior=PRIOR, many=CONFIG["map_draws"]
        )
        v = np.asarray(v)
        out[name] = np.array([np.median(level(CONFIG["period"], u, x[-1])) for u in v])
        seen = np.tile(CONFIG["split"] > YEARS, (many, 1)).astype(float)
        ahead, out[name + "_later_worth"] = posteriors(
            keys, tops.T, wide, seen, prior=PRIOR, many=CONFIG["map_draws"]
        )
        out[name + "_later"] = np.array(
            [
                foreseen(u, y, x)[seen[0] == 0].sum()
                for u, y in zip(ahead, tops.T, strict=True)
            ]
        )
        out[name + "_worth"] = np.asarray(worth)
        if name == "warming":
            out["effect"] = np.quantile(v[:, :, 1], ENDS, axis=1).T
            v, out["both_worth"] = posteriors(
                keys,
                tops.T,
                wide,
                ones,
                prior=PRIOR,
                law=both,
                many=CONFIG["map_draws"],
            )
            out["stretch"] = np.quantile(np.asarray(v)[:, :, 3], ENDS, axis=1).T
    return out


def made(v):
    """Records from one known law that follows the warming: how often the range of today's level holds the truth, and how large the error is."""
    asked, xs = CONFIG["made"], covariates()
    x, rng = xs["warming"][:, 0], np.random.default_rng(CONFIG["seed"])
    start, _, spread, shape = np.median(v, 0)
    n, out = asked["records"], {}
    keys = jax.random.split(KEY, n)
    for effect in asked["effects"]:
        loc = start + effect * x
        y = genextreme.rvs(
            -shape, loc=loc, scale=np.exp(spread), size=(n, MANY), random_state=rng
        )
        true = genextreme.isf(
            1 / CONFIG["period"], -shape, loc=loc[-1], scale=np.exp(spread)
        )
        row = {}
        for name in ("still", "warming", "calendar"):
            z = xs[name]
            u, _ = posteriors(
                keys,
                y,
                np.broadcast_to(z, (n, *z.shape)),
                np.ones((n, MANY)),
                prior=PRIOR,
                many=asked["draws"],
            )
            u = np.asarray(u)
            found = np.array([three(level(CONFIG["period"], w, z[-1])) for w in u])
            row[name] = dict(
                held=float(((found[:, 1] <= true) & (true <= found[:, 2])).mean()),
                off=float((found[:, 0] - true).mean()),
                error=float(np.sqrt(((found[:, 0] - true) ** 2).mean())),
                scale=float(np.median(np.exp(u[:, :, -2]))),
            )
            if name == "warming":
                low, high = np.quantile(u[:, :, 1], ENDS[1:], axis=1)
                row[name].update(
                    clear=float((low > 0).mean()),
                    slope=float(((low <= effect) & (effect <= high)).mean()),
                )
        out[str(effect)] = row
    return dict(true=dict(scale=float(np.exp(spread)), shape=float(shape)), rows=out)


if __name__ == "__main__":
    days, when = heat()
    tops = hottest(days, when)
    y = tops[:, cell_of(CONFIG["place"])]
    fits = one_place(y)
    v = np.array(fits["warming"]["kept"])
    x = warming()
    level_then = fits["still"]["level"][0]
    away = {}
    for name in CONFIG["others"]:
        z = tops[:, cell_of(name)]
        u, _ = posterior(KEY, z, x[:, None], prior=PRIOR)
        w, _ = posterior(KEY, z, np.zeros((MANY, 0)), prior=PRIOR)
        away[name] = dict(
            effect=three(u[:, 1]),
            level=three(level(CONFIG["period"], u, x[-1:])),
            still=three(level(CONFIG["period"], w, [])),
        )
    grid = np.linspace(*CONFIG["warmer"])
    full, _ = posterior(KEY, y, x[:, None], prior=PRIOR)
    out = dict(
        years=[int(YEARS[0]), int(YEARS[-1])],
        warming=dict(smooth=x.tolist(), single=warming(1).tolist()),
        maxima=y.tolist(),
        fits=fits,
        grid=grid.tolist(),
        curve={
            str(p): [three(level(p, full, g[None])) for g in grid]
            for p in (2, CONFIG["period"])
        },
        # how often today's climate, and the one of 1950, passes what the law that stands still calls once in 100 years
        since={
            str(YEARS[t]): three(1 / np.maximum(chance(level_then, full, x[[t]]), 1e-9))
            for t in (0, -1)
        },
        others=away,
        made=made(v),
    )
    cube = every_place(tops)
    cube = {k: np.asarray(v) for k, v in cube.items()}
    worth = {k: float(v.min()) for k, v in cube.items() if k.endswith("worth")}
    if min(worth.values()) < CONFIG["least"]:
        raise RuntimeError(f"the draws of a cell are worth too few: {worth}")
    gain = cube["warming_later"] - cube["still_later"]
    out["map"] = dict(
        effect=np.quantile(cube["effect"][:, 0], ENDS).tolist(),
        above=float((cube["effect"][:, 1] > 0).mean()),
        below=float((cube["effect"][:, 2] < 0).mean()),
        more=float((cube["effect"][:, 0] > 1).mean()),
        narrower=float((cube["stretch"][:, 2] < 0).mean()),
        wider=float((cube["stretch"][:, 1] > 0).mean()),
        higher=np.quantile(cube["warming"] - cube["still"], ENDS).tolist(),
        better=float((gain > 0).mean()),
        gain=float(np.median(gain)),
        worth=worth,
    )
    (HERE / "fits/warming.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/warming.npz", tops=tops, **cube)
    show = json.loads(json.dumps(out))
    for f in show["fits"].values():
        f.pop("kept", None), f.pop("kept_ahead", None)
    for k in ("warming", "maxima", "grid", "curve"):
        show.pop(k)
    print(json.dumps(show, indent=None))
