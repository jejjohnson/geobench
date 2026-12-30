"""Tutorial 8.4: in every cell of Iberia, first the location of the yearly maxima moves along a line, then the log scale too, then the shape too. What that does to a return level, whether the hidden years like it, how many cells show a trend, and how many would by luck. Writes `fits/all_moving.json` and `fits/all_moving.npz`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from iberia import MODELS, cell_of, cells, level, numbers, three_lines
from laws import ENDS
from moving import HERE, numbers_of, posterior, quantiles, told, worth
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob
from trends import decades

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY, PERIOD = jax.random.key(CONFIG["seed"]), CONFIG["period"]
MANY, SURE = CONFIG["draws_many"], CONFIG["sure"]
TRENDS = dict(place=1, width=3, bend=5)  # which coefficient


def each(fit, *over, salt=0):
    """The same small fit for many records, each with its own random numbers."""
    keys = jax.random.split(jax.random.fold_in(KEY, salt), len(over[0]))
    found = jax.lax.map(lambda a: fit(*a), (*over, keys), batch_size=CONFIG["batch"])
    return jax.tree.map(np.asarray, found)


def up(draws, w):
    """How sure the posterior is that each trend is above zero."""
    return jnp.stack([(w * (draws[:, k] > 0)).sum() for k in TRENDS.values()])


def one_cell(years, y):
    """The cell of the page, with many draws."""
    out, middle = {}, years.mean()
    span = np.arange(years[0], CONFIG["asked"][-1] + 1)
    at = {t: float(decades(t, middle)) for t in CONFIG["asked"]}
    for name, moves in MODELS.items():
        law = three_lines(years, middle, moves)
        draws, w = posterior(jnp.asarray(y), law, CONFIG["draws"], KEY)
        row = dict(
            worth=float(worth(w)),
            level={t: told(level(PERIOD, draws, x), w) for t, x in at.items()},
            scale={t: told(numbers(draws, x)[1], w) for t, x in at.items()},
            shape={t: told(numbers(draws, x)[2], w) for t, x in at.items()},
            up=dict(zip(TRENDS, up(draws, w).tolist(), strict=True)),
            middle=[told(draws[:, k], w)[0] for k in range(draws.shape[1])],
            lines={
                t: [told(level(t, draws, x), w) for x in decades(span, middle)]
                for t in (2, PERIOD)
            },
        )
        row["trend"] = {k: told(draws[:, v], w) for k, v in TRENDS.items()}
        out[name] = row
    return out


def everywhere(years, tops):
    """Each model in each cell: the three trends, how sure they are, and the level of the first and the last year."""
    middle, out = years.mean(), {}
    first, last = decades(years[[0, -1]], middle)
    for name, moves in MODELS.items():
        law = three_lines(years, middle, moves)

        def fit(y, key, law=law):
            draws, w = posterior(y, law, CONFIG["draws_map"], key)
            q = lambda v: quantiles(v, w, ENDS)
            return dict(
                trend=q(draws[:, jnp.array(list(TRENDS.values()))]),
                up=up(draws, w),
                begin=q(level(PERIOD, draws, first)),
                end=q(level(PERIOD, draws, last)),
                worth=worth(w),
            )

        out[name] = each(fit, jnp.asarray(tops))
    return out


def hidden(years, tops, seen):
    """log p(hidden years | the seen ones) in each cell for each mask, in nats: (model) -> (cell,)."""
    out, n = {}, len(tops)
    masks = np.tile(seen, (n, 1))
    who = np.repeat(np.arange(n), len(seen))
    # the masks change fastest
    y = jnp.asarray(tops)[who]
    for name, moves in MODELS.items():
        law = three_lines(years, years.mean(), moves)

        def fit(y, seen, key, law=law):
            draws, w = posterior(y, law, MANY, key, seen)
            score = lambda t: gev_log_prob(y[t], *numbers_of(law, draws, t))
            many = jax.vmap(score)(jnp.arange(len(y)))
            said = jnp.log((w * jnp.exp(many)).sum(1))
            return jnp.where(seen, 0.0, said).sum()

        out[name] = each(fit, y, jnp.asarray(masks)).reshape(n, -1).sum(1)
    return out


def luck(years, tops, straight):
    """The share of the cells that show a trend when the order of the years is shuffled, the same for all cells, after the line of the location is taken out. The first one of the list keeps the real order."""
    asked, middle = CONFIG["luck"], years.mean()
    some = slice(None, None, asked["every"])
    line = np.outer(straight[some], decades(years, middle))
    rest, rng = tops[some] - line, np.random.default_rng(CONFIG["seed"])
    orders = [np.arange(len(years))]
    orders += [rng.permutation(len(years)) for _ in range(asked["shuffles"])]
    y = np.concatenate([rest[:, o] + line for o in orders])
    law = three_lines(years, middle, MODELS["all"])
    two = three_lines(years, middle, MODELS["width"])

    def fit(y, key):
        a, b = posterior(y, two, MANY, key), posterior(y, law, MANY, key)
        return up(*a)[1], up(*b)[2]

    found = each(fit, jnp.asarray(y), salt=1)
    return {
        k: [
            ((v.reshape(len(orders), -1) > SURE).mean(1)).tolist(),
            ((v.reshape(len(orders), -1) < 1 - SURE).mean(1)).tolist(),
        ]
        for k, v in zip(("width", "bend"), found, strict=True)
    }


def judge(years, rng):
    """Records whose three trends are known: how often each shows, and how far off the 100-year level of the last year is."""
    asked, out, x = CONFIG["judge"], {}, decades(years, years.mean())
    m, slope, s, xi = asked["law"]
    u = rng.uniform(size=(asked["records"], len(years)))
    for way, (width, bend) in asked["truths"].items():
        truth = jnp.array([[m, slope, np.log(s), width, xi, bend]])
        # a year at a time: each has its own law
        law = [np.asarray(v) for v in jax.vmap(lambda t: numbers(truth, t))(x)]
        y = gev_icdf(jnp.asarray(u), *(v[:, 0] for v in law))
        true = float(level(PERIOD, truth, x[-1])[0])
        out[way] = dict(true=true)
        for name in ("place", "width", "all"):
            whole = three_lines(years, years.mean(), MODELS[name])

            def fit(v, key, whole=whole):
                draws, w = posterior(v, whole, MANY, key)
                top = quantiles(level(PERIOD, draws, x[-1]), w, ENDS)
                return top, up(draws, w)

            top, sure = each(fit, y)
            out[way][name] = dict(
                middle=float(np.median(top[:, 0] - true)),
                typical=float(np.median(abs(top[:, 0] - true))),
                wide=float(np.median(top[:, 2] - top[:, 1])),
                inside=float(((top[:, 1] < true) & (top[:, 2] > true)).mean()),
                more=(sure > SURE).mean(0).tolist(),
                less=(sure < 1 - SURE).mean(0).tolist(),
            )
    return out


if __name__ == "__main__":
    where = cells()
    years, tops = where.years, where.maxima
    here = cell_of(where, CONFIG["place"])
    out = dict(here=here, maxima=tops[here].tolist(), cell=one_cell(years, tops[here]))
    for k, r in out["cell"].items():
        print(
            k,
            int(r["worth"]),
            {q: np.round(v, 2).tolist() for q, v in r["trend"].items()},
        )
        print("   ", r["up"])
        print("   ", *(f"{t}: {np.round(v, 1)}" for t, v in r["level"].items()))
        print("   ", *(f"{t}: {np.round(v, 2)}" for t, v in r["shape"].items()))
    found = everywhere(years, tops)
    for k, r in found.items():
        print(k, "worth", np.percentile(r["worth"], [0, 1, 50]).round())
        print(
            "    shows",
            (r["up"] > SURE).mean(0).round(3),
            (r["up"] < 1 - SURE).mean(0).round(3),
        )
        print(
            "    middle",
            np.median(r["trend"][:, 0], 0).round(3),
            "spread",
            r["trend"][:, 0].std(0).round(3),
        )
        print(
            "    level",
            np.median(r["begin"], 0).round(1),
            np.median(r["end"], 0).round(1),
        )
    n = len(years)
    folds = np.arange(n) % CONFIG["folds"] != np.arange(CONFIG["folds"])[:, None]
    scores = dict(
        folds=hidden(years, tops, folds),
        later=hidden(years, tops, (years <= CONFIG["split"])[None]),
    )
    for k, r in scores.items():
        base = r["place"]
        print(
            k,
            {
                q: (
                    round(float(np.median(v - base)), 2),
                    round(float((v > base).mean()), 2),
                )
                for q, v in r.items()
            },
        )
        print(
            "   here", {q: round(float(v[here] - base[here]), 2) for q, v in r.items()}
        )
    out["luck"] = luck(years, tops, found["place"]["trend"][:, 0, 0])
    for k, v in out["luck"].items():
        real, *shuffled = np.sum(v, 0)
        print("luck", k, "real", real.round(3), "shuffled", np.mean(shuffled).round(3))
        print("   ", np.quantile(shuffled, [0.5, 0.95, 1]).round(3), end=" ")
        print("as many", int((np.array(shuffled) >= real).sum()))
    out["judge"] = judge(years, np.random.default_rng(CONFIG["seed"]))
    for way, r in out["judge"].items():
        print(way, round(r["true"], 2))
        for k in ("place", "width", "all"):
            print("   ", k, {q: np.round(v, 2).tolist() for q, v in r[k].items()})
    kept = {f"{k}_{q}": v for k, r in found.items() for q, v in r.items()}
    kept |= {f"{k}_{q}": v for k, r in scores.items() for q, v in r.items()}
    np.savez_compressed(
        HERE / "fits/all_moving.npz", **{k: v.astype("f4") for k, v in kept.items()}
    )
    (HERE / "fits/all_moving.json").write_text(json.dumps(out))
