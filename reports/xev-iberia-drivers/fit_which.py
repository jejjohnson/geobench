"""Tutorial 7.5: which of twenty indices belongs in the GEV of Seville's winter rain? LOO and WAIC against winters that were really left out, and two ways to leak the answer into the score. Writes `fits/which.json`."""

import json

import arviz as az
import jax
import numpy as np
from laws import HERE, each, foreseen, posterior, posteriors, shift, three
from maps import by_month, cell_of, cells
from rain import daily, index_in, lagged, wettest
from scores import hidden_years, standard_ranks

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR, FOLDS, LEAST = CONFIG["prior"], CONFIG["folds"], CONFIG["least"]
WINTERS = np.arange(CONFIG["years"][0], CONFIG["years"][1] + 1)
MANY = len(WINTERS)
KEY = jax.random.PRNGKey(CONFIG["seed"])


def standard(x):
    return (x - x.mean(0)) / x.std(0)


def checked(v, worth):
    """The draws, if they are worth enough independent ones."""
    if not (np.asarray(worth) >= LEAST).all():
        raise RuntimeError(f"The draws of a fit are worth too little: {np.min(worth)}")
    return v


def scores_of(y, x, prior=PRIOR, exact=False):
    """What the fit of all winters says about itself: how well it fits them, WAIC, LOO, and for a check the winters that were really left out."""
    v = checked(*posterior(KEY, y, x, prior=prior, many=CONFIG["draws"]))
    terms = np.asarray(jax.vmap(lambda u: each(u, y, x, shift))(v))  # (draw, winter)
    fitted = foreseen(v, y, x)
    loud = terms.var(0)
    # the draws are independent ones, repeated by their weights: one chain, and no correction for a walk
    kept = az.from_dict({"log_likelihood": {"rain": terms[None]}})
    loo = az.loo(kept, pointwise=True, reff=1.0)
    k = np.asarray(loo.pareto_k)
    out = dict(
        fitted=float(fitted.sum()),
        waic=float((fitted - loud).sum()),
        loo=float(loo.elpd),
        each=np.asarray(loo.elpd_i).tolist(),
        worst=float(np.nanmax(k)),
        poor=int((k > CONFIG["poor"]).sum()),
        loud=int((loud > CONFIG["loud"]).sum()),
        effects=[three(v[:, 1 + j]) for j in range(x.shape[1])],
    )
    if exact:
        how = dict(prior=prior, many=CONFIG["exact"], least=LEAST)
        out["exact"] = float(hidden_years(KEY, y, x[None], MANY, **how)[0])
    return out


def against(a, b):
    """How much better a scores than b, and the standard error of that, from the winters one by one."""
    d = np.array(a["each"]) - np.array(b["each"])
    return dict(gain=float(d.sum()), error=float(d.std(ddof=1) * np.sqrt(len(d))))


def strongest(y, table, many):
    """The columns that follow the maxima best, by their ranks."""
    r = np.abs(standard_ranks(table).T @ standard_ranks(y))
    return np.argsort(-r, kind="stable")[:many]


def fish(records, tables, many):
    """Pick the strongest columns, then score them, for many records: how well the fit of all winters fits, the score on hidden winters if the columns were picked with all winters, and if each fold picked its own. (record, 3)."""
    n = len(records[0])
    part = np.arange(n) % FOLDS
    y, x, w = [], [], []
    for record, table in zip(records, tables, strict=True):
        known = strongest(record, table, many)
        sets = [(known, np.ones(n))]
        for f in range(FOLDS):
            seen = part != f
            own = strongest(record[seen], table[seen], many)
            sets += [(known, seen), (own, seen)]
        y += [record] * len(sets)
        x += [table[:, columns] for columns, _ in sets]
        w += [weight for _, weight in sets]
    x, w = np.array(x), np.array(w, float)
    v = checked(
        *posteriors(
            jax.random.split(KEY, len(x)),
            np.array(y),
            x,
            w,
            prior=PRIOR,
            many=CONFIG["fishing"],
        )
    )
    every = np.array([foreseen(*a) for a in zip(v, y, x, strict=True)])
    every = every.reshape(len(records), 1 + 2 * FOLDS, n)
    hidden = part == np.arange(FOLDS)[:, None]  # (fold, winter)
    return np.stack(
        [
            every[:, 0].sum(1),
            (every[:, 1::2] * hidden).sum((1, 2)),
            (every[:, 2::2] * hidden).sum((1, 2)),
        ],
        1,
    )


def fishing(y, table, rng):
    """Fishing in the real winters, and in winters in random order, where there is nothing to find."""
    n = len(y)
    orders = [rng.permutation(n) for _ in range(CONFIG["shuffles"])]
    none = fish([y], [table], 0)[0]
    real, made = [], []
    for many in CONFIG["picks"]:
        real.append((fish([y], [table], many)[0] - none).tolist())
        found = fish([y] * len(orders), [table[o] for o in orders], many) - none
        made.append(
            dict(
                gains=np.round(found, 3).tolist(),
                ranges=three(found),
                fooled=(found > 0).mean(0).tolist(),
            )
        )
    return dict(winters=n, columns=table.shape[1], real=real, made=made)


def next_door(tops):
    """The correlation of a cell with the next one to the east, a mean over the cells that have one."""
    lat, lon = cells()
    links = np.corrcoef(tops.T)
    apart = np.diff(np.unique(lon)).min()
    step = np.isclose(lon[None] - lon[:, None], apart) & np.isclose(
        lat[None], lat[:, None]
    )
    return float(links[step].mean())


def in_space(tops, nao, rng):
    """One law for many cells, with columns that are made up: its score if single values are hidden, and if whole winters are."""
    asked = CONFIG["space"]
    some = (tops / tops.mean(0))[:, :: asked["step"]]
    y = some.ravel()
    winter = np.repeat(np.arange(MANY), some.shape[1])
    parts = [rng.integers(FOLDS, size=len(y)), winter % FOLDS]

    how = dict(prior=PRIOR, many=asked["draws"], least=LEAST)

    def score(x):
        return np.array(
            [
                hidden_years(KEY, y, x[winter][None], FOLDS, year=part, **how)[0]
                for part in parts
            ]
        )

    none = score(np.zeros((MANY, 0)))
    most = max(asked["columns"])
    made = standard(rng.standard_normal((MANY, asked["sets"] * most)))
    made = made.reshape(MANY, asked["sets"], most)
    gains = np.array(
        [
            [score(made[:, i, :q]) - none for i in range(asked["sets"])]
            for q in asked["columns"]
        ]
    )  # (columns, set, way)
    far = np.triu_indices(some.shape[1], 1)
    return dict(
        cells=some.shape[1],
        neighbours=next_door(tops),
        alike=float(np.corrcoef(some.T)[far].mean()),
        columns=asked["columns"],
        gains=np.round(gains, 2).tolist(),
        ranges=[three(g) for g in gains],
        fooled=(gains > 0).mean(1).tolist(),
        nao=(score(nao[:, None]) - none).tolist(),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    rain, when = daily()
    tops = wettest(rain, when, CONFIG["winter"], WINTERS)
    record = tops[:, cell_of(CONFIG["place"])]
    unit = record.mean()
    y = record / unit
    months = by_month("indices").drop(columns=[*CONFIG["left_out"]])
    names = list(months.columns)
    x = np.array([index_in(k, CONFIG["winter"], WINTERS) for k in names]).T
    x = standard(x)
    order = strongest(y, x, len(names))
    names, x = [names[i] for i in order], x[:, order]
    nao = names.index("nao")

    none = scores_of(y, x[:, :0])
    single = [scores_of(y, x[:, [j]]) for j in range(len(names))]
    pairs = [scores_of(y, x[:, [nao, j]]) for j in range(len(names)) if j != nao]
    others = [k for k in names if k != "nao"]
    ladder = [scores_of(y, x[:, :many], exact=True) for many in CONFIG["ladder"]]
    narrow = [
        scores_of(y, x, dict(PRIOR, effect=wide), exact=True)
        for wide in CONFIG["narrow"]
    ]

    lags = np.arange(CONFIG["lags"])
    end = CONFIG["winter"][-1]
    table = np.concatenate(
        [lagged(months[k], end, lags, WINTERS, CONFIG["mean"]) for k in names], 1
    )
    whole = np.isfinite(table).all(1)
    table = standard(table[whole])
    best = strongest(y[whole], table, CONFIG["picks"][-1])

    out = dict(
        years=CONFIG["years"],
        unit=float(unit),
        rain=record.tolist(),
        names=names,
        columns=x.T.tolist(),
        with_nao=np.corrcoef(x.T)[nao].tolist(),
        none=none,
        single=[
            dict(name=k, effect=s["effects"][0], each=s["each"], **against(s, none))
            for k, s in zip(names, single, strict=True)
        ],
        next_to=[
            dict(name=k, effects=s["effects"], **against(s, single[nao]))
            for k, s in zip(others, pairs, strict=True)
        ],
        first_two=against(single[nao], single[names.index("ao")]),
        ladder=[dict(many=m, **s) for m, s in zip(CONFIG["ladder"], ladder)],
        narrow=[dict(wide=m, **s) for m, s in zip(CONFIG["narrow"], narrow)],
        fishing=fishing(y[whole], table, rng),
        caught=[dict(name=names[i // len(lags)], lag=int(i % len(lags))) for i in best],
        space=in_space(tops, x[:, nao], rng),
    )
    (HERE / "fits/which.json").write_text(json.dumps(out, indent=1))
