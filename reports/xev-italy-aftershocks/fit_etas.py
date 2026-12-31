"""Tutorial 22.3: a ladder of models for when and where the quakes come, fitted to 62 days and scored on the ten hidden months. Writes `fits/etas.json`.

pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml:fit_etas
"""

import json
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
from etas import (
    AREA,
    CONFIG as SHARED,
    HERE,
    LABELS,
    MODELS,
    NAMES,
    SMALLEST,
    all_quakes,
    bends,
    come,
    described,
    fading,
    filled,
    fitted,
    laws,
    loss,
    nearer,
    pairs,
    parts_of,
    share_inside,
    slope_of_sizes,
)
from past_map import fitted_map, log_density
from quakes import DAYS, SEEN

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
LADDER = list(MODELS)[:5]  # the others are for 22.4


def in_nats(model, q, data, rate):
    """For each scored quake the gain over a constant rate that is the same everywhere, in nats: by knowing when, and by knowing where."""
    here, window, expected = (np.asarray(v) for v in parts_of(model, q, data))
    keep, days = data.counts, data.end - data.start
    when = window[keep] - np.log(rate) - (expected - rate * days) / keep.sum()
    return when, here[keep] - window[keep] + np.log(AREA), float(expected)


def by_week(model, q, data, rate):
    """The gain over the constant rate for each week of the scored time, in nats: the logarithms at its quakes, less what the week expects more."""
    here, _, expected = (np.asarray(v) for v in parts_of(model, q, data))
    edges = np.append(
        np.arange(data.start, data.end, CONFIG["bootstrap"]["days"]), data.end
    )
    law = laws(model, jnp.asarray(q), jnp.asarray(data.size))
    came = lambda day: come(model, law, jnp.maximum(day - data.time, 0.0))
    inside = law.children * share_inside(model, law, data.edge) * data.real
    each = [float((inside * (came(v) - came(u))).sum()) for u, v in pairwise(edges)]
    each = np.array(each) + float(law.background) * np.diff(edges)
    if not np.isclose(each.sum(), expected):
        raise RuntimeError("the weeks don't add up")
    logs = here[data.counts] - np.log(rate / AREA)
    week = np.digitize(data.time[data.counts], edges[1:-1])
    return np.bincount(week, logs, len(each)) - (each - rate * np.diff(edges))


def drawn_again(gain, time, rng):
    """The range of a mean gain a quake when the weeks are drawn again, from its sum in each week."""
    cuts = CONFIG["bootstrap"]
    count = np.bincount(((time - SEEN) // cuts["days"]).astype(int), minlength=len(gain))
    pick = rng.integers(len(gain), size=(cuts["draws"], len(gain)))
    means = gain[pick].sum(1) / count[pick].sum(1)
    return np.quantile(means, SHARED["range"]).tolist()


def within_a_year(q, beta):
    """Children within a year: of a quake of each magnitude, and on average over the sizes of Gutenberg and Richter."""
    sizes = np.array(CONFIG["sizes"]) - SMALLEST
    law = laws("etas", jnp.asarray(q), jnp.asarray(sizes))
    share = float(come("etas", law, CONFIG["year"]))
    top = SHARED["largest"] - SMALLEST
    bend = q[4] - beta
    mean = np.exp(q[1]) * beta * np.expm1(bend * top) / bend / -np.expm1(-beta * top)
    return (np.asarray(law.children) * share).tolist(), float(mean * share)


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    quakes = all_quakes()
    hidden = quakes.time >= SEEN
    early, late, year = (
        filled(quakes, 0.0, SEEN),
        filled(quakes, SEEN, DAYS),
        filled(quakes, 0.0, DAYS),
    )
    rate = (~hidden).sum() / SEEN
    beta = slope_of_sizes(quakes.size)

    models, gains, best = {}, {}, {}
    for model in LADDER:
        q, full = fitted(model, early), fitted(model, year)
        when, where, expected = in_nats(model, q, late, rate)
        gains[model], best[model] = by_week(model, q, late, rate), full
        whole = float(loss(full, model, year))
        models[model] = dict(
            when=float(when.mean()),
            where=float(where.mean()),
            total=float((when + where).mean()),
            expected=expected,
            year=whole,
            early=described(model, q),
            numbers=described(model, full),
        )
        print(model, models[model])
    for model in LADDER:
        behind = gains["etas"] - gains[model]
        models[model]["behind"] = drawn_again(behind, quakes.time[hidden], rng)

    # the rival that only knows where the quakes were
    spot = fitted_map(early)
    where = np.asarray(log_density(spot, late))[late.counts] + np.log(AREA)
    when, own, _ = in_nats("etas", fitted("etas", early), late, rate)
    past = dict(
        where=float(where.mean()),
        behind=drawn_again(
            np.bincount(
                ((quakes.time[hidden] - SEEN) // CONFIG["bootstrap"]["days"]).astype(
                    int
                ),
                own - where,
                len(gains["etas"]),
            ),
            quakes.time[hidden],
            rng,
        ),
        numbers=np.exp(spot).tolist(),
    )

    # what the other magnitude of Norcia does
    given = all_quakes(other=False)
    q = fitted("etas", filled(given, 0.0, DAYS))
    when, where, expected = in_nats(
        "etas", fitted("etas", early), filled(given, SEEN, DAYS), rate
    )
    as_given = dict(
        numbers=described("etas", q),
        year=float(loss(q, "etas", filled(given, 0.0, DAYS))),
        total=float((when + where).mean()),
        expected=expected,
    )

    # the numbers of the year, with their ranges
    q, model, cut = best["etas"], "etas", CONFIG["posterior"]
    use = LABELS[model]
    put = lambda free: jnp.asarray(q).at[jnp.array(use)].set(free)
    many = jax.jit(
        lambda free: jax.lax.map(
            lambda f: -loss(put(f), model, year), free, batch_size=cut["batch"]
        )
    )
    spread = np.linalg.inv(np.asarray(bends(q, model, year))[np.ix_(use, use)])
    free, worth = weighted_draws(
        many,
        q[use],
        spread,
        rng,
        proposed=cut["proposed"],
        kept=cut["kept"],
        least=cut["least"],
    )
    draws = np.tile(q, (len(free), 1))
    draws[:, use] = free
    each = [described(model, d) for d in draws]
    sizes, mean = zip(*(within_a_year(d, beta) for d in draws), strict=True)
    ranged = lambda v: np.quantile(v, SHARED["range"], axis=0).tolist()
    ranges = {k: ranged([e[k] for e in each]) for k in each[0]}

    # who is whose child
    law = laws(model, jnp.asarray(q), jnp.asarray(year.size))
    here = np.asarray(pairs(model, law, year)[0])
    n = len(quakes.time)
    base = float(law.background) / AREA
    total = base + here.sum(1)
    share = (here / total[:, None])[:n, :n]
    strong = np.flatnonzero(quakes.size >= CONFIG["strong"][0] - SMALLEST)
    families = [
        dict(
            quake=int(i),
            day=float(quakes.time[i]),
            magnitude=float(quakes.size[i] + SMALLEST),
            alone=float(base / total[i]),
            parents=[
                [int(j), float(share[i, j])]
                for j in np.argsort(-share[i])[: CONFIG["parents"]]
            ],
            children=float(share[:, i].sum()),
            share=np.round(share[:, i], 4).tolist(),
        )
        for i in strong
    ]

    # how old the parents of the hidden quakes are, and how many came after their week began
    age = quakes.time[hidden][:, None] - quakes.time
    began = SEEN + CONFIG["bootstrap"]["days"] * np.floor(
        (quakes.time[hidden] - SEEN) / CONFIG["bootstrap"]["days"]
    )
    parents = dict(
        young=[
            float((share[hidden] * (age < days)).sum(1).mean())
            for days in CONFIG["young"]
        ],
        in_the_week=float(
            (share[hidden] * (quakes.time >= began[:, None])).sum(1).mean()
        ),
    )

    # the curves of the figures
    grid = lambda three: np.geomspace(three[0], three[1], int(three[2]))
    delays, far = grid(CONFIG["sums"]["delays"]), grid(CONFIG["sums"]["kilometres"])
    shown = jnp.asarray(np.array(CONFIG["sizes"]) - SMALLEST)
    curves = {}
    for name in ("library", "etas"):
        law = laws(name, jnp.asarray(best[name]), shown)
        curves[name] = dict(
            when=np.asarray(fading(name, law, delays)).tolist(),
            where=np.asarray(
                nearer(name, law, far[:, None] ** 2, law.wide)
            ).T.tolist(),
        )
    middle, average = within_a_year(q, beta)
    out = dict(
        quakes=n,
        left_out=len(all_quakes(everywhere=True).time) - n,
        seen=int((~hidden).sum()),
        hidden=int(hidden.sum()),
        rate=float(rate),
        b=float(beta / np.log(10)),
        models=models,
        past=past,
        as_given=as_given,
        search=dict(zip(NAMES, map(float, q), strict=True)),
        numbers=ranges,
        effective=worth,
        children=dict(
            sizes=ranged(sizes), mean=ranged(mean), best=middle, average=average
        ),
        alone=float((base / total[:n]).sum()),
        background_a_year=float(np.exp(q[0]) * CONFIG["year"]),
        families=families,
        parents=parents,
        flat=float(rate * (DAYS - SEEN)),
        times=float(
            np.exp(models["etas"]["total"] - (rate * (DAYS - SEEN) - models["etas"]["expected"]) / hidden.sum())
        ),
        curves=dict(delays=delays.tolist(), far=far.tolist(), **curves),
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/etas.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("curves", "models")})
