"""All profiles, with the last layer as a regression on 300 random waves, and four things that people do against overfitting.

    pixi run dvc repro reports/gp-two-currents/dvc.yaml:everything

For 200 profiles (exact) and for all (waves): ten networks on the same profiles, stopped when the floats that choose say so
or not at all, with and without a noise that we know, alone and all ten together.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jobs import spread
from model import (
    FEW,
    HERE,
    KNOWN_NOISE,
    ROUNDS,
    WIDTHS,
    Units,
    adam,
    draw,
    evidence_of_waves,
    fit,
    fit_waves,
    nats_each,
    predict,
    predict_waves,
    profiles,
    score,
    start,
    summary,
    waves,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNT, KEEP = (
    CONFIG["count"],
    CONFIG["keep"],
)  # waves, and how often we look during a fit
SMALL, DRAWS, NETS = CONFIG["small"], CONFIG["draws"], CONFIG["nets"]
EXACT_FROM = CONFIG[
    "exact_from"
]  # the exact models take their settings from this many profiles


def load():
    d = profiles()
    units = Units(d)
    return d, units, units.x(d["raw"]), units.y(d["celsius"])


def by_float(d, nats):
    """The average score of each hidden float."""
    number = d["float"][d["hidden"]]
    return [float(nats[number == k].mean()) for k in np.unique(number)]


def nets(task):
    """One network, with its scores along the fit and its forecasts at the best round and at the last."""
    n, draws, seed, kind, c, known = task
    d, units, x, y = load()
    i, noise = draw(d, n, draws), KNOWN_NOISE / units.sd if known else None
    if n == SMALL:
        plain = (
            fit(start("plain"), "plain", x[i], y[i], rounds=FEW)[0]
            if kind == "held"
            else None
        )
        _, _, path = fit(
            start(kind, seed, plain), kind, x[i], y[i], c, noise, keep=KEEP
        )
        ask = lambda p, at: predict(p, kind, x[i], y[i], x[at], c, noise)
        value = lambda p: summary(p, kind, x[i], y[i], units.sd, c, noise)["evidence"]
    else:
        w = waves(COUNT, 2 if kind == "free" else 7)
        plain = (
            fit_waves(start("plain"), "plain", x[i], y[i], w, rounds=FEW)[0]
            if kind == "held"
            else None
        )
        _, _, path = fit_waves(
            start(kind, seed, plain), kind, x[i], y[i], w, c, noise, keep=KEEP
        )
        ask = lambda p, at: predict_waves(p, kind, x[i], y[i], x[at], w, c, noise)
        value = lambda p: (
            float(evidence_of_waves(p, kind, x[i], y[i], w, c, noise)) / len(i)
            - np.log(units.sd)
        )
    rows, said = [], []
    for k in range(KEEP):
        p = jax.tree.map(lambda a, k=k: a[k], path)
        here = [ask(p, d[name]) for name in ("hidden", "choosing")]
        said.append(here)
        rows.append(
            dict(
                round=(k + 1) * ROUNDS // KEEP,
                evidence=float(value(p)),
                **{
                    name: score(*h, y[d[name]], units.sd)
                    for name, h in zip(("hidden", "choosing"), here, strict=True)
                },
            )
        )
    best = int(np.argmax([r["choosing"]["nats"] for r in rows]))
    return dict(
        n=len(i),
        draws=draws,
        seed=seed,
        kind=kind,
        c=c,
        known=known,
        path=rows,
        best=best,
        last=[np.asarray(v).tolist() for v in said[-1][0]],
        stopped=[np.asarray(v).tolist() for v in said[best][0]],
    )


def exact(kind):
    """All profiles without waves: settings from `EXACT_FROM` of them, then one Cholesky factor of all."""
    d, units, x, y = load()
    few, i = draw(d, EXACT_FROM, 0), np.flatnonzero(d["open"])
    p = fit(start(kind), kind, x[few], y[few], rounds=FEW)[0]
    said = predict(p, kind, x[i], y[i], x[d["hidden"]])
    return dict(
        kind=kind,
        n=len(i),
        hidden=score(*said, y[d["hidden"]], units.sd),
        floats=by_float(d, nats_each(*map(np.asarray, said), y[d["hidden"]], units.sd)),
        **summary(p, kind, x[i], y[i], units.sd),
    )


def by_waves(kind):
    d, units, x, y = load()
    i, w = np.flatnonzero(d["open"]), waves(COUNT, 3 if kind == "picked" else 7)
    p = fit_waves(start(kind), kind, x[i], y[i], w, rounds=FEW)[0]
    return dict(
        kind=kind,
        n=len(i),
        evidence=float(evidence_of_waves(p, kind, x[i], y[i], w)) / len(i)
        - float(np.log(units.sd)),
        hidden=score(
            *predict_waves(p, kind, x[i], y[i], x[d["hidden"]], w),
            y[d["hidden"]],
            units.sd,
        ),
    )


def numbers(net, x):
    """The 64 numbers of the last hidden layer, and the output."""
    for W, b in net[:-1]:
        x = jax.nn.relu(x @ W.T + b)
    return x, (x @ net[-1][0].T + net[-1][1])[:, 0]


@jax.jit
def squares(net, x, y):
    return adam(
        jax.value_and_grad(lambda p: 0.5 * jnp.sum((numbers(p["net"], x)[1] - y) ** 2)),
        dict(net=net),
        ROUNDS,
        KEEP,
    )[2]


def on_top(F, y, new):
    """A Bayesian linear regression on the features F, with the best size and noise: its evidence, and the forecast at `new`."""
    low, middle, n = F.mean(0), y.mean(), len(y)
    values, U = np.linalg.eigh((F - low).T @ (F - low))
    values, seen = np.maximum(values, 0), U.T @ ((F - low).T @ (y - middle))
    total, best = ((y - middle) ** 2).sum(), (-np.inf,)
    for r in values[-1] * np.logspace(-9, 1, 81):
        quadratic = (total - (seen**2 / (values + r)).sum()) / r
        log_det = np.log1p(values / r).sum() + n * np.log(r)
        best = max(
            best,
            (
                -0.5 * (n + log_det + n * np.log(2 * np.pi * quadratic / n)),
                r,
                quadratic / n,
            ),
        )
    e, r, v = best
    G = (new - low) @ U
    return (
        e,
        middle + G @ (seen / (values + r)),
        v * r * (1 + (G**2 / (values + r)).sum(1)),
    )


def after(task):
    """First train a network with squares, then put a Gaussian process with a linear kernel on its last hidden layer."""
    n, draws, seed = task
    d, units, x, y = load()
    i = draw(d, n, draws)
    keys = jax.random.split(jax.random.key(seed), 8)
    sizes = (*WIDTHS[:-1], 1)
    path = squares(
        [
            (jax.random.normal(k, (b, a)) / np.sqrt(a), jnp.zeros(b))
            for k, a, b in zip(keys, sizes, sizes[1:])
        ],
        x[i],
        y[i],
    )
    rows = []
    for k in range(KEEP):
        net = jax.tree.map(lambda a, k=k: a[k], path)["net"]
        F = np.asarray(numbers(net, x[i])[0])
        row = dict(round=(k + 1) * ROUNDS // KEEP)
        for name in ("hidden", "choosing"):
            e, mean, variance = on_top(F, y[i], np.asarray(numbers(net, x[d[name]])[0]))
            row |= {
                "evidence": float(e / len(i) - np.log(units.sd)),
                name: score(mean, variance, y[d[name]], units.sd),
            }
        rows.append(row)
    return dict(
        n=len(i),
        draws=draws,
        seed=seed,
        path=rows,
        best=int(np.argmax([r["choosing"]["nats"] for r in rows])),
    )


def together(rows, which, y, sd):
    """The average of the networks' densities, which is what an ensemble says, and its score for each reading."""
    means, variances = (np.array([r[which][k] for r in rows]) for k in (0, 1))
    each = nats_each(means, variances, y, sd)
    mean, spread_ = means.mean(0), variances.mean(0) + means.var(0)
    top = each.max(0)
    nats = top + np.log(np.exp(each - top).mean(0))
    return score(mean, spread_, y, sd) | dict(nats=float(nats.mean())), nats


if __name__ == "__main__":
    d, units, x, y = load()
    everything = int(d["open"].sum())
    tasks = [
        (everything, 0, s, kind, c, known)
        for kind, c in (("free", 0.0), ("held", 0.1))
        for known in (False, True)
        for s in range(NETS if kind == "free" else 1)
    ]
    tasks += [
        (SMALL, k, s, "free", 0.0, known)
        for k in range(DRAWS)
        for known in (False, True)
        for s in range(NETS)
    ]
    found = spread(nets, tasks)
    out = dict(
        rules=[],
        paths=[
            {k: v for k, v in r.items() if k not in ("last", "stopped")} for r in found
        ],
    )
    for n, kind, known, k in sorted(
        {(r["n"], r["kind"], r["known"], r["draws"]) for r in found}
    ):
        rows = [
            r
            for r in found
            if (r["n"], r["kind"], r["known"], r["draws"]) == (n, kind, known, k)
        ]
        for which in ("last", "stopped"):
            alone = [r["path"][-1 if which == "last" else r["best"]] for r in rows]
            middle = {
                w: float(np.median([a["hidden"][w] for a in alone]))
                for w in ("nats", "error", "inside", "bar")
            }
            all_, nats = together(rows, which, y[d["hidden"]], units.sd)
            out["rules"].append(
                dict(
                    n=n,
                    kind=kind,
                    known=known,
                    draws=k,
                    which=which,
                    evidence=float(np.median([a["evidence"] for a in alone])),
                    alone=middle,
                    together=all_,
                    floats=by_float(d, nats),
                )
            )
    out["after"] = spread(
        after,
        [(everything, 0, s) for s in range(NETS)]
        + [(SMALL, k, s) for k in range(DRAWS) for s in range(NETS)],
    )
    out["exact"], out["waves"] = (
        spread(exact, ["plain", "picked"], 2),
        spread(by_waves, ["plain", "picked"], 2),
    )
    (HERE / "fits/everything.json").write_text(json.dumps(out) + "\n")
