"""The numbers of tutorial 14.5: normalising flows that learn which yearly maxima come together, against formulas, on hidden years.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_joint_flow
"""

import json

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from fit_max_stable import tops
from flows import density, drawn, pair_flow, stages, train
from pyrox_xtreme.primitives import max_stable_pairwise_log_prob
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from together import (
    CONFIG as TOGETHER,
    HERE,
    YEARS,
    classes,
    pairs,
    range_of,
    ranks,
    redraw,
    stations,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KEY = jr.key(CONFIG["seed"])
jax.config.update("jax_enable_x64", True)


def scores(kind):
    """The normal scores of the yearly maxima at each station, (year, station). A rank says only in which n-th part of all years a year lies, and its place in there is drawn. So the scores have no edge, which a flow would find and be paid for."""
    u = ranks(tops(kind))
    n = np.isfinite(u).sum(0)
    place = np.random.default_rng(CONFIG["seed"]).uniform(size=u.shape)
    return norm.ppf((u * (n + 1) - 1 + place) / n)


def gaussian(z, rho):
    """The log density of the Gaussian copula at normal scores: how much likelier the pair is than two unrelated values."""
    a, b = z[..., 0], z[..., 1]
    s = 1 - rho**2
    return -0.5 * jnp.log(s) - (rho**2 * (a**2 + b**2) - 2 * rho * a * b) / (2 * s)


def husler_reiss(z, gamma):
    """The same of the copula of two places of a Brown–Resnick process, the Hüsler–Reiss copula."""
    f = -1 / jax.scipy.stats.norm.logcdf(z)
    # the unit Fréchet law is a GEV with loc, scale and shape 1
    law, apart = jnp.ones((3, 2)), gamma * (1 - jnp.eye(2))

    def one(f):
        both = max_stable_pairwise_log_prob(f[None], *law, apart, model="brown_resnick")
        return both - (-1 / f - 2 * jnp.log(f)).sum()

    return jax.vmap(one)(f.reshape(-1, 2)).reshape(z.shape[:-1])


def margins(flow, condition=None):
    """What a flow says of each of the two values by itself, the other one summed out: its value at normal scores on a line, and its log density there."""
    line = jnp.linspace(-CONFIG["ends"], CONFIG["ends"], CONFIG["points"])
    step = line[1] - line[0]
    net = jnp.stack(jnp.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    if condition is not None:
        condition = jnp.tile(condition, (len(net), 1))
    ld = density(flow, net, condition).reshape(len(line), -1)
    alone = jnp.stack([jax.nn.logsumexp(ld, 1), jax.nn.logsumexp(ld, 0)])
    p = jnp.exp(alone + jnp.log(step))
    below = (jnp.cumsum(p, 1) - p / 2) / p.sum(1, keepdims=True)
    score = jax.scipy.stats.norm.ppf(jnp.clip(below, 1e-12, 1 - 1e-12))
    value = jnp.stack([jnp.interp(line, s, line) for s in score])
    ld = jnp.stack(
        [
            jnp.interp(v, line, a + jnp.log(step))
            for v, a in zip(value, alone, strict=True)
        ]
    )
    return value, ld


def flow_gain(flow, z, far=None):
    """The same of a flow at normal scores: the density of its copula. Each value goes to where the flow has as many of its own values below. So only the link between the two counts, as for the formulas. `far`, the logarithm of the distance, is one number or one for each row."""
    first, step = -CONFIG["ends"], 2 * CONFIG["ends"] / (CONFIG["points"] - 1)
    at = (z - first) / step
    m = jnp.clip(jnp.floor(at).astype(int), 0, CONFIG["points"] - 2)
    v = at - m
    k = jnp.arange(2)
    if far is None or far.ndim == 0:
        there, alone = margins(flow, None if far is None else far[None])
        on = lambda f: (1 - v) * f[k, m] + v * f[k, m + 1]
        cond = None if far is None else jnp.tile(far, (len(z), 1))
        return density(flow, on(there), cond) - on(alone).sum(-1)
    # a single value's law changes slowly with the distance: some distances, and straight lines between them
    some = jnp.linspace(far.min(), far.max(), CONFIG["between"])
    there, alone = jax.lax.map(lambda c: margins(flow, c[None]), some)
    n = jnp.clip(jnp.searchsorted(some, far) - 1, 0, len(some) - 2)[:, None]
    w = (far[:, None] - some[n]) / (some[1] - some[0])
    on = lambda f: (
        (1 - w) * ((1 - v) * f[n, k, m] + v * f[n, k, m + 1])
        + w * ((1 - v) * f[n + 1, k, m] + v * f[n + 1, k, m + 1])
    )
    ld = jax.lax.map(
        lambda a: density(flow, a[0], a[1][:, None]),
        (on(there)[:, None], far[:, None]),
        batch_size=CONFIG["rows"],
    )
    return ld[:, 0] - on(alone).sum(-1)


FAMILIES = dict(
    gaussian=(jax.jit(gaussian), CONFIG["bounds"]["gaussian"]),
    husler_reiss=(jax.jit(husler_reiss), CONFIG["bounds"]["husler_reiss"]),
)


def best(name, z):
    """The most likely number of a formula."""
    law, ends = FAMILIES[name]
    return minimize_scalar(
        lambda v: -float(law(z, v).mean()), bounds=ends, method="bounded"
    ).x


@jax.jit
def learned(key, z, weight, test):
    """What one flow, trained on one record, says of other years."""
    flow, _ = train(pair_flow(key, CONFIG["flow"]), (z,), weight, CONFIG["flow"])
    return flow_gain(flow, test)


def real(kind, i, j, away, near):
    """All pairs at once: one flow that knows the distance, and formulas whose number follows the distance, scored on years they did not see."""
    z = scores(kind)
    a, b = z[:, i], z[:, j]
    close = away <= CONFIG["reach"]
    both = np.isfinite(a) & np.isfinite(b) & close
    t, p = np.nonzero(both)
    # every pair in both orders, so that the flow learns no difference between them
    zz = np.concatenate(
        [np.stack([a[t, p], b[t, p]], 1), np.stack([b[t, p], a[t, p]], 1)]
    )
    far = np.log(np.concatenate([away[p], away[p]]) / CONFIG["middle"])[:, None]
    year = np.concatenate([t, t])
    fold = (
        np.random.default_rng(CONFIG["seed"]).permutation(len(YEARS)) % CONFIG["folds"]
    )
    zz, far = jnp.asarray(zz), jnp.asarray(far)
    which = np.array(
        [
            np.flatnonzero(near[:, q])[0] if near[:, q].any() else 0
            for q in range(len(i))
        ]
    )

    score = {k: np.zeros(len(year)) for k in ("flow", *FAMILIES)}

    how = CONFIG["shared"]

    def learn(key, weight):
        return train(pair_flow(key, how, 1), (zz, far), weight, how, key)[0]

    @jax.jit
    def fit(key, weight):
        return flow_gain(learn(key, weight), zz, far[:, 0])

    for f in range(CONFIG["folds"]):
        hidden = fold[year] == f
        stop = fold[year] == (f + 1) % CONFIG["folds"]
        weight = jnp.asarray(np.stack([~hidden & ~stop, stop]).astype(float))
        gain = fit(jr.fold_in(KEY, f), weight)
        score["flow"][hidden] = np.asarray(gain)[hidden]
        for name, (law, _) in FAMILIES.items():
            # one number for each class of distances
            for c in range(len(near)):
                mine = which[np.concatenate([p, p])] == c
                v = best(name, zz[np.flatnonzero(mine & ~hidden)])
                at = np.flatnonzero(mine & hidden)
                score[name][at] = np.asarray(law(zz[at], v))
    half = len(t)
    weights = redraw(CONFIG["seed"])
    per = lambda v, m: np.bincount(year[:half][m], v[:half][m], len(YEARS))
    rows = []
    for c in (*range(len(near)), None):
        m = np.ones(half, bool) if c is None else which[p] == c
        n = np.bincount(year[:half][m], minlength=len(YEARS))
        row = dict(pairs=len(np.unique(p[m])))
        base = per(score["gaussian"], m)
        for k, v in score.items():
            v = v[:half] if k != "flow" else 0.5 * (v[:half] + v[half:])
            s = per(v, m)
            row[k] = float(s.sum() / n.sum())
            row[f"{k}_ahead"] = range_of(
                (weights @ (s - base)) / (weights @ n)
            ).tolist()
        rows.append(row)
        print(kind, c, row, flush=True)
    # one flow from all years, to look at
    stop = fold[year] == 0
    weight = jnp.asarray(np.stack([~stop, stop]).astype(float))
    return rows, look(lambda: learn(jr.fold_in(KEY, CONFIG["folds"]), weight))


def look(learn):
    """What a flow that knows the distance looks like: its copula on a grid, how its layers bend a net, and how often the second value passes a level that the first one passes."""
    axis = np.linspace(-CONFIG["edge"], CONFIG["edge"], CONFIG["cells"])
    grid = jnp.asarray(np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2))
    side, many, points = (CONFIG["net"][k] for k in ("side", "lines", "points"))
    lines, fine = np.linspace(-side, side, many), np.linspace(-side, side, points)
    net = np.concatenate(
        [np.stack([np.full(points, v), fine], 1) for v in lines]
        + [np.stack([fine, np.full(points, v)], 1) for v in lines]
    )
    out = dict(axis=axis.tolist(), density=[], net=[], too=[])
    far = [jnp.array([np.log(h / CONFIG["middle"])]) for h in CONFIG["shown"]]

    @jax.jit
    def views():
        # a flow that is trained inside a compiled function cannot leave it
        flow = learn()
        return [
            (
                flow_gain(flow, grid, c[0]),
                stages(flow, jnp.asarray(net), c),
                drawn(flow, jr.fold_in(KEY, n), jnp.tile(c, (CONFIG["draws"], 1))),
            )
            for n, c in enumerate(far)
        ]

    for gain, bent, z in views():
        out["density"].append(np.round(np.asarray(gain), 3).tolist())
        out["net"].append(np.round(np.asarray(bent), 2).tolist())
        z = np.asarray(z)
        # above the flow's own levels, for the same reason as in `flow_gain`
        over = z[:, :, None] > np.quantile(z, CONFIG["levels"], axis=0).T
        out["too"].append((2 * over.all(1).sum(0) / over.sum((0, 1))).tolist())
    print(np.round(out["too"], 2))
    return out


def single(kind, where, i, j, away):
    """Flows and formulas for one pair at a time, on hidden years, at close pairs."""
    z = scores(kind)
    rows = []
    order = np.argsort(away)
    pick = [
        k
        for k in order
        if (np.isfinite(z[:, i[k]]) & np.isfinite(z[:, j[k]])).sum() >= CONFIG["long"]
    ][: CONFIG["pairs"]]
    fold = (
        np.random.default_rng(CONFIG["seed"]).permutation(len(YEARS)) % CONFIG["folds"]
    )
    for k in pick:
        pair = np.nan_to_num(np.stack([z[:, i[k]], z[:, j[k]]], 1))
        seen = (np.isfinite(z[:, i[k]]) & np.isfinite(z[:, j[k]])).astype(float)
        total = {n: 0.0 for n in ("flow", *FAMILIES)}
        for f in range(CONFIG["folds"]):
            hidden, stop = fold == f, fold == (f + 1) % CONFIG["folds"]
            w = jnp.asarray(np.stack([seen * (~hidden & ~stop), seen * stop]))
            gain = learned(jr.fold_in(KEY, f), jnp.asarray(pair), w, jnp.asarray(pair))
            total["flow"] += float((gain * seen * hidden).sum())
            for name, (law, _) in FAMILIES.items():
                v = best(name, jnp.asarray(pair[(seen > 0) & ~hidden]))
                total[name] += float((law(jnp.asarray(pair), v) * seen * hidden).sum())
        rows.append(
            dict(
                a=str(where.name.iloc[i[k]]),
                b=str(where.name.iloc[j[k]]),
                away=float(away[k]),
                years=int(seen.sum()),
                **{n: v / seen.sum() for n, v in total.items()},
            )
        )
        print(kind, rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    where = stations()
    i, j, away = pairs(where)
    near = classes(away)
    out = {}
    for kind in ("heat", "rain"):
        rows, seen = real(kind, i, j, away, near)
        # the Gaussian copula of all pairs in the class of each distance shown
        z = scores(kind)
        rho = []
        for h in CONFIG["shown"]:
            c = near[np.searchsorted(TOGETHER["bins"], h) - 1]
            both = np.stack([z[:, i[c]].ravel(), z[:, j[c]].ravel()], 1)
            rho.append(float(best("gaussian", both[np.isfinite(both).all(1)])))
        out[kind] = dict(
            rho_shown=rho,
            shared=rows,
            look=seen,
            single=single(kind, where, i, j, away),
        )
    (HERE / "fits/joint_flow.json").write_text(json.dumps(out))
