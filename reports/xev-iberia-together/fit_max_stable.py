"""The numbers of tutorial 14.3: max-stable processes for the yearly maxima of heat and rain at the stations, and made-up networks that say whether the record could come from them.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_max_stable
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import (
    extremal_coefficient,
    max_stable_pairwise_log_prob,
)
from scipy.optimize import least_squares, minimize
from scipy.stats import norm
from storms import brown_resnick, uniform, variogram
from together import (
    CONFIG as TOGETHER,
    HERE,
    YEARS,
    classes,
    days,
    distances,
    pairs,
    range_of,
    ranks,
    season,
    stations,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
Q = np.array(CONFIG["quantiles"])
MODELS = ("brown_resnick", "schlather")
jax.config.update("jax_enable_x64", True)


def tops(kind):
    """The largest value of each year at each station, nan where too many days are missing: the hottest day of summer without its trend, the wettest day of the year."""
    if kind == "heat":
        year, x = season(kind)
    else:
        when, x = days(kind)
        year = when.year.to_numpy()
    out = np.full((len(YEARS), x.shape[1]), np.nan)
    for t, y in enumerate(YEARS):
        now = x[year == y]
        whole = np.isfinite(now).mean(0) >= CONFIG["whole"][kind]
        out[t, whole] = np.nanmax(now[:, whole], 0)
    return out


def pair_param(v, h, model):
    """What a model needs of each pair at this distance: γ(h), or ρ(h) = exp(-(h / λ)^κ)."""
    safe = jnp.where(h > 0, h, 1.0)
    rough = jnp.where(h > 0, (safe / jnp.exp(v[0])) ** (2 * jax.nn.sigmoid(v[1])), 0.0)
    return rough if model == "brown_resnick" else jnp.exp(-rough)


def fitter(h, model):
    """A function that fits the range and the power to a table of maxima."""
    weights = jnp.asarray((h <= CONFIG["reach"]) & (h > 0), float)

    @jax.jit
    def loss(v, y, seen, law):
        param = pair_param(v, h, model)
        total = max_stable_pairwise_log_prob(
            jnp.where(seen, y, law[0]),
            *law,
            param,
            model=model,
            pair_weights=weights,
            mask=seen,
        )
        return -total / seen.sum()

    slope = jax.jit(jax.value_and_grad(loss))
    reach, power = CONFIG["start"][model]
    start = np.array([np.log(reach), np.log(power / (2 - power))])

    def fit(u):
        # ranks on the unit Fréchet scale, which is a GEV with loc, scale and shape 1
        seen = jnp.isfinite(u)
        y = -1 / jnp.log(jnp.where(seen, u, 0.5))
        law = jnp.ones((3, u.shape[1]))
        found = minimize(
            lambda v: tuple(np.asarray(o) for o in slope(v, y, seen, law)),
            start,
            jac=True,
            method="L-BFGS-B",
        )
        v = found.x
        return np.array([np.exp(v[0]), 2 / (1 + np.exp(-v[1])), -found.fun])

    return fit


def shares(u, i, j, near):
    """For each class of distances and each quantile, how often the other station passes it too, and the extremal coefficient of each pair from the mean gap between its ranks (the madogram)."""
    a, b = u[:, i], u[:, j]
    both = np.isfinite(a) & np.isfinite(b)
    n = both.sum(0)
    good = n >= CONFIG["least"]
    gap = 0.5 * np.where(both, np.abs(a - b), 0).sum(0) / np.maximum(n, 1)
    theta = np.where(good, (1 + 2 * gap) / (1 - 2 * gap), np.nan)
    rows = []
    for q in Q:
        with np.errstate(invalid="ignore"):
            pa, pb = (a > q) & both, (b > q) & both
        rows.append([[(pa & pb).sum(0), (pa.sum(0) + pb.sum(0)) / 2]])
    count = np.array(rows)[:, 0]  # (quantile, 2, pair)
    out = [
        count[:, 0][:, c & good].sum(1) / count[:, 1][:, c & good].sum(1) for c in near
    ]
    return np.array(out), theta


def same_day(kind, near, i, j):
    """For each class of distances, in how many of the shared years the largest days of the two stations are at most a day apart."""
    when, x = days(kind)
    if kind == "heat":
        keep = when.month.isin(TOGETHER["summer"])
        when, x = when[keep], season(kind)[1]
    y, day = when.year.to_numpy(), when.dayofyear.to_numpy()
    out = np.full((len(YEARS), x.shape[1]), np.nan)
    for t, now in enumerate(YEARS):
        part = x[y == now]
        whole = np.isfinite(part).mean(0) >= CONFIG["whole"][kind]
        out[t, whole] = day[y == now][np.nanargmax(part[:, whole], 0)]
    gap = np.abs(out[:, i] - out[:, j])
    both = np.isfinite(gap)
    return [float((gap <= 1)[:, c].sum() / both[:, c].sum()) for c in near]


def storms_on_a_line(settings, rng):
    """The storms of a few years along a line, largest first: each one's heights on the unit Fréchet scale, (year, storm, place). A storm has its middle at a random place, and is divided by its own mean, which is exact on a grid (Dombry, Engelke and Oesting, 2016)."""
    x = np.linspace(0, settings["length"], settings["places"])
    gamma = variogram(np.abs(x[:, None] - x), settings["reach"], settings["power"])
    cov = 0.5 * (gamma[:, :1] + gamma[:1] - gamma)[1:, 1:]
    root = np.linalg.cholesky(cov + 1e-10 * np.eye(len(cov)))
    shape = settings["years"], settings["storms"]
    w = np.zeros((*shape, len(x)))
    w[..., 1:] = rng.standard_normal((*shape, len(x) - 1)) @ root.T
    middle = rng.integers(0, len(x), shape)
    storm = np.exp(w - 0.5 * gamma[middle])
    size = 1 / np.cumsum(rng.exponential(size=shape), 1)
    return x, size[..., None] * storm / storm.mean(-1, keepdims=True)


def crowd(u, q):
    """How many stations pass the quantile in each year, as if every year had all of them."""
    seen = np.isfinite(u)
    return (np.where(seen, u, 0) > q).sum(1) * u.shape[1] / seen.sum(1)


def correlation(u, i, j, h):
    """The Gaussian copula of yearly maxima: ρ(h) = exp(-(h / λ)^κ) through the correlations of the normal scores."""
    z = norm.ppf(u)
    a, b = z[:, i], z[:, j]
    both = np.isfinite(a) & np.isfinite(b)
    good = both.sum(0) >= CONFIG["least"]
    a, b = np.where(both, a, np.nan)[:, good], np.where(both, b, np.nan)[:, good]
    a, b = a - np.nanmean(a, 0), b - np.nanmean(b, 0)
    rho = np.nansum(a * b, 0) / np.sqrt(np.nansum(a**2, 0) * np.nansum(b**2, 0))
    curve = lambda v, d: np.exp(-((d / np.exp(v[0])) ** (2 / (1 + np.exp(-v[1])))))
    v = least_squares(
        lambda v: curve(v, h[i, j][good]) - rho, [np.log(CONFIG["scale"]), 0.0]
    ).x
    return [float(np.exp(v[0])), float(2 / (1 + np.exp(-v[1])))], curve(v, h)


if __name__ == "__main__":
    where = stations()
    h = distances(where)
    i, j, away = pairs(where)
    near = classes(away)
    line = np.linspace(1.0, 1000.0, 100)
    out = dict(
        quantiles=Q.tolist(),
        away=np.round(away, 1).tolist(),
        line=line.tolist(),
        rare=list(CONFIG["rare"]),
        crowd=list(CONFIG["crowd"]),
    )
    for k, kind in enumerate(("heat", "rain")):
        rng = np.random.default_rng([CONFIG["seed"], k])
        y = tops(kind)
        u = ranks(y)
        seen = np.isfinite(y)
        share, theta = shares(u, i, j, near)
        now = dict(
            years=int(seen.sum()),
            same=same_day(kind, near, i, j),
            tops=np.round(np.where(seen, y, -99), 2).tolist(),
            share=share.tolist(),
            theta=np.round(np.where(np.isfinite(theta), theta, -1), 3).tolist(),
        )
        # --- the two processes, and their ranges from years drawn again ---
        for model in MODELS:
            fit = fitter(h, model)
            best = fit(u)
            again = np.array(
                [
                    fit(u[rng.integers(0, len(u), len(u))])
                    for _ in range(CONFIG["redrawn"])
                ]
            )
            curve = lambda v, m=model: np.asarray(
                extremal_coefficient(
                    pair_param(
                        jnp.array([np.log(v[0]), np.log(v[1] / (2 - v[1]))]),
                        jnp.asarray(line),
                        m,
                    ),
                    model=m,
                )
            )
            now[model] = dict(
                reach=float(best[0]),
                power=float(best[1]),
                score=float(best[2]),
                range=range_of(again).tolist(),
                theta=curve(best).tolist(),
                theta_range=range_of(np.array([curve(a) for a in again])).tolist(),
            )
            print(kind, model, best, range_of(again).tolist())
        # --- made-up networks with the gaps of the record ---
        gamma = variogram(
            h, now["brown_resnick"]["reach"], now["brown_resnick"]["power"]
        )
        gauss, corr = correlation(u, i, j, h)
        now["gaussian"] = gauss
        size, turn = np.linalg.eigh(corr)
        root = turn * np.sqrt(np.maximum(size, 0))
        many = CONFIG["networks"]
        for name, make in (
            (
                "brown_resnick",
                lambda n, r=rng, g=gamma: uniform(brown_resnick(g, n, r)),
            ),
            (
                "gaussian",
                lambda n, r=rng, m=root: norm.cdf(r.standard_normal((n, len(m))) @ m.T),
            ),
        ):
            fake = make(many * len(y)).reshape(many, *y.shape)
            fake = np.where(seen, fake, np.nan)
            each = np.array([shares(ranks(f), i, j, near)[0] for f in fake])
            crowds = np.array([crowd(ranks(f), CONFIG["passed"]) for f in fake])
            long = make(CONFIG["long"])
            now[f"made_{name}"] = dict(
                share=np.nanmean(each, 0).tolist(),
                range=range_of(each).tolist(),
                # the share of the years with so many stations above their 1-in-10 height
                crowd=[
                    [
                        float(v)
                        for v in (
                            (crowds >= c - 1e-9).mean(),
                            *range_of((crowds >= c - 1e-9).mean(1)),
                        )
                    ]
                    for c in CONFIG["crowd"]
                ],
                # what all stations are worth: P(none passes) = (1 - 1/T)^θ
                worth=[
                    float(np.log((long <= 1 - 1 / T).all(1).mean()) / np.log(1 - 1 / T))
                    for T in CONFIG["rare"]
                ],
                most=[
                    [
                        float(((long > 1 - 1 / T).sum(1) >= c).mean())
                        for c in CONFIG["crowd"]
                    ]
                    for T in CONFIG["rare"]
                ],
            )
        real = crowd(u, CONFIG["passed"])
        now["crowd"] = [float((real >= c - 1e-9).mean()) for c in CONFIG["crowd"]]
        now["by_year"] = np.round(real, 1).tolist()
        print(kind, "share\n", share.round(2))
        for name in ("brown_resnick", "gaussian"):
            m = now[f"made_{name}"]
            print(
                name,
                np.round(m["share"], 2).tolist(),
                "\n",
                np.round(m["range"], 2)[:, -2:].tolist(),
            )
            print(
                "crowd",
                np.round(m["crowd"], 3).tolist(),
                "worth",
                np.round(m["worth"], 1),
                "most",
                np.round(m["most"], 4).tolist(),
            )
        print("real crowd", now["crowd"])
        out[kind] = now
    x, storm = storms_on_a_line(CONFIG["line"], np.random.default_rng(CONFIG["seed"]))
    out["storms"] = dict(x=x.tolist(), heights=np.round(storm, 4).tolist())
    (HERE / "fits/max_stable.json").write_text(json.dumps(out))
