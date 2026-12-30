"""The fits of tutorial 10.2: every month of Seville, with a slow state for the climate and a fast one for the weather."""

import json
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np
import pyrox_ssm as pss
from laws import ENDS
from months import (
    UNITS,
    belief,
    climb,
    clock,
    covariance,
    fitted,
    forward,
    nodes,
    record,
    season,
    unpack,
)
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob, gev_survival
from walk import HERE, PERIOD

from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
MODELS = {"season": (0, 0), "slow": (1, 0), "fast": (0, 1), "both": (1, 1)}


def searched(y):
    """The best settings of each model, four searches at a time."""
    with ThreadPoolExecutor(len(MODELS)) as pool:
        ends = pool.map(lambda use: climb(y, CONFIG["begin"], *use), MODELS.values())
        return dict(zip(MODELS, ends, strict=True))


def readings(fit):
    """What each month says about the sum of the states: a value and its error, °C."""
    return fit.site_nat1 / fit.site_nat2, fit.site_nat2**-0.5


def parts(s, fit, times, asked):
    """Mean and variance of the slow state, of the fast one and of both at the times asked for, given all months."""
    value, error = readings(fit)
    gaps, across = times[:, None] - times, asked[:, None] - times
    total = covariance(s, gaps, 0) + covariance(s, gaps, 1) + jnp.diag(error**2)
    root = jnp.linalg.cholesky(total)
    whitened = jax.scipy.linalg.solve_triangular(root, value, lower=True)
    ks = [covariance(s, across, k) for k in (0, 1)]
    out = []
    for k, size in ((ks[0], s.slow), (ks[1], s.fast), (ks[0] + ks[1], None)):
        half = jax.scipy.linalg.solve_triangular(root, k.T, lower=True)
        before = s.slow**2 + s.fast**2 if size is None else size**2
        out.append((half.T @ whitened, before - (half**2).sum(0)))
    return out


def heights(s, noise):
    """The hottest day of a year whose slow state is zero: the height that it passes with a chance of 1 − 1/e, the location of its law, and of 1 / period. The weather of a year is averaged over made-up ones, `noise` (year, month + 1)."""
    waves = clock(12)[1]
    place, scale = season(s, waves)
    keep = jnp.exp(-1 / 12 / s.memory)

    def go(w, z):
        w = keep * w + jnp.sqrt(1 - keep**2) * z
        return w, w

    weather = s.fast * jax.lax.scan(go, noise[:, 0], noise[:, 1:].T)[1].T
    axis = jnp.arange(*CONFIG["axis"])
    passes = lambda x: gev_survival(x, place + weather, scale, s.bend)
    stays = jax.lax.map(lambda x: jnp.exp(jnp.log1p(-passes(x)).sum(1)).mean(), axis)
    return jnp.interp(jnp.array([jnp.exp(-1.0), 1 - 1 / PERIOD]), stays, axis)


def settled(v, y, waves, rng):
    """Draws of the settings, around the best ones, by what the filter says about them."""
    seen = jnp.ones(len(y), bool)

    def score(z):
        at = v + UNITS * z
        return forward(unpack(at), y, seen, waves)[1][0].sum() + belief(at)

    step = 0.05 * np.eye(len(v))
    slope = jax.jit(jax.vmap(jax.grad(score)))(jnp.asarray(np.r_[-step, step]))
    curve = np.asarray(slope[: len(v)] - slope[len(v) :]) / 0.1
    value, turn = np.linalg.eigh((curve + curve.T) / 2)
    many = jax.jit(jax.vmap(score))
    draws, worth = weighted_draws(
        lambda z: np.concatenate(
            [many(jnp.asarray(some)) for some in np.split(z, len(z) // 1000)]
        ),
        np.zeros(len(v)),
        (turn / np.maximum(value, 0.2)) @ turn.T,
        rng,
        proposed=CONFIG["proposed"],
        kept=int(CONFIG["draws"]),
        tails=10.0,
    )
    print("the settings are worth", round(worth), "draws")
    return jnp.asarray(v + UNITS * draws)


def ranges(values):
    """Median and ends, for each column."""
    return np.quantile(np.asarray(values), ENDS, axis=0).T.tolist()


def sampled(s, y, times, waves, rng):
    """The evidence from paths of the states, drawn from the approximation and weighted by the true likelihoods: log p(y) = log Z + log E[∏ p(y | state) / N(reading; state, error²)]."""
    approx = fitted(s, y, times, waves)
    value, error = (np.asarray(v) for v in readings(approx))
    place, scale = season(s, waves)
    gaps = np.asarray(times)[:, None] - np.asarray(times)
    prior = np.asarray(covariance(s, gaps, 0) + covariance(s, gaps, 1))
    total = np.linalg.cholesky(prior + np.diag(error**2))
    half, white = np.linalg.solve(total, prior), np.linalg.solve(total, value)
    middle, spread = half.T @ white, prior - half.T @ half
    root = np.linalg.cholesky(spread + 1e-9 * np.eye(len(y)))
    states_ = middle + rng.normal(size=(int(CONFIG["paths"]), len(y))) @ root.T
    each = np.asarray(gev_log_prob(y, place + states_, scale, s.bend))
    each = np.where(np.isfinite(each), each, -np.inf)
    logs = (each + 0.5 * ((value - states_) / error) ** 2 + np.log(error)).sum(1)
    w = np.exp(logs - logs.max())
    seen = jnp.ones(len(y), bool)
    return dict(
        sampled=float(
            logs.max()
            + np.log(w.mean())
            - 0.5 * white @ white
            - np.log(np.diag(total)).sum()
        ),
        doubt=float(w.std() / w.mean() / len(w) ** 0.5),
        ep=float(approx.log_marginal_approx),
        filter=float(forward(s, y, seen, waves)[1][0].sum()),
    )


def forecasters(y, y_all, waves, many):
    """Settings from the first years only, then month by month through the later ones: log p(month | those before)."""
    out = {}
    for name, v in searched(y[:many]).items():
        s = unpack(jnp.asarray(v))
        _, (score, above, m, v) = forward(s, y_all, jnp.ones(len(y_all), bool), waves)
        out[name] = dict(
            score=np.asarray(score[many:]).tolist(),
            above=np.asarray(above[many:]).tolist(),
        )
    return out


def july(s, y, waves):
    """Turn the June of a year, and see what the July says before it comes."""
    year, line = CONFIG["july"]
    at = (int(year) - FIRST) * 12 + 5
    junes = np.arange(*CONFIG["june"])
    seen = jnp.arange(at + 2) <= at
    place, scale = season(s, waves[: at + 2])
    grid = nodes(CONFIG["july_nodes"])
    shares = jax.nn.softmax(-0.5 * grid**2)

    def one(june, sees):
        z = y[: at + 2].at[at].set(june)
        _, (_, _, m, v) = forward(s, z, seen & sees, waves[: at + 2])
        axis = jnp.arange(*CONFIG["july_axis"])
        spots = place[-1] + m[-1] + jnp.sqrt(v[-1]) * grid
        up = gev_survival(axis[:, None], spots, scale[-1], s.bend) @ shares
        ask = jnp.array([0.5, 0.05, 0.95])
        return jnp.interp(ask, 1 - up, axis), jnp.interp(line, axis, up)

    ends, chance = jax.lax.map(
        lambda j: one(j, jnp.ones(at + 2, bool)), jnp.asarray(junes)
    )
    blind = one(38.0, jnp.arange(at + 2) != at)
    return dict(
        year=int(year),
        line=line,
        june=junes.tolist(),
        july=np.asarray(ends).tolist(),
        chance=np.asarray(chance).tolist(),
        blind=[np.asarray(blind[0]).tolist(), float(blind[1])],
        true=[float(y[at]), float(y[at + 1])],
        usual=float(place[at] + gev_icdf(0.5, 0.0, scale[at], s.bend)),
    )


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    top, whole = record(), record(CONFIG["last"])
    FIRST = int(top.index[0].year)
    y = jnp.asarray(top.to_numpy())
    y_all = jnp.asarray(whole.to_numpy())
    times, waves = clock(len(y))
    months = np.asarray(times)
    out = dict(
        first=FIRST,
        last=int(CONFIG["last"]),
        y=whole.tolist(),
        months=len(y),
        models={},
    )

    best = searched(y)
    for name, v in best.items():
        s = unpack(jnp.asarray(v))
        fit = fitted(s, y, times, waves)
        out["models"][name] = dict(
            evidence=float(fit.log_marginal_approx),
            converged=bool(fit.converged),
            **{k: float(getattr(s, k)) for k in ("bend", "slow", "length", "fast")},
            memory=float(12 * s.memory),
        )
        print(name, {k: round(float(v), 2) for k, v in out["models"][name].items()})
    ways = dict(
        laplace=pss.LaplaceMarkovInference(),
        linear=pss.PosteriorLinearizationMarkov(),
    )
    wild = s._replace(fast=2 * s.fast)
    out["ways"] = {
        k: [
            float(fitted(t, y, times, waves, how).log_marginal_approx)
            for t in (s, wild)
        ]
        for k, how in (dict(ep=None) | ways).items()
    }
    out["ways"]["filter"] = [
        float(forward(t, y, jnp.ones(len(y), bool), waves)[1][0].sum())
        for t in (s, wild)
    ]
    print(out["ways"])

    near = np.random.default_rng(CONFIG["seed"])
    out["exact"] = []
    for far in CONFIG["far"]:
        at = best["both"] + far * UNITS * near.normal(size=len(UNITS))
        out["exact"].append(sampled(unpack(jnp.asarray(at)), y, times, waves, near))
        print("off by", far, out["exact"][-1])

    # the page's curves at the best settings
    place, scale = season(s, waves)
    value, error = readings(fit)
    out["best"] = dict(place=place[:12].tolist(), scale=scale[:12].tolist())
    out["readings"] = dict(value=value.tolist(), error=error.tolist())
    three = parts(s, fit, months, months)
    out["parts"] = {
        k: [np.asarray(m).tolist(), np.sqrt(np.maximum(v_, 0)).tolist()]
        for k, (m, v_) in zip(("slow", "fast", "both"), three, strict=True)
    }

    # with the settings' own doubt
    draws = settled(best["both"], y, waves, rng)
    span = np.arange(FIRST, CONFIG["ahead"] + 1)
    asked = span - FIRST + 0.5
    noise = jnp.asarray(rng.normal(size=(int(CONFIG["chains"]), 13)))

    def one(v):
        s = unpack(v)
        mean, var = parts(s, fitted(s, y, times, waves), months, asked)[0]
        return mean, var, heights(s, noise)

    mean, var, up = (np.asarray(v) for v in jax.lax.map(one, draws))
    some = unpack(draws.T)._asdict()
    some["memory"] *= 12
    out["settings"] = {
        k: ranges(some[k]) for k in ("bend", "slow", "length", "fast", "memory")
    }
    z = rng.normal(size=(int(CONFIG["copies"]), *mean.shape))
    slow = mean + np.sqrt(np.maximum(var, 0)) * z
    lifted = {"slow": 0, "location": up[:, :1], "level": up[:, 1:]}
    out["years"] = span.tolist()
    out |= {k: ranges((slow + v).reshape(-1, len(span))) for k, v in lifted.items()}
    print(out["settings"])
    print(
        {k: [np.round(out[k][i], 2) for i in (0, len(y) // 12 - 1, -1)] for k in lifted}
    )

    many = (int(CONFIG["first_end"]) - FIRST + 1) * 12
    out["ahead"] = forecasters(y, y_all, clock(len(y_all))[1], many)
    base = np.array(out["ahead"]["season"]["score"])
    for k, v_ in out["ahead"].items():
        d = np.array(v_["score"]) - base
        print(
            k, d.sum(), d.std() * len(d) ** 0.5, np.histogram(v_["above"], 5, (0, 1))[0]
        )
    out["july"] = july(s, y, waves)
    print(
        out["july"]["blind"],
        out["july"]["june"][::4],
        out["july"]["july"][::4],
        out["july"]["chance"][::4],
        out["july"]["true"],
        out["july"]["usual"],
    )
    (HERE / "fits/markov_gp.json").write_text(json.dumps(out))
