"""The fits of tutorial 20.1: which leaks an aircraft sees, from two looks minutes apart.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fit_pairs
"""

import json
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from drawing_lots import best_fit, posterior
from jax.flatten_util import ravel_pytree
from jax.scipy.special import log_ndtr, ndtr
from jax.scipy.stats import norm
from looks import CONFIG as LOOKS
from looks import HERE, RANGE, all_looks, between, close_pairs
from scipy import stats

from geobench.tutorials.settings import read_settings

MARKS = HERE.parent / "xev-permian-marks"
sys.path.insert(1, str(MARKS))
from plumes import windy_flights

CONFIG = read_settings(__file__)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(CONFIG["nodes"])
WEIGHTS = WEIGHTS / WEIGHTS.sum()


class Pairs(NamedTuple):
    """Pairs in which a look saw the source. That look stands first, and if both did, one
    whose rate is known."""

    first: np.ndarray  # log-rates, nan where the source was seen but has no rate
    second: np.ndarray
    wind: np.ndarray  # of each look, the logarithm over the reference wind
    wind_too: np.ndarray
    too: np.ndarray  # did the second look see it?


def pair_table(table):
    """All pairs of looks minutes apart, and those in which at least one saw the source."""
    pairs = close_pairs(table)
    pairs = pairs.assign(
        w1=np.log(pairs.wind / LOOKS["reference_wind"]),
        w2=np.log(pairs.wind_next / LOOKS["reference_wind"]),
        m1=np.log(pairs.rate),
        m2=np.log(pairs.rate_next),
    )
    used = pairs[pairs.seen | pairs.seen_next]
    turn = (~used.seen | (used.seen_next & used.m1.isna())).to_numpy()
    m, w = used[["m1", "m2"]].to_numpy(), used[["w1", "w2"]].to_numpy()
    m[turn], w[turn] = m[turn][:, ::-1], w[turn][:, ::-1]
    return pairs, Pairs(*m.T, *w.T, (used.seen & used.seen_next).to_numpy())


def log_seen(q, logs, wind):
    """log p(m, u) = log c + log Φ((log m − h − γ log(u / u₀)) / b)."""
    line = q["half"] + q["power"] * wind
    return jax.nn.log_sigmoid(q["ceiling"]) + log_ndtr(
        (logs - line) / jnp.exp(q["blur"])
    )


def pairs_logp(q, pairs):
    """Two looks at one leak, each of which sees it or not, given that one of them did.

    The two log-rates are normal with the same mean and spread, and as alike as `alike` says.
    A rate that isn't known is summed over.
    """
    mu, sd, alike = q["mu"], jnp.exp(q["spread"]), jnp.tanh(q["alike"])
    rest = sd * jnp.sqrt(1 - alike**2)

    def other(logs):
        return mu + alike * (logs - mu)

    def seen_too(logs, wind):  # the chance that the other look sees it
        line = q["half"] + q["power"] * wind
        wide = jnp.hypot(jnp.exp(q["blur"]), rest)
        return jax.nn.sigmoid(q["ceiling"]) * ndtr((other(logs) - line) / wide)

    weights = jnp.asarray(WEIGHTS)
    leaks = mu + sd * jnp.asarray(NODES)
    one = jnp.exp(log_seen(q, leaks, pairs.wind[:, None]))
    too = seen_too(leaks, pairs.wind_too[:, None])
    known, both = jnp.isfinite(pairs.first), jnp.isfinite(pairs.second)
    m1, m2 = jnp.nan_to_num(pairs.first), jnp.nan_to_num(pairs.second)
    chance = seen_too(m1, pairs.wind_too)
    second = jnp.where(
        both,
        norm.logpdf(m2, other(m1), rest) + log_seen(q, m2, pairs.wind_too),
        jnp.log(jnp.where(pairs.too, chance, 1 - chance)),
    )
    sized = norm.logpdf(m1, mu, sd) + log_seen(q, m1, pairs.wind) + second
    unsized = jnp.log((one * jnp.where(pairs.too[:, None], too, 1 - too)) @ weights)
    at_least_once = 1 - ((1 - one) * (1 - too)) @ weights
    total = (jnp.where(known, sized, unsized) - jnp.log(at_least_once)).sum()
    return total + sum(norm.logpdf(q[k], *v) for k, v in CONFIG["priors"].items())


START = {k: jnp.asarray(float(v[0])) for k, v in CONFIG["priors"].items()}


def law_logp(q, line, logs, wind, moves):
    """The sizes that are seen, when all leaks have one lognormal law and the line is known."""
    mu = q["mu"] + moves * q["shift"] * wind
    sd = jnp.exp(q["spread"])
    half = line["half"] + line["power"] * wind
    share = (mu - half) / jnp.hypot(sd, jnp.exp(line["blur"]))
    sizes = norm.logpdf(logs, mu, sd) + log_seen(line, logs, wind)
    return (
        sizes.sum()
        - (jax.nn.log_sigmoid(line["ceiling"]) + log_ndtr(share)).sum()
        + sum(norm.logpdf(q[k], *v) for k, v in CONFIG["law"].items())
    )


def laws(lines, logs, wind, moves, key):
    """One draw of the law for each draw of the line, which learns nothing from the sizes."""
    x0, by_name = ravel_pytree({k: float(v[0]) for k, v in CONFIG["law"].items()})

    @jax.jit
    def one(line, key):
        def loss(x):
            return -law_logp(by_name(x), line, logs, wind, moves)

        def step(x, _):
            curve = jax.hessian(loss)(x) + CONFIG["newton"]["ridge"] * jnp.eye(len(x))
            move = jnp.linalg.solve(curve, jax.grad(loss)(x))
            sizes = 0.5 ** jnp.arange(CONFIG["newton"]["halvings"])
            tried = jax.vmap(lambda a: loss(x - a * move))(sizes)
            best = jnp.nanargmin(tried)
            return jnp.where(tried[best] < loss(x), x - sizes[best] * move, x), None

        x = jax.lax.scan(step, x0, None, length=CONFIG["newton"]["steps"])[0]
        root = jnp.linalg.cholesky(jnp.linalg.inv(jax.hessian(loss)(x)))
        return by_name(x + root @ jax.random.normal(key, x.shape)), -loss(x)

    keys = jax.random.split(key, len(lines["half"]))
    return jax.lax.map(lambda a: one(*a), (lines, keys), batch_size=CONFIG["batch"])


def through(lines, law, moves, winds):
    """What one law of leaks gives in each wind: shares, the middle size, and sums."""
    grid = np.linspace(*CONFIG["grid"])[:, None]
    step = grid[1, 0] - grid[0, 0]
    small, large = np.log(CONFIG["sizes"][0]), np.log(CONFIG["sizes"][1])
    out = {k: [] for k in ("share", "median", "sum", "share_of_sum", "small", "large")}
    for w in np.log(np.asarray(winds) / LOOKS["reference_wind"]):
        mean = law["mu"] + moves * law["shift"] * w
        leaks = stats.norm.pdf(grid, mean, np.exp(law["spread"])) * step
        chance = np.exp(np.asarray(log_seen(lines, grid, w)))
        seen = leaks * chance
        up = seen.cumsum(0)
        out["share"].append(up[-1])
        out["median"].append(np.exp(grid[(up < 0.5 * up[-1]).sum(0), 0]))
        out["sum"].append((seen * np.exp(grid)).sum(0))
        out["share_of_sum"].append(out["sum"][-1] / (leaks * np.exp(grid)).sum(0))
        out["small"].append((seen * (grid <= small)).sum(0))
        out["large"].append((seen * (grid > large)).sum(0))
    return {k: np.array(v).T for k, v in out.items()}


def by_group(values, edges, seen):
    """How often the other look sees it too, in groups of `values`."""
    group = np.searchsorted(edges, values)
    return [
        dict(looks=int((group == g).sum()), seen=float(seen[group == g].mean()))
        for g in range(len(edges) + 1)
    ]


def made_pairs(truth, pairs, rng):
    """As many pairs as the record has, in the same winds, from a line that is known."""
    winds = np.c_[pairs.wind, pairs.wind_too]
    mu, sd, alike = truth["mu"], np.exp(truth["spread"]), np.tanh(truth["alike"])
    logs, seen = np.empty(winds.shape), np.empty(winds.shape, bool)
    left = np.arange(len(winds))
    while len(left):  # until each has been seen at least once, as in the record
        a = rng.normal(size=(len(left), 2))
        too = alike * a[:, 0] + np.sqrt(1 - alike**2) * a[:, 1]
        logs[left] = mu + sd * np.c_[a[:, 0], too]
        chance = np.exp(np.asarray(log_seen(truth, logs[left], winds[left])))
        seen[left] = rng.random(chance.shape) < chance
        left = left[~seen[left].any(1)]
    logs = np.where(seen, logs, np.nan)
    turn = ~seen[:, 0]  # the look that saw it stands first
    logs[turn], winds[turn] = logs[turn][:, ::-1], winds[turn][:, ::-1]
    return Pairs(*logs.T, *winds.T, seen.all(1))


def study(truth, pairs, rng):
    """Made records with a known line: does the range hold it, and how far off is the middle?"""
    x0, by_name = ravel_pytree(START)

    def loss(x, data):
        return -pairs_logp(by_name(x), data)

    slope = jax.jit(jax.value_and_grad(loss))
    curve = jax.jit(jax.hessian(loss))
    wide = stats.norm.ppf(RANGE[-1])
    known = np.asarray(ravel_pytree(truth)[0])
    off, held = [], []
    for _ in range(CONFIG["made"]):
        data = made_pairs(truth, pairs, rng)
        x, _ = best_fit(slope, x0, data)
        sd = np.sqrt(np.diag(np.linalg.inv(np.asarray(curve(x, data)))))
        off.append(x - known)
        held.append(np.abs(x - known) < wide * sd)
    names = list(by_name(x0))
    return {
        k: dict(
            off=np.quantile([o[i] for o in off], RANGE).tolist(),
            held=float(np.mean([h[i] for h in held])),
        )
        for i, k in enumerate(names)
    }


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    table = all_looks()
    pairs, used = pair_table(table)
    lines, best, worth = posterior(
        lambda q: pairs_logp(q, jax.tree.map(jnp.asarray, used)), START, rng
    )
    chance = np.exp(
        np.asarray(
            log_seen(
                {k: v[:, None, None] for k, v in lines.items()},
                np.log(np.asarray(CONFIG["rates"], float))[:, None],
                np.log(np.asarray(CONFIG["winds"]) / LOOKS["reference_wind"]),
            )
        )
    )
    # each plume of a pair, and whether the other look saw it too
    a = pairs[pairs.seen & np.isfinite(pairs.m1)]
    b = pairs[pairs.seen_next & np.isfinite(pairs.m2)]
    size, blow = np.r_[a.m1, b.m2], np.r_[a.w2, b.w1]
    too = np.r_[a.seen_next, b.seen].astype(float)

    plumes, strips = windy_flights()
    logs = jnp.asarray(np.log(plumes.rate.to_numpy()))
    wind = jnp.asarray(np.log(plumes.wind.to_numpy() / LOOKS["reference_wind"]))
    twice = np.log(CONFIG["winds"][-1] / CONFIG["winds"][0])
    seen = {}
    for name, moves in (("hiding", 0.0), ("moving", 1.0)):
        law, fit = laws(
            {k: jnp.asarray(v) for k, v in lines.items()},
            logs,
            wind,
            moves,
            jax.random.key(CONFIG["seed"]),
        )
        law = {k: np.asarray(v) for k, v in law.items()}
        out = through(lines, law, moves, CONFIG["winds"])
        seen[name] = {k: between(v) for k, v in out.items()} | dict(
            law={k: between(v) for k, v in law.items()},
            best=float(np.median(fit)),
            fewer=between(out["share"][:, 0] / out["share"][:, -1]),
            fewer_small=between(out["small"][:, 0] / out["small"][:, -1]),
            fewer_large=between(out["large"][:, 0] / out["large"][:, -1]),
            sum_slope=between(np.log(out["sum"][:, -1] / out["sum"][:, 0]) / twice),
            size_slope=between(
                np.log(out["median"][:, -1] / out["median"][:, 0]) / twice
            ),
        )
    line, law = (
        {k: v[1] for k, v in q.items()}
        for q in ({k: between(v) for k, v in lines.items()}, seen["hiding"]["law"])
    )
    far = law["mu"] - line["half"] - line["power"] * np.asarray(wind)
    share = stats.norm.cdf(far / np.hypot(np.exp(law["spread"]), np.exp(line["blur"])))
    share = share / (1 + np.exp(-line["ceiling"]))
    before = json.loads((MARKS / "fits/moving_marks.json").read_text())
    old = {k: v[1] for k, v in before["seen"].items() if k.startswith("log_")}
    fit = dict(
        looks=len(table),
        sources=int(table.source.max()) + 1,
        sightings=int(table.seen.sum()),
        pairs=len(pairs),
        counts=[
            int((pairs.seen & pairs.seen_next).sum()),
            int((pairs.seen != pairs.seen_next).sum()),
            int((~pairs.seen & ~pairs.seen_next).sum()),
        ],
        unsized=int(np.isnan(used.first).sum()),  # pairs without any rate
        used=len(used.first),
        gap=float(pairs.gap.median()),
        too=float(too.mean()),
        by_size=by_group(np.exp(size), CONFIG["groups"], too),
        by_wind=by_group(
            np.exp(blow) * LOOKS["reference_wind"], CONFIG["wind_groups"], too
        ),
        line={k: between(v) for k, v in lines.items()},
        half=between(np.exp(lines["half"])),
        ceiling=between(1 / (1 + np.exp(-lines["ceiling"]))),
        alike=between(np.tanh(lines["alike"])),
        # how much two readings of one leak differ, as a factor
        apart=between(
            np.exp(np.exp(lines["spread"]) * np.sqrt(1 - np.tanh(lines["alike"]) ** 2))
        ),
        best={k: float(v) for k, v in best.items()},
        worth=worth,
        chance=[
            [between(chance[:, i, j]) for j in range(chance.shape[2])]
            for i in range(chance.shape[1])
        ],
        seen=seen,
        # the line of 19.2, from the sizes alone: the rate that is seen half of the time
        before=dict(
            half=float(np.exp(old["log_half"]) * LOOKS["reference_wind"]),
            share=before["seen"]["share"],
            sum_slope=before["seen"]["sum_slope"],
            fewer=before["fewer"],
        ),
        record=dict(
            sum_slope=before["sum_slope"],
            pace=[before["pace"]["0"]["slope"], *before["pace"]["0"]["range"]],
            size_slope=before["fits"]["wind"]["slope"][0],
        ),
        some_lines=np.c_[
            [lines[k][: CONFIG["shown"]] for k in ("half", "power", "blur", "ceiling")]
        ].T.tolist(),
        pace=len(plumes) / float(strips.hours.sum()),
        # each plume stands for all the leaks that such a wind hides
        leaks_an_hour=float((1 / share).sum() / strips.hours.sum()),
        made=study(best, used, rng),
    )
    (HERE / "fits/pairs.json").write_text(json.dumps(fit))
    for k, v in fit.items():
        print(k, v)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
