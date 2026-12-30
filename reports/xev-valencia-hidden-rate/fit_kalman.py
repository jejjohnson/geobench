"""Two hidden curves behind the days with rain in each month of València, one fast and one slow, followed by a Kalman filter: the fits, their scores on hidden years, and how much is lost with a Gaussian in place of what a count says. Writes `fits/kalman.json`.

pixi run dvc repro reports/xev-valencia-hidden-rate/dvc.yaml:fit_kalman
"""

import json
from functools import partial

import hidden
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from months import (
    CURVES,
    base,
    conditioned,
    log_evidence,
    log_prior,
    made,
    monthly,
    numbers_of,
    on_a_grid,
    one_pass,
    start,
)
from pyrox.likelihoods import DistLikelihood
from pyrox_ssm import (
    ExpectationPropagationMarkov,
    LaplaceMarkovInference,
    MarkovGPPrior,
    MaternSDE,
)
from rain import season, triple
from scipy.optimize import minimize
from scipy.special import logsumexp

from geobench.tutorials.runs import median_seconds, run_jobs
from geobench.tutorials.settings import read_settings
from geobench.tutorials.weighted import weighted_draws


CONFIG = read_settings(__file__)
WAYS = {
    "ep": ExpectationPropagationMarkov(evidence="ep"),
    "laplace": LaplaceMarkovInference(),
}


def fitted(model, seen):
    """Draws of the numbers of a model that are searched, from the seen years or from all of them, and what each draw says about the hidden ones."""
    _, count, waves, part, late = monthly()
    known = ~late if seen else np.ones(len(late), bool)
    data = count, waves, part

    @jax.jit
    def lost(q):
        return -log_prior(model, q) - log_evidence(model, q, *data, known)

    both = jax.jit(jax.value_and_grad(lost))
    top = minimize(
        lambda q: [np.asarray(v) for v in both(q)],
        start(model),
        jac=True,
        method="L-BFGS-B",
    ).x
    # EP stops when it hardly moves, so second differences need steps that are not tiny
    size, step = len(top), CONFIG["bend"]["step"] * np.eye(len(top))
    slopes = [np.asarray(both(top + d)[1] - both(top - d)[1]) for d in step]
    bend = np.stack(slopes) / (2 * CONFIG["bend"]["step"])
    draws, worth = weighted_draws(
        lambda qs: np.array([-float(lost(q)) for q in qs]),
        top,
        np.linalg.inv((bend + bend.T) / 2 + CONFIG["bend"]["ridge"] * np.eye(size)),
        np.random.default_rng(CONFIG["seed"]),
        **CONFIG["draws"],
    )
    out = dict(draws=draws, worth=worth)
    if seen:
        evidence = jax.jit(partial(log_evidence, model))
        every = np.ones(len(late), bool)
        some = draws[: CONFIG["scored"]]
        gains = [
            float(evidence(q, *data, every) - evidence(q, *data, known)) for q in some
        ]
        out["hidden"] = float(logsumexp(gains) - np.log(len(gains)))
    return out


def constant(count, part, late):
    """The log-probability of the hidden months under one rate for all of them."""
    rate = count[~late].sum() / np.exp(part[~late]).sum()
    law = dist.Poisson(rate * np.exp(part))
    return float(law.log_prob(count)[late].sum())


def curves(draws, data):
    """The fast and the slow curve of each month given all counts, and the whole rate over the measured days, in ranges over the draws of the numbers."""
    rng, count = np.random.default_rng(CONFIG["seed"]), data[0]
    every = np.ones(len(count), bool)

    @jax.jit
    def parts(q):
        numbers = numbers_of("both", q)
        found = conditioned(numbers, *data, every)
        # what each month says, as a reading with a Gaussian error
        noise = 1 / found.site_nat2
        means, covs, *_ = found.prior.smooth(found.site_nat1 * noise, noise)
        return means, covs, base(numbers, *data[1:])

    fast, slow, rate, calm = [], [], [], []
    for q in draws[: CONFIG["drawn"]]:
        means, covs, still = (np.asarray(v) for v in parts(q))
        roots = np.linalg.cholesky(covs + 1e-12 * np.eye(2))
        two = means + np.einsum("tij,tj->ti", roots, rng.normal(size=means.shape))
        fast.append(two[:, 0])
        slow.append(two[:, 1])
        rate.append(np.exp(still + two.sum(1)))
        level, beta, *_ = numbers_of("both", q)
        calm.append(np.exp(level + data[1] @ beta + data[2]))
    out = {}
    for name, values in dict(fast=fast, slow=slow, rate=rate).items():
        out[name] = np.quantile(values, (0.5, 0.05, 0.95), axis=0).tolist()
    out["season"] = np.median(calm, 0).tolist()
    out["rising"] = np.mean(np.array(slow) > 0, 0).tolist()
    return out


def spread(count, expected):
    """Variance of the counts over their mean in windows of so many months, without the season."""
    out = []
    for size in CONFIG["windows"]:
        many = len(count) // size
        sums = (count - expected)[: many * size].reshape(many, size).sum(1)
        out.append(float((sums**2).mean() / expected.mean() / size))
    return out


def days(peak):
    """The log-probability of the wet days of 17.1 for some spreads, on its grid and with a Gaussian for each day."""
    rain, wet, there, _ = hidden.record()
    waves, numbers = season(rain.index), hidden.unpacked(jnp.asarray(peak))

    def wet_day(f, _, data):
        rate = jnp.exp(f + data["base"])
        log_odds = jnp.where(
            rate > 1e-6, jnp.log(-jnp.expm1(-rate)) + rate, f + data["base"]
        )
        return dist.Bernoulli(logits=log_odds)

    likelihood, times = DistLikelihood(wet_day), jnp.arange(len(wet), dtype=float)
    high = peak[0]

    @partial(jax.jit, static_argnames="way")
    def with_gaussians(s, way):
        prior = MarkovGPPrior(MaternSDE(s**2, numbers[3], order=0), times)
        still = high - hidden.PRIOR["at"] * s + waves @ numbers[1]
        found = prior.condition_nongauss(
            likelihood,
            jnp.asarray(wet),
            strategy=WAYS[way],
            mask=jnp.asarray(there),
            data=dict(base=still),
        )
        return found.log_marginal_approx

    rows = []
    for s in CONFIG["day_spreads"]:
        args = high - hidden.PRIOR["at"] * s, numbers[1], s, numbers[3]
        exact = float(hidden.day_by_day(*args, waves, wet, there)[0].sum())
        rows.append(
            dict(spread=s, exact=exact)
            | {k: float(with_gaussians(float(s), k)) for k in WAYS}
        )
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    first, count, waves, part, late = monthly()
    data, every = (count, waves, part), np.ones(len(count), bool)
    tasks = [(m, True) for m in CURVES] + [
        (m, False) for m in ("season", "fast", "both")
    ]
    done = dict(zip(tasks, run_jobs(fitted, tasks, cores=CONFIG["cores"]), strict=True))
    still = constant(count, part, late)
    scores = {m: done[m, True]["hidden"] - still for m in CURVES}
    print(scores, {k: round(v["worth"]) for k, v in done.items()}, flush=True)

    # the numbers from the whole record
    draws = done["both", False]["draws"]
    words = ("spread fast", "spread slow", "memory fast", "memory slow")
    # the spreads and memories come last, after the level and the waves
    curved = np.exp(draws[:, -len(words) :]).T
    numbers = {k: triple(v) for k, v in zip(words, curved, strict=True)}
    one = done["fast", False]["draws"]
    alone = {
        k: triple(v)
        for k, v in zip(("spread", "memory"), np.exp(one[:, -2:]).T, strict=True)
    }
    print(numbers, alone, flush=True)

    # how much a Gaussian for each month costs, over the draws
    middle = numbers_of("both", jnp.asarray(np.median(draws, 0)))
    gaps = dict(ep=[], laplace=[], one_pass=[])
    before = jax.jit(lambda n: one_pass(n, *data, every)[4])
    ways = {
        k: jax.jit(lambda n, w=w: conditioned(n, *data, every, w).log_marginal_approx)
        for k, w in WAYS.items()
    }
    for q in draws[:: len(draws) // CONFIG["compared"]]:
        n = numbers_of("both", jnp.asarray(q))
        exact = float(on_a_grid(n, *data, every))
        for k, way in ways.items():
            gaps[k].append(float(way(n)) - exact)
        chance = np.asarray(before(n))[np.arange(len(count)), count.astype(int)]
        gaps["one_pass"].append(float(np.log(chance).sum()) - exact)
    print({k: triple(np.array(v)) for k, v in gaps.items()}, flush=True)

    # what a filter costs with more curves, and a grid
    costs, here = [], (np.arange(len(count)), count.astype(int))
    for many in CONFIG["curves"]:
        n = (
            middle[0],
            middle[1],
            jnp.full(many, CONFIG["timed_spread"]),
            jnp.arange(1.0, many + 1),
        )
        chances = jax.jit(lambda n: jnp.log(one_pass(n, *data, every)[4][here]).sum())
        calls = dict(
            grid=lambda n=n: on_a_grid(n, *data, every),
            filter=lambda n=n, c=chances: c(n),
            ep=lambda n=n: ways["ep"](n),
        )
        costs.append(
            dict(curves=many)
            | {
                k: median_seconds(
                    lambda c=c: c().block_until_ready(), fewest=CONFIG["times"]
                )
                for k, c in calls.items()
            }
        )
        print(costs[-1], flush=True)

    # one step ahead on the hidden months, and made records
    n = numbers_of("both", jnp.asarray(np.median(done["both", True]["draws"], 0)))
    steps = {
        k: np.asarray(v)
        for k, v in zip("mvMVp", one_pass(n, *data, every), strict=True)
    }
    level = np.exp(np.asarray(base(n, waves, part)))
    total, ends = np.cumsum(steps["p"], 1), CONFIG["range"]
    low, high = (total > ends[0]).argmax(1), (total >= ends[1]).argmax(1)
    calm_q = np.median(done["season", True]["draws"], 0)
    calm = np.exp(np.asarray(base(numbers_of("season", calm_q), waves, part)))
    calm_law = dist.Poisson(calm[:, None]).log_prob(np.arange(steps["p"].shape[1]))
    calm_total = np.cumsum(np.exp(calm_law), 1)
    calm_low, calm_high = (
        (calm_total > ends[0]).argmax(1),
        (calm_total >= ends[1]).argmax(1),
    )
    inside = dict(
        both=float(((count >= low) & (count <= high))[late].mean()),
        season=float(((count >= calm_low) & (count <= calm_high))[late].mean()),
    )
    print(inside, flush=True)
    rng = np.random.default_rng(CONFIG["seed"])
    _, beta, *_ = numbers_of("fast", np.median(done["fast", False]["draws"], 0))
    expected = np.exp(np.asarray(waves @ beta + part))
    expected = expected * count.sum() / expected.sum()
    looks = dict(record=spread(count, expected))
    for name in ("season", "fast", "both"):
        chosen = done[name, False]["draws"]
        records = [
            spread(made(numbers_of(name, q), waves, part, rng), expected)
            for q in chosen[rng.integers(len(chosen), size=CONFIG["copies"])]
        ]
        looks[name] = [triple(np.array(v)) for v in zip(*records, strict=True)]
    print(looks, flush=True)

    peak = json.loads((hidden.FITS / "cox.json").read_text())["peak"]
    last = slice(-CONFIG["walk"], None)
    (hidden.FITS / "kalman.json").write_text(
        json.dumps(
            dict(
                scores=scores,
                worth={f"{a} {b}": v["worth"] for (a, b), v in done.items()},
                numbers=numbers,
                alone=alone,
                gaps={k: triple(np.array(v)) for k, v in gaps.items()},
                costs=costs,
                inside=inside,
                looks=looks,
                windows=CONFIG["windows"],
                days=days(peak),
                first=str(first[0].date()),
                count=count.tolist(),
                curves=curves(draws, data),
                walk=dict(
                    first=str(first[last][0].date()),
                    base=np.log(level)[last].tolist(),
                    **{k: steps[k][last].tolist() for k in "mvMV"},
                ),
            )
        )
    )
