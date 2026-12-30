"""The fits of tutorial 19.1: when plumes come, how large they are, and what they add up to.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:fit_marks
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from plumes import HERE, flights_of
from pyrox_xtreme.point_processes import constant_mark_distribution
from pyrox_xtreme.point_processes.operators import (
    HomogeneousPoissonProcess,
    MarkedTemporalPointProcess,
)
from scipy import optimize, special, stats

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LAWS = {  # with no plume below zero
    "exponential": stats.expon,
    "gamma": stats.gamma,
    "pareto": stats.genpareto,
    "lognormal": stats.lognorm,
}


def joint_model(times, sizes, hours, pieces=("times", "sizes")):
    """A constant pace and lognormal sizes; `pieces` leaves one half of the data out."""
    (mean, shape), level, spread = CONFIG["priors"].values()
    pace = numpyro.sample("pace", dist.Gamma(shape, shape / mean))
    mu = numpyro.sample("mu", dist.Normal(*level))
    sd = numpyro.sample("sd", dist.HalfNormal(spread))
    process = MarkedTemporalPointProcess(
        ground=HomogeneousPoissonProcess(pace, hours),
        mark_distribution_fn=constant_mark_distribution(dist.LogNormal(mu, sd)),
        history_at_each_event=False,
    )
    mask = jnp.ones(len(times), bool)
    if "times" in pieces:
        numpyro.factor("when", process.ground_log_prob(times, mask))
    if "sizes" in pieces:
        numpyro.factor("how large", process.marks_log_prob(times, sizes, mask))


def sampled(pieces, data):
    """Draws of the pace, the level and the spread."""
    o = CONFIG["nuts"]
    kernel = NUTS(lambda *a: joint_model(*a, pieces=pieces))
    chain = MCMC(
        kernel,
        num_warmup=o["warmup"],
        num_samples=o["draws"],
        num_chains=o["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    chain.run(jax.random.key(o["seed"]), *data)
    draws = chain.get_samples()
    return {k: np.quantile(draws[k], [0.05, 0.5, 0.95]).tolist() for k in draws}


def alike_paces(counts, hours):
    """The shape and the mean of the gamma law of the flights' paces."""

    def loss(q):
        shape, mean = np.exp(q)
        m = mean * hours
        return -np.sum(
            special.gammaln(counts + shape)
            - special.gammaln(shape)
            + shape * np.log(shape / (shape + m))
            + counts * np.log(m / (shape + m))
        )

    return np.exp(
        optimize.minimize(loss, CONFIG["starts"]["paces"], method="Nelder-Mead").x
    )


def alike_levels(logs, flight):
    """The mean level, its spread between flights, and the spread inside one."""
    each = [logs[flight == j] for j in np.unique(flight)]
    n = np.array([len(e) for e in each])
    mean = np.array([e.mean() for e in each])
    inside = sum(((e - e.mean()) ** 2).sum() for e in each)

    def loss(q):
        mu, sd, between = q[0], *np.exp(q[1:])
        v = between**2 + sd**2 / n
        return (
            0.5 * np.sum((mean - mu) ** 2 / v + np.log(v))
            + 0.5 * inside / sd**2
            + (n - 1).sum() * np.log(sd)
        )

    mu, *logs_ = optimize.minimize(
        loss, CONFIG["starts"]["levels"], method="Nelder-Mead"
    ).x
    return mu, *np.exp(logs_)


def flight_sums(plumes, counts, hours, rng):
    """The sum of each flight an hour, and what three models fitted to the others expect."""
    logs, flight = np.log(plumes.rate.to_numpy()), plumes.flight_id.to_numpy()
    B, asked = CONFIG["draws"], np.flatnonzero(hours >= CONFIG["shortest"])
    out = {name: [] for name in ("one", "paces", "both")}
    for j in asked:
        others = flight != j
        rest = np.arange(len(hours)) != j
        pace = rng.gamma(counts[rest].sum(), 1 / hours[rest].sum(), B)
        shape, mean = alike_paces(counts[rest], hours[rest])
        paces = mean * rng.gamma(shape, 1 / shape, B)
        mu, sd = logs[others].mean(), logs[others].std()
        middle, inside, between = alike_levels(logs[others], flight[others])
        for name, of, level, spread in (
            ("one", pace, np.full(B, mu), sd),
            ("paces", paces, np.full(B, mu), sd),
            ("both", paces, rng.normal(middle, between, B), inside),
        ):
            many = rng.poisson(of * hours[j])
            which = np.repeat(np.arange(B), many)
            sizes = np.exp(rng.normal(level[which], spread))
            sums = np.bincount(which, sizes, minlength=B) / hours[j]
            out[name].append(np.quantile(sums, [0.05, 0.5, 0.95]).tolist())
    return asked, out


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    plumes, strips = flights_of("2019")
    rate, flight = plumes.rate.to_numpy(), plumes.flight_id.to_numpy()
    logs, n = np.log(rate), len(rate)
    hours = strips.groupby("flight_id").hours.sum().to_numpy()
    counts, F = np.bincount(flight), len(hours)

    # the two halves of the likelihood, together and one by one
    data = (jnp.asarray(plumes.hour.to_numpy()), jnp.asarray(rate), hours.sum())
    together = sampled(("times", "sizes"), data)
    alone = {
        "pace": sampled(("times",), data)["pace"],
        **{k: sampled(("sizes",), data)[k] for k in ("mu", "sd")},
    }
    pace = counts.sum() / hours.sum()
    halves = {
        "one pace": n * np.log(pace) - n,
        "a pace for each flight": float(np.sum(counts * np.log(counts / hours)) - n),
    }

    # the laws of the sizes, with whole flights hidden
    again = rng.integers(0, F, (CONFIG["redrawn"], F))
    logp = {name: np.zeros(n) for name in LAWS}
    for j in range(F):
        hidden = flight == j
        for name, law in LAWS.items():
            logp[name][hidden] = law.logpdf(
                rate[hidden], *law.fit(rate[~hidden], floc=0)
            )
    laws = {}
    for name, law in LAWS.items():
        gain = np.bincount(flight, logp[name] - logp["exponential"])
        fit = law.fit(rate, floc=0)
        laws[name] = dict(
            fit=[float(v) for v in fit],
            all=float(law.logpdf(rate, *fit).sum()),
            gain=float(gain.sum() / n),
            range=np.quantile(
                gain[again].sum(1) / counts[again].sum(1), [0.05, 0.95]
            ).tolist(),
            above=[float(n * law.sf(v, *fit)) for v in CONFIG["above"]],
            mean=float(law.mean(*fit)),
        )

    # are the sizes of a flight more alike than chance?
    enough = counts >= CONFIG["fewest"]

    def spread_of(values):
        return np.log(np.bincount(flight, values) / counts)[enough].std()

    chance = [spread_of(rng.permutation(rate)) for _ in range(CONFIG["shuffles"])]
    sums = np.bincount(flight, rate)
    means = np.array(
        [np.bincount(flight, rng.permutation(rate)) / counts for _ in chance]
    )
    in_strip = np.bincount(plumes.strip_id, logs) / strips.plumes
    busy = stats.spearmanr(strips.plumes / strips.hours, in_strip)

    asked, expected = flight_sums(plumes, counts, hours, rng)
    real = sums[asked] / hours[asked]
    inside = {
        name: int(sum(lo <= r <= hi for r, (lo, _, hi) in zip(real, q, strict=True)))
        for name, q in expected.items()
    }

    # how few carry the sum, and how sure a mean from a few plumes is
    order = np.sort(rate)[::-1]
    carried = order.cumsum() / order.sum()
    few = {}
    for size in CONFIG["samples"]["sizes"]:
        drawn = rng.choice(rate, (CONFIG["samples"]["copies"], size))
        mean = drawn.mean(1)
        few[size] = dict(
            range=np.quantile(mean, [0.05, 0.5, 0.95]).tolist(),
            low=float((mean < rate.mean()).mean()),
        )
    square = float((rate**2).mean())
    total = sums.sum() / hours.sum()
    fit = dict(
        plumes=n,
        strips=len(strips),
        flights=F,
        hours=float(hours.sum()),
        pace=float(pace),
        together=together,
        alone=alone,
        halves=halves,
        laws=laws,
        found=[int((rate > v).sum()) for v in CONFIG["above"]],
        mean=float(rate.mean()),
        median=float(np.median(rate)),
        carried={s: float(carried[round(s * n) - 1]) for s in CONFIG["shares"]},
        largest_ten=float(carried[9]),
        half=int(np.searchsorted(carried, 0.5) + 1),
        few=few,
        total=float(total),
        total_poisson=float(np.sqrt(n * square) / hours.sum()),
        total_flights=np.quantile(
            sums[again].sum(1) / hours[again].sum(1), [0.05, 0.95]
        ).tolist(),
        from_sizes=1 - rate.mean() ** 2 / square,
        apart=float(spread_of(rate)),
        chance=np.quantile(chance, [0.05, 0.5, 0.95]).tolist(),
        beyond=float(np.mean(np.array(chance) >= spread_of(rate))),
        flight_mean=(sums / counts).tolist(),
        flight_chance=np.quantile(means, [0.05, 0.95], axis=0).tolist(),
        neighbours=float(
            np.corrcoef(*[logs[1:][same := np.diff(flight) == 0], logs[:-1][same]])[
                0, 1
            ]
        ),
        busy=[float(busy.statistic), float(busy.pvalue)],
        between=dict(
            zip(("shape", "pace"), map(float, alike_paces(counts, hours)), strict=True)
        )
        | dict(
            zip(
                ("mu", "sd", "tau"),
                map(float, alike_levels(logs, flight)),
                strict=True,
            )
        ),
        asked=asked.tolist(),
        real=real.tolist(),
        expected=expected,
        inside=inside,
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/marks.json").write_text(json.dumps(fit))
    for k in fit:
        if k not in ("expected", "real", "asked", "flight_mean", "flight_chance"):
            print(k, fit[k])


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
