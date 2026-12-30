"""The numbers of tutorial 14.6: one flow on four bases, for the storms of València, and what each says beyond the wettest one.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_heavy_base
"""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import paramax
from flowjax.bijections import Chain, RationalQuadraticSpline, Scale
from flowjax.distributions import Transformed
from jax.flatten_util import ravel_pytree
from numpyro.infer import AIES, MCMC
from peaks import CONFIG as PEAKS, YEARS, line_of, rain, storms
from pyrox_flows import NumpyroBase, flow_to_numpyro
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.primitives import gpd_log_survival
from together import HERE, range_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
END = CONFIG["spline"]["end"]
jax.config.update("jax_enable_x64", True)

BASES = dict(
    half_normal=lambda v: dist.HalfNormal(1.0),
    exponential=lambda v: dist.Exponential(1.0),
    lognormal=lambda v: dist.LogNormal(0.0, 1.0),
    pareto=lambda v: GeneralizedParetoDistribution(scale=1.0, concentration=v),
)


def parts(knots):
    """A straight spline: its numbers in one row, how to shape them back, and the rest."""
    spline = RationalQuadraticSpline(knots=knots, interval=(0, END))
    numbers, rest = eqx.partition(spline, eqx.is_inexact_array)
    return *ravel_pytree(numbers), rest


SPLINE = parts(CONFIG["spline"]["knots"])


def flow(name, bend, scale, shape=0.0, spline=SPLINE):
    """excess = scale × spline(base). The spline bends the values between 0 and its end, where its slope is 1, and leaves larger ones alone."""
    straight, shaped, rest = spline
    spline = paramax.unwrap(eqx.combine(shaped(straight.at[:-1].add(bend)), rest))
    return Transformed(
        NumpyroBase(dist=BASES[name](shape)), Chain([spline, Scale(scale)])
    )


def model(name, excess):
    """A flow whose numbers have priors: a straight spline, and the scale and shape of chapter 5."""
    prior = CONFIG["prior"]
    bend = numpyro.sample(
        "bend", dist.Normal(0, prior["bend"]).expand([len(SPLINE[0]) - 1]).to_event(1)
    )
    scale = numpyro.sample("scale", dist.HalfNormal(prior["scale"]))
    shape = (
        numpyro.sample("shape", dist.Normal(0, prior["shape"]))
        if name == "pareto"
        else 0.0
    )
    law = flow_to_numpyro(flow(name, bend, scale, shape))
    numpyro.sample("excess", law, obs=excess)


def fit(name, excess, key):
    """Draws of a flow's numbers by an ensemble of walkers, which the kinks of a spline don't slow down as they do NUTS."""
    kernel = AIES(
        model,
        moves={
            AIES.DEMove(): 1 - CONFIG["stretch"],
            AIES.StretchMove(): CONFIG["stretch"],
        },
    )
    chain = MCMC(
        kernel, chain_method="vectorized", progress_bar=False, **CONFIG["walkers"]
    )
    chain.run(key, name, jnp.asarray(excess))
    p = chain.get_samples(group_by_chain=True)
    many, steps = p["scale"].shape
    halves = [
        float(np.median(np.log(p["scale"][:, s])))
        for s in (slice(steps // 2), slice(steps // 2, None))
    ]
    p = {k: v.reshape(many * steps, *v.shape[2:]) for k, v in p.items()}
    p.setdefault("shape", jnp.zeros(many * steps))
    return p, halves


def log_density(name, p, x):
    """The log density of each excess under each draw: (draw, excess)."""
    one = lambda b, s, v: flow(name, b, s, v).log_prob(x)
    return jax.lax.map(
        lambda a: one(*a), (p["bend"], p["scale"], p["shape"]), batch_size=200
    )


def beyond(name, p, x, spline=SPLINE):
    """The chance that a storm passes each excess, for each draw."""

    def one(a):
        law = flow(name, *a, spline)
        z = jax.vmap(law.bijection.inverse)(x)
        return jnp.exp(log_tail(name, z, a[2]))

    return jax.lax.map(one, (p["bend"], p["scale"], p["shape"]), batch_size=200)


def log_tail(name, z, shape):
    """log P(Z > z) of a base, exact far out."""
    if name == "half_normal":
        return jnp.log(2) + jax.scipy.stats.norm.logcdf(-z)
    if name == "exponential":
        return -z
    if name == "lognormal":
        return jax.scipy.stats.norm.logcdf(-jnp.log(z))
    return gpd_log_survival(z, 1.0, shape)


def level(x, tail, chance):
    """The excess that each draw passes with this chance, from its tail on a grid of excesses."""
    return np.array(
        [np.interp(-np.log(chance), -np.log(np.maximum(t, 1e-300)), x) for t in tail]
    )


if __name__ == "__main__":
    out = {}
    days = rain()
    line = float(line_of(days))
    peaks, place = storms(days, line)
    excess = peaks - line
    year = days.time.dt.year.values[place]
    first, last = PEAKS["years"]
    rate = len(excess) / YEARS
    x = np.geomspace(0.5, CONFIG["highest"], 400)
    periods = np.geomspace(*CONFIG["periods"])
    order = np.sort(excess)[::-1]
    out.update(
        line=line,
        rate=rate,
        storms=np.round(peaks, 1).tolist(),
        years=year.tolist(),
        excess=x.tolist(),
        periods=periods.tolist(),
    )
    block = (year - first) // CONFIG["together"]
    weights = np.random.default_rng(CONFIG["seed"]).multinomial(
        YEARS, np.full(YEARS, 1 / YEARS), CONFIG["redrawn"]
    )

    def told(v):
        return [float(np.median(v)), *range_of(v).tolist()]

    for k, name in enumerate(BASES):
        key = jax.random.key(CONFIG["seed"] + k)
        p, halves = fit(name, excess, key)
        tail = np.asarray(beyond(name, p, jnp.asarray(x)))
        hidden = np.zeros(len(excess))
        for b in np.unique(block):
            q, _ = fit(name, excess[block != b], jax.random.fold_in(key, b))
            ld = log_density(name, q, jnp.asarray(excess[block == b]))
            hidden[block == b] = np.asarray(
                jax.scipy.special.logsumexp(ld, 0) - np.log(len(ld))
            )
        largest = np.asarray(beyond(name, p, jnp.asarray(order[:1])))[:, 0]
        out[name] = dict(
            halves=halves,
            score=float(hidden.sum()),
            each=np.round(hidden, 4).tolist(),
            asked=[
                told(level(x, tail, 1 / (rate * T)) + line) for T in CONFIG["asked"]
            ],
            largest=told(1 / (rate * largest)),
            shape=told(np.asarray(p["shape"])),
            end=told(np.asarray(p["scale"]) * END + line),
            above_end=float(
                (excess[:, None] > np.asarray(p["scale"]) * END).sum(0).mean()
            ),
            curve=np.round(
                [told(level(x, tail, 1 / (rate * T)) + line) for T in periods], 1
            ).tolist(),
        )
        print(
            name,
            {k: v for k, v in out[name].items() if k not in ("curve", "each")},
            flush=True,
        )
    lead = np.array(out["pareto"]["each"])
    for name in BASES:
        gain = np.bincount(year - first, np.array(out[name]["each"]) - lead, YEARS)
        out[name]["ahead"] = range_of(weights @ gain).tolist()
        print(name, out[name]["score"], out[name]["ahead"])
    (HERE / "fits/heavy_base.json").write_text(json.dumps(out))
