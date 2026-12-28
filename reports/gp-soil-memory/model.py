"""The record, the model in three fast forms, and one run of NUTS."""

import time
from pathlib import Path

import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pyrox_gauss as pg
import pyrox_ssm as ps
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
# April to September, the days of a year that we use. We fit 2013, and judge with 2014 to 2019
SEASON, YEARS = slice(*CONFIG["season"]), range(*CONFIG["years"])
SETTINGS = "mean", "size", "memory", "noise"
# (median, spread of the logarithm); the mean is normal, in % of the volume; the memory in days
PRIOR = CONFIG["prior"]
KNOWN = CONFIG["known"]  # the noise if we hold it fixed, % of the volume


def soil():
    """Moisture of each depth, and rain, as (year, day): the growing seasons of 2013 to 2019."""
    z = np.load(HERE / "data/soil.npz")
    days = np.datetime64(str(z["first"])) + np.arange(len(z["rain"]))
    years = np.array(
        [
            np.flatnonzero(days == np.datetime64(f"{y}-01-01"))[0]
            for y in YEARS
        ]
    )
    cut = lambda v: np.stack([v[y:][SEASON] for y in years])
    return {
        int(d): cut(v) for d, v in zip(z["depths"], z["moisture"], strict=True)
    }, cut(z["rain"])


def chain(theta, n):
    """The prior of n days as a precision with three diagonals."""
    return gl.ar1_precision(n, jnp.exp(-1 / theta["memory"]), theta["size"] ** -2)


def walk(theta, y, seen):
    """The same number from the state-space form: predict a day, look at the reading, correct, and go on."""
    keep, size2, noise2 = (
        jnp.exp(-1 / theta["memory"]),
        theta["size"] ** 2,
        theta["noise"] ** 2,
    )

    def day(state, today):
        (m, p), (r, o) = state, today
        spread, miss = p + noise2, r - m
        gain = o * p / spread
        ahead = (
            keep * (m + gain * miss),
            keep**2 * (1 - gain) * p + (1 - keep**2) * size2,
        )
        return ahead, -0.5 * o * (miss**2 / spread + jnp.log(2 * jnp.pi * spread))

    return jax.lax.scan(day, (0.0, size2), (y - theta["mean"], 1.0 * seen))[1].sum()


def evidence(theta, y, seen):
    """log p(y | settings) from the precision: only the diagonal changes when the readings come in."""
    before = chain(theta, len(y))
    weight = seen / theta["noise"] ** 2
    after = gl.BlockTriDiag(
        before.diagonal + weight[:, None, None], before.sub_diagonal
    )
    r = y - theta["mean"]
    misfit = jnp.sum(weight * r**2 + seen * jnp.log(2 * jnp.pi * theta["noise"] ** 2))
    return 0.5 * (
        gl.logdet(before)
        - gl.logdet(after)
        + (weight * r) @ gl.solve(after, weight * r)
        - misfit
    )


def field(theta, u):
    """The record from white noise on a circle that is twice as long. Only the first half is used, so the ends don't touch."""
    m = len(u)
    steps = jnp.minimum(jnp.arange(m), m - jnp.arange(m))
    power = jnp.fft.rfft(theta["size"] ** 2 * jnp.exp(-steps / theta["memory"])).real
    return (
        theta["mean"]
        + jnp.fft.irfft(jnp.sqrt(power) * jnp.fft.rfft(u), m)[: m // 2 + 1]
    )


def model(way, y, seen, known=None):
    """`way` is walk, marginal, filter, centred or white. The first three are the same number. With `known`, the noise is not a parameter."""
    theta = {"mean": numpyro.sample("mean", dist.Normal(*PRIOR["mean"]))}
    for name in SETTINGS[1:]:
        middle, spread = PRIOR[name]
        theta[name] = (
            known
            if name == "noise" and known
            else numpyro.sample(name, dist.LogNormal(np.log(middle), spread))
        )
    n = len(y)
    if way in ("walk", "marginal"):
        return numpyro.factor(
            "y", {"walk": walk, "marginal": evidence}[way](theta, y, seen)
        )
    if way == "filter":
        kernel = gi.MaternSDE(
            variance=theta["size"] ** 2, lengthscale=theta["memory"], order=0
        )
        prior = ps.MarkovGPPrior(
            kernel,
            jnp.arange(float(n)),
            mean_fn=lambda t: theta["mean"] * jnp.ones_like(t),
        )
        return ps.markov_gp_factor(
            "y", prior, y, jnp.asarray(theta["noise"]) ** 2, mask=seen
        )
    if way == "centred":
        f = numpyro.sample(
            "f",
            pg.GMRFDistribution(
                gi.GaussianMRF(theta["mean"] * jnp.ones(n), chain(theta, n))
            ),
        )
    else:
        f = field(
            theta,
            numpyro.sample("u", dist.Normal(0, 1).expand([2 * n - 2]).to_event(1)),
        )
    with numpyro.handlers.mask(mask=seen):
        numpyro.sample("y", dist.Normal(f, theta["noise"]), obs=y)


def sample(way, record, known=None, warmup=CONFIG["warmup"], draws=CONFIG["draws"], seed=CONFIG["seed"]):
    """Four chains side by side in one program: the solvers of the chain don't share cores well. Returns the draws of the settings (chain, draw) and what they cost."""
    seen = ~np.isnan(record)
    y = jnp.asarray(np.where(seen, record, 0.0))
    mcmc = MCMC(
        NUTS(model),
        num_warmup=warmup,
        num_samples=draws,
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    start = time.perf_counter()
    mcmc.run(
        jr.key(seed),
        way,
        y,
        jnp.asarray(seen),
        known,
        extra_fields=("num_steps", "diverging"),
    )
    kept = {
        k: np.asarray(v)
        for k, v in mcmc.get_samples(group_by_chain=True).items()
        if k in SETTINGS
    }
    seconds = time.perf_counter() - start
    said, extra = summary(kept), mcmc.get_extra_fields()
    cost = dict(
        seconds=seconds,
        steps=float(extra["num_steps"].mean()),
        diverging=int(extra["diverging"].sum()),
    )
    cost |= dict(
        ess={k: float(v["n_eff"]) for k, v in said.items()},
        r_hat={k: float(v["r_hat"]) for k, v in said.items()},
    )
    cost["middle"] = {
        k: np.quantile(v, (0.05, 0.5, 0.95)).tolist() for k, v in kept.items()
    }
    print(
        way,
        known,
        {
            k: round(v, 1)
            for k, v in cost.items()
            if k in ("seconds", "steps", "diverging")
        },
        *(
            {k: np.round(v, 2).tolist() for k, v in cost[s].items()}
            for s in ("ess", "r_hat", "middle")
        ),
        flush=True,
    )
    return kept, cost
