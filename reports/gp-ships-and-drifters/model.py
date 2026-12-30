"""The two records, the model in its three ways, and one run of NUTS."""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pyrox_gp as px
from kernellib import Matern
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


numpyro.set_host_device_count(4)
jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).parent
SHIP, DRIFTER, DAYS = CONFIG["ship"], CONFIG["drifter"], CONFIG["days"]
SETTINGS = "mean", "size", "width", "noise"
# (median, spread of the logarithm); the mean is normal, in °C
PRIOR = CONFIG["prior"]
JITTER = CONFIG["jitter"]


def readings():
    """One reading a day of each kind: the mean of all drifters, and the ship that reported closest to noon."""
    z = np.load(HERE / "data/sea.npz")
    drifters, ships = [], []
    for day in range(1, DAYS + 1):
        today = np.floor(z["day"]) == day
        drifters.append((day + 0.5, z["water"][today & (z["kind"] == DRIFTER)].mean()))
        ship = np.flatnonzero(today & (z["kind"] == SHIP))
        if len(ship):
            one = ship[np.argmin(abs(z["day"][ship] - day - 0.5))]
            ships.append((z["day"][one], z["water"][one]))
    return dict(drifters=np.array(drifters), ships=np.array(ships))


def gp(theta, days):
    kernel = Matern(variance=theta["size"] ** 2, lengthscale=theta["width"], nu=1.5)
    return px.GPPrior(
        kernel,
        days[:, None],
        mean_fn=lambda X: theta["mean"] * jnp.ones(len(X)),
        jitter=JITTER,
    )


def model(way, days, y=None, tails=None):
    """`way` is marginal, centred or noncentred. With `tails`, the noise is Student-t with that many degrees of freedom."""
    theta = {"mean": numpyro.sample("mean", dist.Normal(*PRIOR["mean"]))}
    for name in SETTINGS[1:]:
        middle, spread = PRIOR[name]
        theta[name] = numpyro.sample(name, dist.LogNormal(np.log(middle), spread))
    prior = gp(theta, days)
    if way == "marginal":
        return px.gp_factor("y", prior, y, theta["noise"] ** 2)
    f = px.gp_sample("f", prior, whitened=way == "noncentred")
    noise = (
        dist.Normal(f, theta["noise"])
        if tails is None
        else dist.StudentT(tails, f, theta["noise"])
    )
    return numpyro.sample("y", noise, obs=y)


def sample(way, d, tails=None, warmup=400, draws=400, depth=10, seed=CONFIG["seed"]):
    """Four chains. Returns the draws (chain, draw, ...) and what they cost."""
    days, y = jnp.asarray(d.T)
    nuts = NUTS(model, max_tree_depth=depth)
    mcmc = MCMC(
        nuts, num_warmup=warmup, num_samples=draws, num_chains=4, progress_bar=False
    )
    start = time.perf_counter()
    mcmc.run(jr.key(seed), way, days, y, tails, extra_fields=("num_steps", "diverging"))
    draws = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    seconds = time.perf_counter() - start
    said, extra = summary({k: draws[k] for k in SETTINGS}), mcmc.get_extra_fields()
    ess = {k: float(said[k]["n_eff"]) for k in SETTINGS}
    steps = float(extra["num_steps"].mean())
    cost = dict(
        seconds=seconds,
        steps=steps,
        diverging=int(extra["diverging"].sum()),
        ess=ess,
        r_hat={k: float(said[k]["r_hat"]) for k in SETTINGS},
    )
    cost["per_thousand"] = (
        1000 * min(ess.values()) / (steps * draws["size"].size)
    )  # independent draws for 1,000 gradients
    middle = {k: np.quantile(draws[k], (0.05, 0.5, 0.95)).tolist() for k in SETTINGS}
    print(
        way,
        tails,
        f"{seconds:.0f} s",
        {k: v for k, v in cost.items() if k != "seconds"},
        middle,
        flush=True,
    )
    return draws, cost | dict(middle=middle)


@jax.jit
def curve(theta, days, y, new):
    """Mean and variance of the sea at `new`, for one draw of the settings."""
    return gp(theta, days).condition(y, theta["noise"] ** 2).predict(new[:, None])
