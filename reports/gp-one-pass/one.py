"""One pass in detail: NUTS with two priors, the ridge, and a prior that is flat in centimetres and kilometres.

Writes `fits/one.json` and `fits/one.npz`.
"""

import json
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import model as grid
import numpy as np
import numpyro
import numpyro.distributions as dist
import pyrox_gp as px
from kernellib import Matern
from model import (
    HERE,
    MEAN,
    NOISE,
    PRIORS,
    SIZE,
    WIDTH,
    belief,
    passes,
    quantiles,
    scores,
    share,
)
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


CYCLE = CONFIG["cycle"]
WARMUP, DRAWS, CHAINS = CONFIG["warmup"], CONFIG["draws"], CONFIG["chains"]
numpyro.set_host_device_count(CHAINS)
jax.config.update("jax_enable_x64", True)


def model(x, y, prior):
    mean = numpyro.sample("mean", dist.Normal(0, MEAN))
    size, width, noise = (
        numpyro.sample(k, dist.LogNormal(jnp.log(prior[k][0]), prior[k][1]))
        for k in ("size", "width", "noise")
    )
    sea = px.GPPrior(
        Matern(variance=size**2, lengthscale=width, nu=1.5),
        x[:, None],
        mean_fn=lambda X: mean * jnp.ones(len(X)),
        jitter=0.0,
    )
    px.gp_factor("y", sea, y, noise**2)


if __name__ == "__main__":
    _, x, y, n = next(p for p in passes() if p[0] == CYCLE)
    x, y = x[:n], y[:n]
    log = scores(x, y)
    said, kept = dict(cycle=CYCLE, n=n), {}
    for name, prior in PRIORS.items():
        mcmc = MCMC(
            NUTS(model),
            num_warmup=WARMUP,
            num_samples=DRAWS,
            num_chains=CHAINS,
            progress_bar=False,
        )
        start = time.perf_counter()
        mcmc.run(
            jr.key(CONFIG["seed"]),
            jnp.asarray(x),
            jnp.asarray(y),
            prior,
            extra_fields=("num_steps", "diverging"),
        )
        draws = {
            k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()
        }
        table, extra = summary(draws), mcmc.get_extra_fields()
        p = share(log + belief(prior))
        said[name] = dict(
            seconds=time.perf_counter() - start,
            steps=float(extra["num_steps"].mean()),
            diverging=int(extra["diverging"].sum()),
            ess={k: float(v["n_eff"]) for k, v in table.items()},
            r_hat={k: float(v["r_hat"]) for k, v in table.items()},
        )
        said[name]["nuts"] = {
            k: np.quantile(v, (0.05, 0.5, 0.95)).tolist() for k, v in draws.items()
        }
        said[name]["grid"] = {
            k: quantiles(p.sum(tuple(i for i in range(3) if i != a)), at).tolist()
            for a, (k, at) in enumerate(
                (("size", SIZE), ("width", WIDTH), ("noise", NOISE))
            )
        }
        for k, v in draws.items():
            kept[f"{name}_{k}"] = v[:, ::2].astype("float32")
        print(name, said[name], flush=True)
    # the ridge: for each width, the size with the best score
    profile = log.max(2)
    good = profile.max(0) > log.max() - 2
    ridge = np.log(SIZE[profile.argmax(0)])
    said["slope"] = float(np.polyfit(np.log(WIDTH[good]), ridge[good], 1)[0])
    said["within_2"] = dict(
        width=[float(WIDTH[good].min()), float(WIDTH[good].max())],
        size=[float(np.exp(ridge[good]).min()), float(np.exp(ridge[good]).max())],
    )
    # flat in cm and km: a wider grid of sizes, cut at larger and larger widths
    grid.SIZE, grid.WIDTH, grid.NOISE = (
        np.geomspace(*CONFIG["flat_size"]),
        np.geomspace(*CONFIG["flat_width"]),
        np.geomspace(*CONFIG["flat_noise"]),
    )
    long = (
        grid.scores(x, y)
        + np.log(grid.SIZE)[:, None, None]
        + np.log(grid.WIDTH)[:, None]
        + np.log(grid.NOISE)
    )
    of_width = np.logaddexp.reduce(np.logaddexp.reduce(long, 2), 0)
    said["flat"] = {}
    for end in CONFIG["ends"]:
        p = share(np.where(grid.WIDTH <= end * 1.001, of_width, -np.inf))
        said["flat"][end] = float(
            np.exp(np.interp(0.5, np.cumsum(p) - p / 2, np.log(grid.WIDTH)))
        )
    kept["flat_width"], kept["flat_log"] = grid.WIDTH, of_width - of_width.max()
    print(said["slope"], said["within_2"], said["flat"])
    (HERE / "fits/one.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/one.npz", **kept)
