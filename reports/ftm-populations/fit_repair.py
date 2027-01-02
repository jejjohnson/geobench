"""Tutorial 28.3, the way back: from the plumes that a camera saw to the average leak, on
records that we make ourselves."""

import jax
import jax.numpy as jnp
import numpy as np
from grids import cells, draw, log_seen, log_sizes
from machine import RANGE, between, chance, eyes, flights, laser, laws, log_prior, save
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
GRID = cells("wide")


def repair(pool, key):
    """Records of plumes that were seen, by cameras that we know, from a pool of leaks. What
    the fit then says about the average leak, over the true one. Also what you get if you
    just average the readings, and if each counts for all the leaks like it that are missed."""
    n = CONFIG["plumes"]
    prior = log_prior(GRID._asdict(), CONFIG["priors"])
    z = jnp.log(pool)
    true = pool.mean()
    out = []
    for half in CONFIG["halves"]:
        eye = dict(
            half=jnp.log(half),
            power=jnp.array(0.0),
            blur=jnp.log(CONFIG["blur"]),
            ceiling=jnp.array(30.0),
            misread=jnp.log(CONFIG["misread"]),
        )
        sees = chance(eye, z, 0.0)

        def one(key, eye=eye, sees=sees):
            k1, k2, k3 = jax.random.split(key, 3)
            leaks = z[jax.random.categorical(k1, jnp.log(sees), shape=(n,))]
            x = leaks + jnp.exp(eye["misread"]) * jax.random.normal(k2, (n,))
            fit = log_sizes(GRID, eye, x, jnp.zeros(n), jnp.ones(n, bool)) + prior
            fit = fit - log_seen(GRID, eye, jnp.zeros(1), jnp.array([float(n)]))
            m, s, _ = draw(GRID, k3, fit, CONFIG["kept"])
            found = jnp.quantile(jnp.exp(m + jnp.exp(2 * s) / 2), jnp.array(RANGE))
            stands = 1 / jnp.maximum(chance(eye, x, 0.0), CONFIG["least"])
            weighted = (stands * jnp.exp(x)).sum() / stands.sum()
            return found / true, jnp.exp(x).mean() / true, weighted / true

        keys = jax.random.split(key, CONFIG["records"])
        found, raw, weighted = (
            np.asarray(v) for v in jax.lax.map(jax.jit(one), keys, batch_size=10)
        )
        out.append(
            dict(
                half=half,
                share=float(sees.mean()),
                gas=float((sees * pool).sum() / pool.sum()),
                middle=between(found[:, 1]),
                width=np.median(found[:, 2] / found[:, 0]),
                holds=((found[:, 0] < 1) & (found[:, 2] > 1)).mean(),
                raw=between(raw),
                weighted=between(weighted),
            )
        )
    return out


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    k1, k2 = jax.random.split(jax.random.key(CONFIG["seed"]))
    law = laws(eyes(), flights(), k1)
    part = (np.arange(CONFIG["pool"]) + 0.5) / CONFIG["pool"]
    ours = np.exp(
        norm.ppf(part, np.median(law["mu"]), np.median(np.exp(law["spread"])))
    )
    out = {
        k: repair(jnp.asarray(v), k2) for k, v in dict(ours=ours, laser=laser()).items()
    }
    save("repair", dict(laws=out, plumes=CONFIG["plumes"]))
    for name, v in out.items():
        for b in v:
            print(name, {k: np.round(x, 2).tolist() for k, x in b.items()})
