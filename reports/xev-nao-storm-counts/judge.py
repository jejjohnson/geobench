"""How many winters does it take to see the effect of the NAO? Records are drawn from the fitted rate, with and without a cause that the model doesn't know. Writes `fits/judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from lows import CONFIG as KEPT
from lows import ENDS, HERE, MONTHS, columns, fit_rate, months
from scipy import stats

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/fit.json").read_text())
    beta = np.array(fit["places"][CONFIG["place"]]["coefficients"]["mean"])
    rng, table, k = np.random.default_rng(CONFIG["seed"]), months(), len(MONTHS)
    truth, z, out = (
        beta[k],
        stats.norm.ppf(ENDS[2]),
        dict(effect=float(np.exp(beta[k]))),
    )
    first, last = KEPT["winters"]
    for hidden in CONFIG["hidden"]:
        out[str(hidden)] = {}
        for winters in CONFIG["winters"]:
            shape = (CONFIG["records"], winters * k)
            # a stretch of winters that did happen, so that the NAO is as persistent as it is
            starts = rng.integers(first, last - winters + 2, CONFIG["records"])
            x = np.stack(
                [
                    columns(table[table.winter.between(s, s + winters - 1)], ["nao"])
                    for s in starts
                ]
            )
            # the hidden cause leaves the mean rate as it is
            noise = hidden * rng.standard_normal(shape) - hidden**2 / 2
            n = rng.poisson(np.exp(x @ beta + noise)).astype(float)
            means, covs = jax.vmap(fit_rate)(jnp.asarray(x), jnp.asarray(n))
            found, sds = np.asarray(means[:, k]), np.sqrt(np.asarray(covs[:, k, k]))
            low, high = found - z * sds, found + z * sds
            out[str(hidden)][str(winters)] = dict(
                inside=float(((low <= truth) & (truth <= high)).mean()),
                error=float(rms(found - truth)),
                # the whole range on the right side of no effect
                seen=float(((low > 0) if truth > 0 else (high < 0)).mean()),
                effect=np.exp(np.quantile(found, ENDS)).tolist(),
            )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
