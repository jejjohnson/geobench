"""One storm crosses many cells, so the cells don't see independent days. How much wider do the error bars have to be?

    pixi run dvc repro reports/gp-lightning-days/dvc.yaml:breaks

The days of a month are drawn again with replacement, the whole map of a day at once, and the map is fitted to each such
month at the same settings. The spread of the middles is what the month really knows.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pyrox_lgm as lgm
from argminax.solve import laplace_mode
from model import HERE, SEED, counts, day, on_the_map, record

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


z = record()
DRAWS = CONFIG["draws"]

if __name__ == "__main__":
    fitted, out = json.loads((HERE / "fits/maps.json").read_text()), {}
    home = z["pads"][0] * len(z["lon"]) + z["pads"][1]
    for name, month in dict(august=8, january=1).items():
        days = slice(day(2021, month), day(2021, month + 1))
        maps = (
            z["struck"][days][z["seen"][days]].reshape(-1, len(z["km"])).astype(float)
        )
        model = on_the_map(z["km"])
        prior, theta = (
            lgm.LGMPrior(model.components),
            {
                "field.range_sigma": jnp.asarray(
                    fitted[name]["inla"]["one_gaussian"]["mode"]
                )
            },
        )
        table = counts(z["km"], maps.sum(0), len(maps))
        A = prior.projector(table)

        shift, latent = jnp.asarray(table["offset"]), prior.latent_prior(theta)

        def middle(k, step, latent=latent, table=table, A=A, shift=shift, model=model):
            likelihood = model.likelihood.build(k, {}, table)
            r = laplace_mode(
                latent,
                likelihood,
                projector=A,
                offset=shift,
                damping=step,
                max_iter=200,
            )
            return A.mv(r.mode), r.converged

        middle = jax.jit(middle, static_argnums=1)
        r = prior.condition_nongauss(theta, model.likelihood, table, projector=A)
        assert bool(r.converged)
        _, var = r.predict(table, projector=A)
        rng, again, settled = np.random.default_rng(SEED), [], {1.0: 0, 0.5: 0}
        for _ in range(DRAWS):
            k = jnp.asarray(maps[rng.integers(0, len(maps), len(maps))].sum(0))
            for step in settled:
                f, ok = middle(k, step)
                settled[step] += int(ok)
            assert bool(ok), "half steps didn't settle"
            again.append(np.asarray(f))
        spread = np.stack(again).std(0)
        said = np.sqrt(np.asarray(var))
        out[name] = dict(
            pads_said=float(said[home]),
            pads_days=float(spread[home]),
            ratio=float(np.median(spread / said)),
            high=float(np.quantile(spread / said, 0.9)),
        )
        # the day with the most cells, and how many days would explain the spread
        out[name] |= dict(
            most_cells=int(maps.sum(1).max()),
            quiet_days=int((maps.sum(1) < 20).sum()),
            full_steps=settled[1.0],
            half_steps=settled[0.5],
            draws=DRAWS,
        )
        print(name, out[name], flush=True)
    (HERE / "fits/breaks.json").write_text(json.dumps(out, indent=1) + "\n")
