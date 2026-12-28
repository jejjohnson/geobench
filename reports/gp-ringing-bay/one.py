"""The first twelve hours after the tsunami of Chile: the landscape over two periods, NUTS, and the best of n starts.

Writes `fits/one.json` and `fits/one.npz`. Needs `fits/chile.json`.
"""

import json
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from model import HERE, SEEN, log_joint, start, windows
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


PERIODS, SIZES = np.geomspace(*CONFIG["periods"]), CONFIG["sizes"]  # minutes, cm
# short, since every step solves with 120 readings up to 64 times
CHAINS, WARMUP, DRAWS, DEPTH = (
    CONFIG[k] for k in ("chains", "warmup", "draws", "depth")
)


if __name__ == "__main__":
    t, y = 0.1 * jnp.arange(SEEN), jnp.asarray(windows()[0][2])
    top = max(
        json.loads((HERE / "fits/chile.json").read_text())[0]["tops"],
        key=lambda q: q["top"],
    )
    said, kept = {}, dict(periods=PERIODS)
    score = jax.jit(jax.vmap(lambda p: sum(log_joint(p, t, y))))
    third = top["period"][2], top["size"][2]
    fixed = dict(memory=np.log(top["memory"]), noise=np.log(top["noise"]))

    def many(period, size):
        """The score of a table of settings, 500 at a time, with memory and noise as at the best top."""
        out = []
        for a in range(0, len(period), 500):
            P, S = np.log(period[a : a + 500]), np.log(size[a : a + 500])
            out.append(
                np.asarray(
                    score(
                        dict(period=P, size=S)
                        | {k: np.full(len(P), v) for k, v in fixed.items()}
                    )
                )
            )
        return np.concatenate(out)

    # two periods move, the third swing stays at the hour; the sizes are the best of nine pairs
    i, j = np.tril_indices(len(PERIODS))
    best = np.full(len(i), -np.inf)
    for a in SIZES:
        for b in SIZES:
            period = np.column_stack(
                [PERIODS[i], PERIODS[j], np.full(len(i), third[0])]
            )
            size = np.column_stack(
                [np.full(len(i), a), np.full(len(i), b), np.full(len(i), third[1])]
            )
            best = np.maximum(best, many(period, size))
    land = np.empty((len(PERIODS),) * 2)
    land[i, j] = land[j, i] = best
    kept["land"] = land.astype("float32")
    print("landscape done", flush=True)

    mcmc = MCMC(
        NUTS(potential_fn=lambda p: -sum(log_joint(p, t, y)), max_tree_depth=DEPTH),
        num_warmup=WARMUP,
        num_samples=DRAWS,
        num_chains=CHAINS,
        chain_method="vectorized",
        progress_bar=False,
    )
    begin = time.perf_counter()
    mcmc.run(
        jr.key(CONFIG["seed"]),
        init_params=jax.vmap(start)(jr.split(jr.key(CONFIG["seed_starts"]), CHAINS)),
        extra_fields=("num_steps", "potential_energy", "diverging"),
    )
    draws, extra = (
        mcmc.get_samples(group_by_chain=True),
        mcmc.get_extra_fields(group_by_chain=True),
    )
    ordered = np.sort(np.exp(np.asarray(draws["period"])), -1)
    table = summary({"period": ordered})["period"]
    said["nuts"] = dict(
        seconds=time.perf_counter() - begin,
        steps=float(extra["num_steps"].mean()),
        diverging=int(extra["diverging"].sum()),
        r_hat=np.asarray(table["r_hat"]).tolist(),
        ess=np.asarray(table["n_eff"]).tolist(),
        middle=np.median(ordered, 1).tolist(),
        score=(-np.asarray(extra["potential_energy"]).mean(1)).tolist(),
    )
    kept["nuts"] = ordered.astype("float32")
    print(said["nuts"])
    (HERE / "fits/one.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/one.npz", **kept)
