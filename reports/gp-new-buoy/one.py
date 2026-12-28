"""One new buoy in detail: what it borrows, and the group with NUTS.

The new one is 44020 in Nantucket Sound, the odd one out, with a week of readings; eleven neighbours have two weeks.
Writes `fits/one.json` and `fits/one.npz`.
"""

import json
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
from judge import AHEAD, PAST, forecast
from model import (
    ALONE,
    AXES,
    DAY,
    HERE,
    alone,
    belief,
    buoys,
    group,
    quantiles,
    record,
    scores,
    share,
)
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NEW = CONFIG["new"]
OWN = CONFIG["own"] * DAY  # readings of the new buoy
END = PAST + OWN  # when it has them
CHAINS, WARMUP, DRAWS = CONFIG["chains"], CONFIG["warmup"], CONFIG["draws"]
# median, spread of the logarithm: our belief about the spread of the group
SPREAD = CONFIG["spread"]


def group_model(chance):
    """`chance` is (buoys, size, memory, noise): how likely every buoy is on the grid, 1 at its best point. The settings
    of the buoys are summed out on this grid, so only six numbers are left for the sampler."""
    m, s = jnp.array(list(ALONE.values())).T
    centre = numpyro.sample("centre", dist.Normal(jnp.log(m), s).to_event(1))
    # hardly below 0.09, since the grid has steps of 0.11 to 0.16
    spread = numpyro.sample(
        "spread", dist.LogNormal(jnp.log(SPREAD[0]), SPREAD[1]).expand([3]).to_event(1)
    )
    shares = [
        jax.nn.softmax(-0.5 * ((jnp.log(at) - centre[a]) / spread[a]) ** 2)
        for a, at in enumerate(AXES.values())
    ]
    numpyro.factor("y", jnp.log(jnp.einsum("jsmn,s,m,n->j", chance, *shares)).sum())


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    names, _, _, z = buoys()
    new = names.tolist().index(NEW)
    order = [new, *(b for b in range(len(z)) if b != new)]
    y = z[order, END - PAST : END].copy()
    y[0, : PAST - OWN] = np.nan
    t = 3.0 * np.arange(PAST)
    # on the grid
    logs = [scores(*record(row, 0, PAST)) for row in y]
    centre, spread = group(logs[1:])
    ways = dict(
        alone=logs[0] + alone(),
        same=sum(logs) + alone(),
        group=logs[0] + belief(centre, spread),
    )
    said = dict(
        new=NEW, end=END, names=names[order].tolist(), centre=np.exp(centre).tolist(), spread=spread.tolist(),
        ways={k: quantiles(share(v)) for k, v in ways.items()},
        each_alone=[quantiles(share(log + alone())) for log in logs],
        each_group=[quantiles(share(log + belief(centre, spread))) for log in logs],
    )  # fmt: skip
    ahead = 3.0 * np.arange(PAST, PAST + AHEAD)
    kept = dict(y=y, truth=z[new, END : END + AHEAD])
    seen = np.isfinite(y[0])
    for k, v in ways.items():
        m, var = forecast(t[seen], y[0, seen], ahead, v, CONFIG["seed"])
        kept[f"next_{k}"] = np.stack([m, np.sqrt(var)])
    print(said["ways"], np.exp(centre), spread, flush=True)
    # with NUTS, where the spread of the group isn't known either, and the group learns from the new one too
    chance = jnp.asarray(
        np.exp(np.stack(logs) - np.max(logs, (1, 2, 3), keepdims=True))
    )
    mcmc = MCMC(
        NUTS(group_model),
        num_warmup=WARMUP,
        num_samples=DRAWS,
        num_chains=CHAINS,
        chain_method="vectorized",
        progress_bar=False,
    )
    begin = time.perf_counter()
    mcmc.run(jr.key(CONFIG["seed"]), chance, extra_fields=("num_steps", "diverging"))
    draws, extra = (
        {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()},
        mcmc.get_extra_fields(),
    )
    table = summary(draws)
    flat = {
        k: v.reshape(-1, 3)[:: CHAINS * DRAWS // CONFIG["kept"]]
        for k, v in draws.items()
    }
    whole = [
        np.mean(
            [
                share(log + belief(c, s))
                for c, s in zip(flat["centre"], flat["spread"], strict=True)
            ],
            0,
        )
        for log in logs
    ]
    said["nuts"] = dict(
        steps=float(extra["num_steps"].mean()),
        diverging=int(extra["diverging"].sum()),
        r_hat=float(max(np.max(v["r_hat"]) for v in table.values())),
        ess=float(min(np.min(v["n_eff"]) for v in table.values())),
        spread=np.quantile(draws["spread"], (0.05, 0.5, 0.95), (0, 1)).T.tolist(),
        centre=np.exp(
            np.quantile(draws["centre"], (0.05, 0.5, 0.95), (0, 1))
        ).T.tolist(),
        own=[quantiles(p) for p in whole],
    )
    print(f"NUTS: {time.perf_counter() - begin:.0f} s")
    print(
        {k: v for k, v in said["nuts"].items() if k != "own"},
        "\nnew:",
        said["nuts"]["own"][0],
    )
    print("grid:", said["ways"]["group"])
    (HERE / "fits/one.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/one.npz", **kept)
