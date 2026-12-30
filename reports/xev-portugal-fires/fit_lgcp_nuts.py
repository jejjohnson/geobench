"""The same log-Gaussian Cox process as fit_lgcp, with a chain and no approximation, for tutorial 21.3. About ten minutes.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:fit_lgcp_nuts
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from cox import CONFIG as COX, NAMES, Cox
from fires import CONFIG as SHARED, HERE, Land
from gaussx_linalg import matern_spde_params
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, init_to_value

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Waves:
    """The field as a sum of the mesh's own waves, so no matrix has to be factored in the chain.

    With the masses C and the stiffness G of the mesh, the precision is
    Q = t^2 C^(1/2) (k^2 + S)^2 C^(1/2), where S = C^(-1/2) G C^(-1/2) = U diag(e) U'.
    So w = C^(-1/2) U (k^2 + e)^(-1) z / t has this precision when z is white noise.
    """

    def __init__(self, field):
        mass = np.asarray(field.mass.diagonal)
        stiff = np.asarray(field.stiffness.as_matrix()) / np.sqrt(np.outer(mass, mass))
        self.e, U = np.linalg.eigh(stiff)
        self.U = U / np.sqrt(mass)[:, None]

    def __call__(self, dials, white):
        k, t, _ = matern_spde_params(dials[0], dials[1], 1.0, 2)
        return self.U @ (white / (k**2 + self.e)) / t


def model_of(cox, counts):
    """The model for the counts of the cells."""
    waves = Waves(cox.field)
    prior, area = SHARED["prior"], jnp.asarray(cox.land.area)
    A, Z = cox.field.project_points(cox.land.middle), jnp.asarray(cox.Z)

    def model():
        dials = numpyro.sample("dials", cox.field.prior_range_sigma)
        white = numpyro.sample(
            "white", dist.Normal(0, 1).expand([cox.nodes]).to_event(1)
        )
        level = numpyro.sample("level", dist.Normal(0, prior["slope"]))
        slope = numpyro.sample(
            "slope", dist.Normal(0, prior["slope"]).expand([len(NAMES)]).to_event(1)
        )
        field = numpyro.deterministic("field", waves(dials, white))
        eta = prior["middle"] + level + Z @ slope + A.mv(field)
        numpyro.factor("fires", counts @ eta - area @ jnp.exp(eta))

    return model


def run(land, counts, edge):
    """The posterior on one mesh, and the mean and spread of the log rate in the cells."""
    cox = Cox(land, edge)
    start = dict(
        dials=jnp.array(COX["start"]),
        white=jnp.zeros(cox.nodes),
        level=0.0,
        slope=jnp.zeros(len(NAMES)),
    )
    kernel = NUTS(
        model_of(cox, jnp.asarray(counts)),
        target_accept_prob=CONFIG["target"],
        init_strategy=init_to_value(values=start),
    )
    chain = MCMC(
        kernel,
        num_warmup=CONFIG["warmup"],
        num_samples=CONFIG["samples"],
        num_chains=CONFIG["chains"],
        chain_method="vectorized",
        progress_bar=False,
    )
    chain.run(jax.random.key(CONFIG["seed"]))
    draws = chain.get_samples(group_by_chain=True)
    kept = summary({k: draws[k] for k in ("dials", "level", "slope", "field")})
    flat = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in draws.items()}
    row = lambda v: rounded(
        [v.mean(), v.std(ddof=1), *np.quantile(v, CONFIG["quantiles"])], 4
    )
    A = cox.field.project_points(land.middle)
    eta = (
        np.asarray(jax.vmap(A.mv)(flat["field"]))
        + flat["level"][:, None]
        + flat["slope"] @ cox.Z.T
        + SHARED["prior"]["middle"]
    )
    out = dict(
        nodes=cox.nodes,
        dials=dict(reach=row(flat["dials"][:, 0]), size=row(flat["dials"][:, 1])),
        slopes=dict(
            intercept=row(flat["level"]),
            **{k: row(flat["slope"][:, i]) for i, k in enumerate(NAMES)},
        ),
        worst=float(max(np.max(v["r_hat"]) for v in kept.values())),
        fewest=float(min(np.min(v["n_eff"]) for v in kept.values())),
        diverged=int(chain.get_extra_fields()["diverging"].sum()),
        draws=len(eta),
    )
    print(edge, out, flush=True)
    return out, dict(mean=eta.mean(0), sd=eta.std(0, ddof=1))


if __name__ == "__main__":
    land = Land()
    counts = land.counts(land.fires[land.fires.year == CONFIG["year"]])
    found = {edge: run(land, counts, edge) for edge in CONFIG["edges"]}
    (HERE / "fits/lgcp_nuts.json").write_text(
        json.dumps({e: out for e, (out, _) in found.items()})
    )
    np.savez(
        HERE / "fits/lgcp_nuts.npz",
        **{f"{k}_{e:g}": v for e, (_, maps) in found.items() for k, v in maps.items()},
    )
