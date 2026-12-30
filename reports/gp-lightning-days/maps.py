"""The wide slice: the days with lightning in every cell in one month, with a sparse precision as the regression step (INLA).

pixi run dvc repro reports/gp-lightning-days/dvc.yaml:maps
"""

import json
import time

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import numpyro
import numpyro.distributions as dist
import pyrox_lgm as lgm
from gaussx_linalg import matern_spde_params
from jax.scipy.linalg import cho_solve
from model import (
    HERE,
    SEED,
    averaged,
    counts,
    draws,
    field_prior,
    of_the_month,
    on_the_map,
    record,
    split_rhat,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


z = record()
MONTHS = CONFIG["months"]
START = np.log(CONFIG["start"])  # log range in km, log size
SMALL = CONFIG["small"]  # cells on each side of the small part
FORMS = ("eb", "gaussian"), ("auto", "gaussian"), ("auto", "vb"), ("auto", "sla")


def binomial(table):
    k, n, shift = (jnp.asarray(table[c]) for c in ("y", "n_trials", "offset"))
    return lambda f: (
        k * jax.nn.log_sigmoid(f + shift) + (n - k) * jax.nn.log_sigmoid(-f - shift)
    ).sum()


def say(result):
    """The marginals of f in each cell, and the chance of lightning on one more day of that month."""
    q = result.linear_predictor
    chance = result.theta_weights @ averaged(
        result.predictor_means, result.predictor_variances
    )
    return dict(
        mean=q.mean,
        sd=q.sd,
        low=getattr(q, "q025", None),
        high=getattr(q, "q975", None),
        chance=chance,
    )


def ways(model, table, forms=FORMS):
    out, said = {}, {}
    for integration, strategy in forms:
        t = time.perf_counter()
        r = lgm.inla(
            model,
            table,
            strategy=strategy,
            integration=integration,
            theta_init=START,
            theta_tol=1e-4,
        )
        name = f"{'one' if integration == 'eb' else 'grid'}_{strategy}"
        out[name] = r
        said[name] = dict(
            points=len(r.theta_weights),
            seconds=time.perf_counter() - t,
            mode=np.exp(np.asarray(r.theta_mode)).tolist(),
        )
        if integration != "eb":
            (h,) = r.hyperpar.values()
            said[name] |= dict(
                evidence=float(r.log_marginal_likelihood),
                mean=np.asarray(h.mean).tolist(),
                sd=np.asarray(h.sd).tolist(),
            )
        print(name, said[name], flush=True)
    return out, said


def against(chains, results):
    """Each way against exact draws of f, cell by cell."""
    flat = np.asarray(chains).reshape(-1, chains.shape[-1])
    mean, sd = flat.mean(0), flat.std(0)
    low, high = np.quantile(flat, [0.025, 0.975], axis=0)
    chance = np.asarray(jax.nn.sigmoid(jnp.asarray(flat)).mean(0))
    said = dict(
        rhat=split_rhat(chains),
        skew=float((((flat - mean) / sd) ** 3).mean()),
        skew_worst=float((((flat - mean) / sd) ** 3).mean(0).min()),
        sd=float(sd.mean()),
    )
    for name, r in results.items():
        q = {k: np.asarray(v) for k, v in say(r).items()}
        said[name] = dict(
            mean=float((q["mean"] - mean).mean()),
            rms=float(np.sqrt(((q["mean"] - mean) ** 2).mean())),
            sd=float((q["sd"] / sd).mean()),
            low=float((q["low"] - low).mean()),
            high=float((q["high"] - high).mean()),
            low_rms=float(np.sqrt(((q["low"] - low) ** 2).mean())),
            high_rms=float(np.sqrt(((q["high"] - high) ** 2).mean())),
            chance=float((q["chance"] / chance).mean()),
        )
        print("   ", name, {k: round(v, 3) for k, v in said[name].items()}, flush=True)
    return said, dict(
        exact_mean=mean,
        exact_sd=sd,
        exact_low=low,
        exact_high=high,
        exact_chance=chance,
    )


def dense(model, table, theta):
    """The covariance between the cells, K = A Q^-1 A', without a sparse matrix."""
    Q = (
        model.components[0]
        .prior({"range_sigma": jnp.asarray(theta)})
        .precision.as_matrix()
    )
    A = model.projector(table).as_matrix()
    return A @ cho_solve((jnp.linalg.cholesky(Q), True), A.T)


def at_one_setting(model, table, theta, keep=1500):
    """Fixed settings: the sparse Laplace step equals the dense one, and exact draws with the same prior."""
    K, shift = dense(model, table, theta), jnp.asarray(table["offset"])
    fit = lgm.LGMPrior(model.components).condition_nongauss(
        {"field.range_sigma": jnp.asarray(theta)}, model.likelihood, table
    )
    f, v = fit.predict(table)
    p, n = jax.nn.sigmoid(f), jnp.asarray(table["n_trials"])
    lam = n * p * (1 - p)
    nat = jnp.asarray(table["y"]) - n * p + lam * (f - shift)
    seat = gi.site_posterior(
        jnp.zeros(len(f)),
        lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag),
        nat,
        lam,
    )
    equal = dict(
        mean=float(abs(seat.mean + shift - f).max()),
        variance=float(abs(seat.variance() - v).max()),
    )
    keys = jax.random.split(jax.random.key(SEED), 4)
    go = jax.jit(
        lambda k: draws(
            k,
            jnp.zeros(len(f)),
            K,
            nat,
            lam,
            binomial(table),
            None,
            keep=keep,
            warm=1000,
        )
    )
    return equal, jnp.stack([go(k) for k in keys]) + shift


def everything(key, model, table):
    """NUTS on the settings and the field at once. Small part only: the field is dense in the eigenvectors of its precision."""
    field, h2 = model.components[0], model.components[0].spacing ** 2
    A, shift = model.projector(table).as_matrix(), jnp.asarray(table["offset"])
    pair = lambda theta: matern_spde_params(theta[0], theta[1], 1.0, 2)
    ref = jnp.array([300.0, 1.0])
    kappa, tau, _ = pair(ref)
    values, V = jnp.linalg.eigh(field.prior({"range_sigma": ref}).precision.as_matrix())
    laplacian = jnp.sqrt(values / (tau**2 * h2)) - kappa**2
    B, score = A @ V, binomial(table)

    def root(theta):
        kappa, tau, _ = pair(theta)
        return 1 / (tau * jnp.sqrt(h2) * (kappa**2 + laplacian))

    check = jnp.array([170.0, 2.2])
    assert (
        float(abs((B * root(check) ** 2) @ B.T - dense(model, table, check)).max())
        < 1e-8
    ), "another prior"

    def story():
        theta = numpyro.sample("theta", field_prior())
        u = numpyro.sample("u", dist.Normal(0, 1).expand([len(values)]).to_event(1))
        f = numpyro.deterministic("f", B @ (root(theta) * u))
        numpyro.factor("cells", score(f))

    run = numpyro.infer.MCMC(
        numpyro.infer.NUTS(story, target_accept_prob=CONFIG["accept"]),
        num_warmup=CONFIG["warm"],
        num_samples=CONFIG["keep"],
        num_chains=CONFIG["chains"],
        chain_method="sequential",
        progress_bar=False,
    )
    run.run(key)
    got = run.get_samples(group_by_chain=True)
    return got["theta"], got["f"] + shift


def small(row, column):
    """The cells of a square around the pads."""
    rows, columns = len(z["lat"]), len(z["lon"])
    top, left = (
        min(max(row - SMALL // 2, 0), rows - SMALL),
        min(max(column - SMALL // 2, 0), columns - SMALL),
    )
    return np.array(
        [
            i * columns + j
            for i in range(top, top + SMALL)
            for j in range(left, left + SMALL)
        ]
    )


if __name__ == "__main__":
    said, arrays = {}, {}
    home = z["pads"][0] * len(z["lon"]) + z["pads"][1]
    patch = small(*z["pads"])
    for name, (year, month) in MONTHS.items():
        k, n = of_the_month(z, year, month)
        model, table = on_the_map(z["km"]), counts(z["km"], k, n)
        print(
            name,
            n,
            "days;",
            int(k[home]),
            "at the pads;",
            int((k == 0).sum()),
            "cells without any; most",
            int(k.max()),
            flush=True,
        )
        results, about = ways(model, table)
        theta = about["one_gaussian"]["mode"]
        equal, chains = at_one_setting(model, table, theta)
        print("  dense against sparse", equal, flush=True)
        fixed, _ = against(
            chains,
            {"one_gaussian": results["one_gaussian"]}
            | ways(model, table, (("eb", "vb"), ("eb", "sla")))[0],
        )
        said[name] = dict(
            days=n,
            share=float(k.sum() / n / len(k)),
            empty=int((k == 0).sum()),
            most=int(k.max()),
            pads=int(k[home]),
            cells=len(k),
            nodes=model.components[0].n_nodes,
            inla=about,
            equal=equal,
            fixed=fixed,
        )
        arrays |= {f"{name}_count": k} | {
            f"{name}_{w}_{s}": v
            for w in ("one_gaussian", "grid_vb", "grid_sla")
            for s, v in say(results[w]).items()
        }
        said[name]["at_the_pads"] = {
            s: float(np.asarray(v)[home]) for s, v in say(results["grid_sla"]).items()
        }
        arrays[f"{name}_theta"], arrays[f"{name}_weight"] = (
            np.exp(np.asarray(results["grid_vb"].theta_points)),
            results["grid_vb"].theta_weights,
        )

        # the small part, where few cells say little about the settings
        km = z["km"][patch]
        model, table = on_the_map(km), counts(km, k[patch], n)
        results, about = ways(model, table)
        t = time.perf_counter()
        theta, chains = everything(jax.random.key(SEED), model, table)
        flat = np.asarray(theta).reshape(-1, 2)
        exact = dict(
            seconds=time.perf_counter() - t,
            rhat=split_rhat(jnp.log(theta)),
            mean=flat.mean(0).tolist(),
            sd=flat.std(0).tolist(),
            median=np.median(flat, 0).tolist(),
        )
        print("  exact settings", exact, flush=True)
        gaps, extra = against(chains, results)
        said[name]["small"] = dict(
            cells=len(patch),
            nodes=model.components[0].n_nodes,
            empty=int((k[patch] == 0).sum()),
            inla=about,
            exact=exact,
            against=gaps,
        )
        arrays |= {f"{name}_small_{s}": v for s, v in extra.items()} | {
            f"{name}_small_{w}_{s}": v
            for w in results
            for s, v in say(results[w]).items()
        }
        arrays |= {
            f"{name}_small_theta": np.exp(np.asarray(results["grid_vb"].theta_points)),
            f"{name}_small_weight": results["grid_vb"].theta_weights,
            f"{name}_small_draws": flat[::8],
        }
        spot = np.flatnonzero(patch == home)[0]
        arrays[f"{name}_small_pads"] = np.asarray(chains).reshape(-1, len(patch))[
            ::4, spot
        ]
        said[name]["small"]["home"] = int(spot)
    (HERE / "fits/maps.json").write_text(json.dumps(said, indent=1) + "\n")
    np.savez_compressed(
        HERE / "fits/maps.npz",
        patch=patch,
        **{k: np.asarray(v, float) for k, v in arrays.items() if v is not None},
    )
