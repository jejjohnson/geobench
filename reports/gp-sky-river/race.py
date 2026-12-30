"""One family in three coordinates, climbed with batches of 512 readings: values, whitened values and natural parameters.

Everything runs through pyrox-gp's own guides, on the patch, with 320 averages and the settings held fixed. All three
start at the prior, and the learning rate of each is the best of a few. The gap is to the best q of the family, which
has a closed form. Also the time of one step for a full and a decoupled summary.
"""

import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from model import HERE, SEED, Look, Summary, fitted_settings, read_week
from patch import STEPS, cut, looks
from pyrox_gp import (
    ConjugateVI,
    DecoupledGuide,
    FullRankGuide,
    GaussianLikelihood,
    Matern,
    NaturalGuide,
    ProjectedInducingFeatures,
    SparseGPPrior,
    WhitenedGuide,
    svgp_elbo,
)
from scipy.linalg import solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)
BATCH, TURNS, EVERY = CONFIG["batch"], CONFIG["turns"], CONFIG["every"]
RATES = CONFIG["rates"]
REPEATS = CONFIG["repeats"]


def in_reach(x, s):
    """Kilometres and hours in units of the kernel."""
    return x / np.array([s.reach, s.reach, s.memory])


def prior_of(look, s):
    nodes = jnp.asarray(in_reach(look.nodes, s))
    weights = jnp.asarray(np.broadcast_to(look.weights, nodes.shape[:2]))
    kernel = Matern(init_variance=s.size**2, init_lengthscale=1.0, nu=1.5)
    # the same jitter as in model.py
    return SparseGPPrior(
        kernel,
        inducing=ProjectedInducingFeatures(nodes, weights),
        jitter=1e-6 * s.size**2,
    )


def starts(root):
    eye = jnp.eye(len(root))
    precision = jnp.linalg.inv(root @ root.T)
    zero = jnp.zeros(len(root))
    return dict(
        values=FullRankGuide(zero, root),
        whitened=WhitenedGuide(zero, eye),
        natural=NaturalGuide(zero, -0.5 * (precision + precision.T) / 2),
    )


def whitened(guide, root):
    """The mean and covariance of `w = L_ZZ⁻¹ u` under any of the three."""
    if isinstance(guide, WhitenedGuide):
        return np.asarray(guide.mean), np.asarray(guide.scale_tril @ guide.scale_tril.T)
    m, S = (
        np.asarray(guide.mean),
        np.asarray(
            guide.covariance
            if isinstance(guide, NaturalGuide)
            else guide.scale_tril @ guide.scale_tril.T
        ),
    )
    half = solve_triangular(root, S, lower=True)
    return solve_triangular(root, m, lower=True), solve_triangular(
        root, half.T, lower=True
    )


def climb(name, guide, rate, prior, x, y, noise_var, gap):
    likelihood = GaussianLikelihood(noise_var)
    if name == "natural":
        rule = ConjugateVI(damping=rate)
        step = eqx.filter_jit(
            lambda g, state, i: (
                rule.step(prior, g, likelihood, x[i], y[i], num_data=len(y)),
                state,
            )
        )
        state = None
    else:
        optimiser = optax.adam(rate)
        state = optimiser.init(eqx.filter(guide, eqx.is_array))

        @eqx.filter_jit
        def step(g, state, i):
            slope = eqx.filter_grad(
                lambda g: -svgp_elbo(prior, g, likelihood, x[i], y[i], num_data=len(y))
            )(g)
            move, state = optimiser.update(slope, state)
            return eqx.apply_updates(g, move), state

    rng = np.random.default_rng(SEED)
    out, seconds = [[0, gap(guide)]], 0.0
    step(guide, state, jnp.arange(BATCH))
    for turn in range(1, TURNS + 1):
        i = jnp.asarray(rng.choice(len(y), BATCH, replace=False))
        start = time.perf_counter()
        guide, state = jax.block_until_ready(step(guide, state, i))
        seconds += time.perf_counter() - start
        if turn % EVERY == 0 or turn in (1, 2, 4, 8, 16):
            out.append([turn, gap(guide)])
            if not np.isfinite(out[-1][1]) or out[-1][1] > 1e7:
                break
    return dict(rate=rate, curve=out, milliseconds=1e3 * seconds / turn)


def step_times(x, y, s):
    """Milliseconds of one gradient of the bound on a batch, for the same number of averages behind the mean."""
    rows, few = [], looks(STEPS[1])["average"]
    for step in STEPS[1:]:
        look = looks(step)["average"]
        more = len(look) - len(few)
        both = (
            Look(np.concatenate([few.nodes, look.nodes[:more]]), look.weights)
            if more
            else few
        )
        for name in ("full", "decoupled") if more else ("full",):
            base = WhitenedGuide.init(len(both) if name == "full" else len(few))
            guide = base if name == "full" else DecoupledGuide.init(base, more)
            # the kernel is fixed, so its table is computed once
            blocks = jax.block_until_ready(
                prior_of(both, s).predictive_blocks(x[:BATCH])
            )

            @eqx.filter_jit
            def slope(g, blocks):
                K_zz, K_xz, k_xx = blocks

                def bound(g):
                    mean, var = g.predict(K_xz, K_zz, k_xx)
                    return 0.5 * len(y) / BATCH * (
                        (y[:BATCH] - mean) ** 2 + var
                    ).sum() / s.noise**2 + g.kl_divergence(K_zz)

                return eqx.filter_grad(bound)(g)

            jax.block_until_ready(slope(guide, blocks))
            taken = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                jax.block_until_ready(slope(guide, blocks))
                taken.append(time.perf_counter() - start)
            rows.append(
                dict(
                    name=name,
                    M=len(both),
                    few=len(few),
                    milliseconds=1e3 * float(np.median(taken)),
                )
            )
            print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    s, week = fitted_settings(), read_week()
    x_km, y = cut(week, week.vapour.mean())
    look = looks(STEPS[2])["average"]
    q = Summary(look, s)
    sums = q.add(x_km, y)
    m, L = q.best(*sums[:2])
    top = q.bound(m, np.linalg.inv(L @ L.T), sums, len(y), y @ y)
    prior = prior_of(look, s)
    x, y_jax = jnp.asarray(in_reach(x_km, s)), jnp.asarray(y)
    gap = lambda guide: float(
        top - q.bound(*whitened(guide, q.root), sums, len(y), y @ y)
    )
    # the library's bound and ours are the same number
    start = starts(jnp.asarray(q.root))["whitened"]
    assert np.isclose(
        float(svgp_elbo(prior, start, GaussianLikelihood(s.noise**2), x, y_jax)),
        top - gap(start),
        rtol=1e-8,
    )
    out = dict(M=len(look), N=len(y), batch=BATCH, turns=TURNS, bound=top, runs={})
    for name, guide in starts(jnp.asarray(q.root)).items():
        out["runs"][name] = [
            climb(name, guide, rate, prior, x, y_jax, s.noise**2, gap)
            for rate in RATES[name]
        ]
        for run in out["runs"][name]:
            print(
                name,
                run["rate"],
                [(a, round(b, 1)) for a, b in run["curve"]][
                    :: max(1, len(run["curve"]) // 8)
                ],
                round(run["curve"][-1][1], 2),
                round(run["milliseconds"], 1),
                flush=True,
            )
    out["steps"] = step_times(x, y_jax, s)
    (HERE / "fits/race.json").write_text(json.dumps(out, indent=1))
