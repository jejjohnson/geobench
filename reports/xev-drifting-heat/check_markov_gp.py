"""Checks of tutorial 10.2: the evidence of the filter and of expectation propagation against importance sampling over all months at once. Run by hand."""

import jax
import jax.numpy as jnp
import numpy as np
from fit_markov_gp import CONFIG, readings
from months import UNITS, climb, clock, covariance, fitted, forward, record, season, unpack
from pyrox_xtreme.primitives import gev_log_prob


y = jnp.asarray(record().to_numpy())
times, waves = clock(len(y))
gaps = np.asarray(times)[:, None] - np.asarray(times)
rng = np.random.default_rng(0)
best = climb(y, CONFIG["begin"])
for turn in range(3):
    s = unpack(jnp.asarray(best + turn * 0.3 * UNITS * rng.normal(size=len(best))))
    approx = fitted(s, y, times, waves)
    value, error = (np.asarray(v) for v in readings(approx))
    place, scale = season(s, waves)
    prior = np.asarray(covariance(s, gaps, 0) + covariance(s, gaps, 1))
    total = np.linalg.cholesky(prior + np.diag(error**2))
    half = np.linalg.solve(total, prior)
    white = np.linalg.solve(total, value)
    middle, spread = half.T @ white, prior - half.T @ half
    assert np.allclose(middle, approx.q_mean, atol=1e-6)
    z = rng.normal(size=(20000, len(y)))
    states = middle + z @ np.linalg.cholesky(spread + 1e-9 * np.eye(len(y))).T
    each = np.asarray(gev_log_prob(y, place + states, scale, s.bend))
    stand_in = -0.5 * ((value - states) / error) ** 2 - np.log(error)
    # log p(y) = log Z + log E[∏ p(y | state) / N(value; state, error²)]
    logs = np.where(np.isfinite(each), each, -np.inf) - stand_in
    logs = logs.sum(1) + 0.5 * len(y) * np.log(2 * np.pi)
    whole = -0.5 * white @ white - np.log(np.diag(total)).sum()
    whole -= 0.5 * len(y) * np.log(2 * np.pi)
    w = np.exp(logs - logs.max())
    exact = whole + logs.max() + np.log(w.mean())
    doubt = w.std() / w.mean() / len(w) ** 0.5
    ep = float(approx.log_marginal_approx)
    one_way = float(forward(s, y, jnp.ones(len(y), bool), waves)[1][0].sum())
    print(
        f"sampled {exact:.2f} ± {doubt:.2f}, EP {ep:.2f}, filter {one_way:.2f},"
        f" worth {w.sum() ** 2 / (w**2).sum():.0f}"
    )
    assert abs(ep - exact) < 0.2 + 3 * doubt
    assert abs(one_way - exact) < 0.2 + 3 * doubt
print("all good")
