"""Checks of the fit of tutorial 17.1: the sum over the grid against a finer one and against made paths, and the ranges of the numbers against a Metropolis chain. Run by hand, about five minutes."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from hidden import CONFIG, FITS, PRIOR, day_by_day, loss, record
from rain import log_chances, season


rng = np.random.default_rng(0)
rain, wet, there, late = record()
waves = season(rain.index)
saved = json.loads((FITS / "cox.json").read_text())
middle = {k: saved["numbers"][k][0] for k in ("level", "spread", "memory")}
beta = np.array(saved["waves"])

# the sum over the grid: a finer grid, and ten days against a million made paths
args = middle["level"], beta, middle["spread"], middle["memory"], waves, wet, there
grids = CONFIG["fit_cells"], CONFIG["cells"], 3 * CONFIG["cells"]
total = [float(day_by_day(*args, cells=c)[0].sum()) for c in grids]
print("whole record", dict(zip(grids, total, strict=True)))
assert max(abs(v - total[-1]) for v in total) < 0.01
some = slice(25499, 25509)
many, keep = 1_000_000, np.exp(-1 / middle["memory"])
g, log_p = rng.normal(size=many), 0.0
for d in range(some.start, some.stop):
    log_rate = middle["level"] + waves[d] @ beta + middle["spread"] * g
    log_p = log_p + np.asarray(log_chances(jnp.exp(log_rate), wet[d]))
    g = keep * g + np.sqrt(1 - keep**2) * rng.normal(size=many)
made = float(np.log(np.exp(log_p).mean()))
exact = float(day_by_day(*args[:4], *(v[some] for v in args[4:]))[0].sum())
print("ten days", made, exact)
assert abs(made - exact) < 0.03


# a chain on the numbers alone, from the same prior and likelihood as the weighted draws
value = jax.jit(jax.vmap(lambda q: -loss(q, waves, wet, there, CONFIG["fit_cells"])))
q = np.array(saved["peak"])
q = np.tile(q, (8, 1))
width = 2.4 / 3 * np.array([0.14, *[0.12] * 6, 0.2, 0.08])
now, kept, taken = np.asarray(value(jnp.asarray(q))), [], 0
for k in range(1500):
    if k in (200, 500):  # steps with the shape of the draws so far
        spread = np.cov(np.concatenate(kept[k // 2 :]).T)
        width = np.linalg.cholesky(2.4**2 / 9 * spread + 1e-9 * np.eye(9))
    step = rng.normal(size=q.shape)
    tried = q + (step * width if width.ndim == 1 else step @ width.T)
    then = np.asarray(value(jnp.asarray(tried)))
    yes = np.log(rng.random(len(q))) < then - now
    q, now = np.where(yes[:, None], tried, q), np.where(yes, then, now)
    taken += yes.mean()
    kept.append(q)
draws = np.array(kept[500:])
spread, memory = np.exp(draws[..., 7]).ravel(), np.exp(draws[..., 8]).ravel()
level = draws[..., 0].ravel() - PRIOR["at"] * spread
print("taken", taken / 1500)
for name, ours in (("level", level), ("spread", spread), ("memory", memory)):
    a, b = np.quantile(ours, (0.5, 0.05, 0.95)), np.array(saved["numbers"][name])
    print(name, a.round(2), b.round(2))
    assert (abs(a - b) < 0.5 * ours.std()).all()
print("all good")
