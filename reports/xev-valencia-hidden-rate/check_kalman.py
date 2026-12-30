"""Checks of the fits of tutorial 17.2: the Kalman filter for counts against a grid of both curves and against made paths, its smoother against the mean rates of the grid, and the settings of the grid. Run by hand, about a minute."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from hidden import FITS
from months import CONFIG, base, conditioned, monthly, on_a_grid, one_pass


rng = np.random.default_rng(0)
first, count, waves, part, late = monthly()
every, data = np.ones(len(count), bool), (count, waves, part)
saved = json.loads((FITS / "kalman.json").read_text())["numbers"]
middle = {k: v[0] for k, v in saved.items()}
beta = np.array([0.28, 0.07, -0.27, -0.21, 0.1, 0.13])
numbers = (
    1.27,
    jnp.asarray(beta),
    jnp.array([middle["spread fast"], middle["spread slow"]]),
    jnp.array([middle["memory fast"], middle["memory slow"]]),
)

# the grid against a finer one, and the filter and EP against the grid
total = [
    float(on_a_grid(numbers, *data, every, cells=c))
    for c in (CONFIG["cells"], 2 * CONFIG["cells"])
]
steps = [np.asarray(v) for v in one_pass(numbers, *data, every)]
passed = float(np.log(steps[4][np.arange(len(count)), count.astype(int)]).sum())
found = conditioned(numbers, *data, every)
print("grid", total, "one pass", passed, "EP", float(found.log_marginal_approx))
assert abs(total[0] - total[1]) < 0.01
assert abs(passed - total[1]) < 0.1
assert abs(float(found.log_marginal_approx) - total[1]) < 0.05
# the counts stop at `most`, a month of 31 days: what is left out is less than one in a thousand
assert np.all((steps[4].sum(1) > 0.999) & (steps[4].sum(1) < 1 + 1e-9))

# the slope of the log-probability in the log-rate of a month is its count less its mean rate given all counts
slope = jax.grad(lambda p: on_a_grid(numbers, count, waves, p, every))(part)
noise = 1 / found.site_nat2
means, covs, *_ = found.prior.smooth(found.site_nat1 * noise, noise)
rate = jnp.exp(base(numbers, waves, part) + means.sum(1) + covs.sum((1, 2)) / 2)
print("smoother, largest error of a rate", float(abs(rate / (count - slope) - 1).max()))
assert np.allclose(rate, count - slope, rtol=0.02)

# eight months against made paths of both curves
many, some = 400_000, slice(400, 408)
still = np.asarray(base(numbers, waves, part))[some]
g, log_p = rng.normal(size=(2, many)), np.zeros(many)
keep = np.exp(-1 / 12 / np.asarray(numbers[3]))[:, None]
for at, y in zip(still, count[some], strict=True):
    f = at + np.asarray(numbers[2]) @ g
    log_p += y * f - np.exp(f)
    g = keep * g + np.sqrt(1 - keep**2) * rng.normal(size=g.shape)
weight = np.exp(log_p - log_p.max())
paths = np.log(weight.mean()) + log_p.max()
short = tuple(v[some] for v in (*data, every))
exact = float(on_a_grid(numbers, *short))
exact += sum(float(np.log(np.arange(1, y + 1)).sum()) for y in count[some])
print("eight months", paths, exact, "worth", 1 / (weight**2).sum() * weight.sum() ** 2)
assert abs(paths - exact) < 0.02
print("all good")
