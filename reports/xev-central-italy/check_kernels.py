"""Checks of the numbers of tutorial 16.2 against pyrox-xtreme and against each other. Run by hand."""

import json

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from fit_kernels import score_free
from pyrox_xtreme.point_processes.operators import GeneralHawkesProcess
from quakes import DAYS, HERE, KERNELS, best, log_likelihood, make, quakes


fit = json.loads((HERE / "fits/kernels.json").read_text())
times = quakes()
mask = jnp.ones(len(times), bool)


class NoIntegral(eqx.Module):
    n: float
    c: float
    theta: float

    def kernel(self, s):
        return self.n * self.theta / self.c * (1 + s / self.c) ** (-1 - self.theta)


class Omori(NoIntegral):
    def kernel_integral(self, a, b):
        left = lambda s: (1 + s / self.c) ** -self.theta
        return self.n * (left(a) - left(b))


# the likelihood of the power law, with the package's general process
p = fit["models"]["power"]["whole"]
ours = float(log_likelihood("power", jnp.array(p), times, 0.0, DAYS))
theirs = float(GeneralHawkesProcess(p[0], Omori(*p[1:]), DAYS).log_prob(times, mask))
print("power law", ours, theirs)
assert abs(ours - theirs) < 1e-6

# without its closed integral the package uses 100 points on a line, which is not enough for this kernel
for points in (100, 100000):
    process = GeneralHawkesProcess(
        p[0], NoIntegral(*p[1:]), DAYS, n_integration_points=points
    )
    print(
        "with its own quadrature,",
        points,
        "points",
        float(process.log_prob(times, mask)),
    )

# the search doesn't depend on where it starts: two exponentials that start equal to one are never worse than it
assert fit["models"]["two"]["whole_score"] > fit["models"]["exponential"]["whole_score"]

# made children have the delays of the kernel
rng = np.random.default_rng(0)
copy, time = make("power", [0.0, 1.0, *p[2:]], 0.0, 10.0, 20000, rng, past=[0.0])
share = KERNELS["power"].before(np.array([0.001, 0.01]), p[2:], np)
direct = [np.mean(np.bincount(copy[time < s], minlength=20000) == 0) for s in (0.001,)]
print("no child in 0.001 days", direct, np.exp(-share[0]))
assert abs(direct[0] - np.exp(-share[0])) < 0.015

# the free kernel scores the hidden days as a sum over the pairs does
print("free kernel", score_free(fit["free"]["seen"], times))
print("all good")
