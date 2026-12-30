"""Checks of tutorial 18.1's clocks and tests: against pyrox-xtreme's compensators and its Kolmogorov-Smirnov distance, against tutorial 16's fits, and the four checks on records that have nothing wrong. Run by hand, a minute."""

import json
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.operators import (
    ExponentialHawkes,
    GeneralHawkesProcess,
)
from quakes import DAYS, KERNELS, SEEN, best, log_likelihood as of_chapter_16
from rescaling import (
    checks,
    clock,
    fitted,
    log_likelihood,
    make,
    quakes_with_sizes,
    rescaled,
)
from scipy import stats


fit = json.loads((Path(__file__).parent / "fits/rescaling.json").read_text())["models"]
times, sizes = quakes_with_sizes()
all_of = jnp.ones(len(times), bool)


class PowerLaw(eqx.Module):
    p: jnp.ndarray

    def kernel(self, s):
        return self.p[1] * KERNELS["power"].density(s, self.p[2:])

    def kernel_integral(self, a, b):
        before = lambda s: KERNELS["power"].before(s, self.p[2:], jnp)
        return self.p[1] * (before(b) - before(a))


# the gaps on the clock, and their distance to the exponential law, from the package
q = fit["exponential"]["whole"]["numbers"]
p = jnp.array(fit["power"]["whole"]["numbers"])
theirs = dict(
    exponential=ExponentialHawkes(q[0], q[1] / q[2], 1 / q[2], DAYS),
    power=GeneralHawkesProcess(p[0], PowerLaw(p), DAYS),
)
for name, process in theirs.items():
    good = process.goodness_of_fit(jnp.asarray(times), all_of)
    ticks, _ = rescaled(name, fit[name]["whole"]["numbers"], times, sizes, 0.0, DAYS)
    ours = np.diff(ticks, prepend=0.0)
    print(
        name, "distance", float(good.ks_statistic), fit[name]["whole"]["checks"]["gaps"]
    )
    assert np.allclose(good.residuals, ours, atol=1e-6)
    assert abs(good.ks_statistic - fit[name]["whole"]["checks"]["gaps"]) < 1e-6

# the fits and the likelihood are those of chapter 16
for name in ("exponential", "power"):
    one = best(name, times, SEEN)
    print(name, one, fit[name]["hidden"]["numbers"])
    assert np.allclose(one, fit[name]["hidden"]["numbers"], rtol=0.02)
    a = log_likelihood(name, jnp.asarray(one), times, sizes, all_of, DAYS)
    b = of_chapter_16(name, one, times, 0.0, DAYS)
    assert abs(float(a - b)) < 1e-6

# without a slope in the magnitude, the model with sizes is the power law
flat = np.append(fit["power"]["whole"]["numbers"], 0.0)
assert np.allclose(
    clock("sizes", flat, times, times, sizes),
    clock("power", flat[:4], times, times, sizes),
)

# made records: as many quakes as a branching process expects, and checks that stay small on their own clock
rng = np.random.default_rng(1)
truth, end = [0.5, 0.6, 0.1], 800.0
found = []
for _ in range(300):
    when, how = make("exponential", truth, end, rng, lambda n: rng.exponential(1, n))
    found.append(
        [
            len(when),
            *checks(*rescaled("exponential", truth, when, how, 0, end), how).values(),
        ]
    )
found = np.array(found)
print("quakes", found[:, 0].mean(), 0.5 * end / 0.4)
assert abs(found[:, 0].mean() / (0.5 * end / 0.4) - 1) < 0.02
root = np.sqrt(found[:, :1])
book = stats.kstwobign.isf(0.05)
print("beyond the limit of the textbook", (found[:, 1:3] * root > book).mean(0))
assert ((found[:, 1:3] * root > book).mean(0) < 0.1).all()
print("the usual size of the correlations", np.std(found[:, 3:] * root, axis=0))
assert np.allclose(np.std(found[:, 3:] * root, axis=0), 1, atol=0.15)
# a fitted clock looks better than it is
when, how = make("exponential", truth, end, rng, lambda n: rng.exponential(1, n))
print("refit", fitted("exponential", when, how, end), truth)
print("all good")
