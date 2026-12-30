"""Checks of the simulator and of `model.py`, against pyrox's own multi-output kernels and one dense GP.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import jax.numpy as jnp
import numpy as np
from model import (
    condition,
    evidence,
    fit_latents,
    kernel,
    predict_latents,
    predict_two,
    two_covariance,
)
from pyrox_gp import LMCKernel, Matern, OILMMGPPrior, OILMMKernel
from surge import CONFIG, coast_cells, depths, simulate


rng = np.random.default_rng(0)
coarse = CONFIG["cells"]["coarse"]

# without a storm the sea stays flat, and a storm from the south puts the water on its right side
most, _ = simulate((330.0, 0.0, 40.0, 5.5), coarse)
assert abs(most[depths(coarse) > 0]).max() < 1e-6
peak = simulate((330.0, 65.0, 40.0, 5.5), coarse)[0][
    coast_cells(depths(coarse), coarse)
]
assert peak.max() > 2.0 and peak[:20].max() < 0.5
print(
    "the sea is flat without wind, and high to the right of the landfall:",
    peak.max().round(1),
    "m",
)

# coarse and fine are a linear model of coregionalisation with a triangular matrix: the same numbers as pyrox's kernel
A = jnp.asarray(rng.random((7, 4)))
fine = jnp.array([0.0, 0, 0, 0, 1, 1, 1])
s = dict(
    size=0.2,
    length=jnp.log(jnp.full(4, 0.4)),
    rest_size=-1.0,
    rest_length=jnp.log(jnp.full(4, 0.7)),
    noise=-3.0,
    shift=jnp.array([0.1, 0.0]),
    rest_shift=jnp.array([-0.2, 0.3]),
    ratio=jnp.array([0.8, 1.1]),
)
kernels = tuple(
    Matern(pyrox_name=name, init_lengthscale=length)
    for name, length in (("both", 0.4), ("rest", 0.7))
)
mix = jnp.array([[jnp.exp(0.2), 0.0], [0.8 * jnp.exp(0.2), jnp.exp(-1.0)]])
blocks = np.asarray(LMCKernel(kernels, mix).output_covariance(A, A))
which, runs = np.asarray(fine, int), np.arange(7)
mine = two_covariance(s, 0.8, A, A, fine, fine)
assert abs(mine - blocks[which[:, None], which, runs[:, None], runs]).max() < 1e-12

# its predictions, with and without the coarse run of the new storm, against one dense GP
Y, new, there = (
    rng.normal(size=(7, 2)),
    jnp.asarray(rng.random((3, 4))),
    rng.normal(size=(3, 2)),
)
noise = np.exp(-6.0)
for with_run in (False, True):
    mean, var = predict_two(s, A, Y, fine, new, there if with_run else None)
    for m, p in ((m, p) for m in range(3) for p in range(2)):
        X = np.concatenate([A, new[m : m + 1]]) if with_run else np.asarray(A)
        kind = np.r_[fine, 0.0] if with_run else np.asarray(fine)
        y = np.r_[Y[:, p], there[m, p]] if with_run else Y[:, p]
        middle = lambda f, p=p: (
            s["shift"][p] * np.where(f, s["ratio"][p], 1.0) + f * s["rest_shift"][p]
        )
        K = np.asarray(
            two_covariance(s, s["ratio"][p], X, X, kind, kind)
        ) + noise * np.eye(len(X))
        k = np.asarray(
            two_covariance(s, s["ratio"][p], X, new[m : m + 1], kind, np.ones(1))
        )[:, 0]
        own = float(
            two_covariance(
                s, s["ratio"][p], new[m : m + 1], new[m : m + 1], np.ones(1), np.ones(1)
            )[0, 0]
        )
        assert (
            abs(mean[m, p] - middle(1.0) - k @ np.linalg.solve(K, y - middle(kind)))
            < 1e-9
        )
        assert abs(var[m, p] - own - noise + k @ np.linalg.solve(K, k)) < 1e-9
print("coarse and fine agree with LMCKernel and with a dense GP")

# points as sums of a few functions: evidence and predictions against the dense GP over all points
Y = rng.normal(size=(7, 5)) @ np.diag([3.0, 2.0, 1.0, 0.3, 0.1])
W, s, score = fit_latents(A, Y, 2)
sizes, lengths, noise = np.exp(2 * s["size"]), s["length"], np.exp(2 * s["noise"])
cov = lambda a, b: sum(
    np.kron(kernel(a, b, lengths[q]), sizes[q] * np.outer(W[:, q], W[:, q]))
    for q in range(2)
)
K = cov(A, A) + noise * np.eye(35)
assert abs(evidence(jnp.asarray(K), Y.ravel()) - score) < 1e-7
one = fit_latents(
    A, Y, 2, same=True
)  # and against pyrox's projected GP, whose kernels get inputs scaled by the lengths
at = A / jnp.exp(one[1]["length"][0])
unit = tuple(
    Matern(pyrox_name=f"g{q}", init_variance=float(jnp.exp(2 * one[1]["size"][q])))
    for q in range(2)
)
assert (
    abs(
        OILMMGPPrior(
            OILMMKernel(unit, jnp.asarray(one[0])), at, jitter=0.0
        ).log_marginal(jnp.asarray(Y), jnp.exp(2 * one[1]["noise"]))
        - one[2]
    )
    < 1e-7
)
mean, var = predict_latents(W, s, A, Y, new)
dense = condition(K, cov(A, new), jnp.diag(jnp.asarray(cov(new, new))), Y.ravel())
assert (
    abs(mean.ravel() - dense[0]).max() < 1e-8
    and abs(var.ravel() - dense[1] - noise).max() < 1e-8
)

# if all points are read in the same storms and without noise, one shared kernel gives the same as separate GPs
B = np.cov(rng.normal(size=(9, 5)).T)
K, k = kernel(A, A, lengths[0]), kernel(A, new, lengths[0])
shared = np.kron(k.T, B) @ np.linalg.solve(np.kron(K, B), Y.ravel())
assert abs(shared.reshape(3, 5) - k.T @ np.linalg.solve(K, Y)).max() < 1e-8
print("all good")
