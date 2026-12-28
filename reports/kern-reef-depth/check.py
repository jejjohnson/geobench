"""The gradients, the closed forms and the descent of both pages against cases with a known answer.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python check.py
"""

import inputs
import jax
import jax.numpy as jnp
import numpy as np
import wide
from reef import reef, split


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.c_[rng.normal(size=(40, 4)), np.ones(40)]
    y = np.sin(X[:, 0])
    # no square is on both sides of a split
    use, light, depth, square = reef()
    learn, ask = split(square, 0, 300)
    assert not set(square[learn]) & set(square[ask])
    assert (depth > 0).all() and light.shape == (use.sum(), 4)
    # with a small ridge, the kernel ridge goes through samples that lie far apart
    dials = inputs.fresh(None, 5, "lengths") | dict(ridge=jnp.array(-20.0))
    Z = jnp.asarray(X[:8] * 5)
    assert np.abs(inputs.predict(dials, Z, y[:8], Z, "lengths") - y[:8]).max() < 0.05
    # a training step never asks for a square that it has learned from
    sample = jnp.asarray(rng.integers(0, 9, 60))
    for k in range(20):
        a, b, counts = inputs.halves(jax.random.key(k), sample, True)
        assert not set(np.asarray(sample[a])) & set(np.asarray(sample[b])[np.asarray(counts)])  # fmt: skip
    # the stretches of a network without bends are the singular values of its matrix
    W = jnp.asarray(rng.normal(size=(5, 2)))
    big, small = inputs.stretches(dict(layers=[(W, jnp.zeros(2))]), jnp.asarray(X))
    assert np.allclose([big[0], small[0]], np.linalg.svd(W, compute_uv=False))
    # many random units come close to the closed forms
    many = wide.fresh(0, 200_000, 5)
    arc, both = wide.kernels(X[:6], X[:6])
    first = np.maximum(X[:6] @ np.asarray(many[0]).T, 0)
    assert np.abs(first @ first.T / 200_000 - arc).max() < 0.05 * arc.max()
    assert np.abs(wide.tangent(many, X[:6], X[:6]) - both).max() < 0.05 * both.max()
    # the tangent kernel is the inner product of the gradients
    few = wide.fresh(1, 6, 5)
    slope = jax.jacobian(wide.network)(few, jnp.asarray(X))
    flat = np.concatenate([np.asarray(s).reshape(40, -1) for s in slope], 1)
    assert np.allclose(flat @ flat.T, wide.tangent(few, X, X))
    assert np.allclose(wide.network(few, jnp.asarray(X)), 0)
    # the descent in one formula is the descent step by step
    K = wide.kernels(X, X)[1]
    size, alpha = 0.5 / np.linalg.eigvalsh(K)[-1], np.zeros(40)
    for _ in range(50):
        alpha += size * (y - K @ alpha)
    assert np.allclose(wide.descent(K, y, size, 50), alpha)
    print("all good")
