"""What the pages compute, against cases with a known answer. `python check.py`

`train.py` needs JAX, so its two formulas are checked by `env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python check.py jax`.
"""

import sys

import numpy as np
from track import centred, cka, hsic, looks, standard, table


def measures(rng):
    x = rng.normal(size=400)
    s = 0.6 * x + rng.normal(size=400)
    r = np.corrcoef(x, s)[0, 1]
    # with products as kernels, CKA is the squared correlation
    assert np.isclose(cka(table(x, "line"), table(s, "line")), r**2)
    # HSIC as a trace
    K, L, H = table(x, 1.0), table(s, 1.0), np.eye(400) - 1 / 400
    assert np.isclose(hsic(K, L), np.trace(K @ H @ L @ H) / 400**2)
    # with the distance kernel, CKA is the squared distance correlation (Székely et al., 2007)
    a, b = (np.abs(v[:, None] - v) for v in (x, s))
    a, b = centred(a), centred(b)
    known = (a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean())
    assert np.isclose(cka(table(x, "distance"), table(s, "distance")), known)
    # a parabola: no correlation, and a link
    y = x**2 - x**3 * (x**2 * x).mean() / (x**6).mean()
    assert cka(table(standard(y), 1.0), K) > 0.1


def permutations(rng):
    from link import chance

    # without a link, one test in twenty says yes
    pairs = [rng.normal(size=(2, 40)) for _ in range(400)]
    yes = np.mean([chance(table(x, 1.0), table(s, 1.0), rng) <= 0.05 for x, s in pairs])
    assert 0.02 < yes < 0.09, yes


def regression(rng):
    from forget import forgetful, penalty

    from geobench.tutorials.kernels import rbf

    Z, s = rng.normal(size=(120, 2)), standard(rng.normal(size=120))
    y = Z[:, 0] + s**2 + 0.1 * rng.normal(size=120)
    M, K = penalty(s, 0.5), rbf(Z, Z, 4.0)
    plain, forgets = forgetful(Z, y, M, [0, 50.0], 4.0, 0.1)
    assert np.allclose((K + 0.1 * np.eye(120)) @ plain, y - y.mean())

    # the weights are at the bottom of the loss: every step away costs more
    def loss(w):
        f = K @ w
        return ((y - y.mean() - f) ** 2).mean() + 0.1 / 120 * w @ f + 50 * f @ M @ f

    for _ in range(20):
        assert loss(forgets + 1e-2 * rng.normal(size=120)) > loss(forgets)


def components(rng):
    from steer import steered

    X, t = rng.normal(size=(150, 3)) * [3, 1, 1], rng.normal(size=150)
    X[:, 0] += 3 * t
    linked = lambda g: np.abs(np.corrcoef(steered(X, t, g, 1)(X)[:, 0], t)[0, 1])
    assert linked(-1000) < 0.15 < 0.5 < linked(1000)
    # plain kernel PCA: uncorrelated components, the largest variance first
    Z = steered(X, t, 0, 3)(X)
    C = Z.T @ Z / len(Z)
    assert np.allclose(C, np.diag(np.diag(C)), atol=1e-10)
    assert (np.diff(np.diag(C)) < 0).all() and np.allclose(Z.mean(0), 0)


def batches(rng):
    import train

    x = rng.normal(size=(60, 3)).astype("float32")
    s = rng.normal(size=(60, 1)).astype("float32")
    K, L = train.table(x, 1.0), train.table(s, 0.5)
    assert np.isclose(train.hsic(K, L, True), hsic(table(x, 1.0), table(s, 0.5)), atol=1e-6)  # fmt: skip
    # the unbiased one is a mean over all sets of four looks: count them for six looks
    from itertools import permutations as ways

    A, B = (np.asarray(v[:6, :6], float) for v in (K, L))
    sets = list(ways(range(6), 4))
    h = [A[i, j] * (B[i, j] + B[q, r] - 2 * B[i, q]) for i, j, q, r in sets]
    assert np.isclose(train.hsic(K[:6, :6], L[:6, :6], False), np.mean(h), atol=1e-5)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    if "jax" in sys.argv:
        batches(rng)
    else:
        for check in (measures, permutations, regression, components):
            check(rng)
        d = looks()
        assert d["heat"].shape == (len(d["water"]), 22) and len(set(d["passage"])) == 12
        assert np.abs(d["angle"]).max() <= 1 and 140 < d["heat"].min() < d["heat"].max() < 320  # fmt: skip
        assert 0 < d["water"].min() < d["water"].max() < 80
    print("fine")
