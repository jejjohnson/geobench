"""The components and the ways back against slow versions of themselves. `python check.py`"""

import numpy as np
from layer import curved, profiles, some, straight, warm_layer

from geobench.tutorials.kernels import KernelComponents, typical_distance


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A, new = rng.normal(size=(60, 5)) * [3, 2, 1, 0.5, 0.2], rng.normal(size=(7, 5))
    mean, H = A.mean(0), np.eye(60) - 1 / 60
    # without a length it is the PCA of the textbook, also for new rows, and the straight way back is its rebuilding
    _, s, V = np.linalg.svd(A - mean, full_matrices=False)
    plain = KernelComponents(A, 3)
    assert np.allclose(plain.values, s[:3] ** 2) and np.allclose(
        plain.share, s[:3] ** 2 / (s**2).sum()
    )
    assert np.allclose(abs(plain(new)), abs((new - mean) @ V[:3].T))
    assert np.allclose(
        straight(plain.scores, A, plain(new)), mean + (new - mean) @ V[:3].T @ V[:3]
    )
    # with a length: all components together give the centred matrix back, and an old row lands on its place
    K = np.exp(-((A[:, None] - A) ** 2).sum(-1) / 8)
    bent = KernelComponents(A, 59, 2.0)
    assert np.allclose(bent.scores @ bent.scores.T, H @ K @ H) and np.allclose(
        bent.scores.mean(0), 0
    )
    assert np.allclose(bent(A[:4]), bent.scores[:4], atol=1e-6)
    # a very long length is PCA again
    long = KernelComponents(A, 2, 1e3)
    assert np.allclose(
        abs(long.scores * 1e3), abs(plain.scores[:, :2]), rtol=1e-3, atol=1e-3
    )
    # the curved way back draws a parabola, where the straight one can't
    t = np.linspace(-1, 1, 40)[:, None]
    assert (
        abs(curved(t, t**2, t, 1e-6) - t**2).max()
        < 0.01
        < 0.3
        < abs(straight(t, t**2, t) - t**2).max()
    )
    assert np.isclose(typical_distance(np.array([[0.0], [1.0], [3.0]])), 2)
    # the depth of 20 °C: between two thermometers, at the surface, and with a cold surface
    depth = np.array([0.0, 20, 40])
    X = np.array([[25.0, 21, 19], [30, 10, 5], [19, 18, 17]])
    assert np.allclose(warm_layer(X, depth), [30, 10, 0])
    d = profiles()
    q = some(d, 0, 2005, 100)
    assert (
        len(np.unique(q)) == len(q)
        and d["year"][q].max() < 2005
        and d["X"].shape[1] == len(d["depth"])
    )
    print("fine")
