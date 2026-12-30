"""The attention against slow versions of itself. `python check.py`"""

import numpy as np
from waves import (
    LEARN,
    WEEKS,
    asks,
    attend,
    flat,
    learn,
    loss,
    low_rank,
    maps,
    nearest_only,
    pairs,
    patches,
    random_waves,
    softmax,
    start,
)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    old, new = rng.uniform(-10, 10, (40, 2)), rng.uniform(-10, 10, (7, 2))
    # at the start, a head is the kernel smoother of tutorial 5.4
    heads, _ = start([1.5])
    w = np.exp(-0.5 * ((new[:, None] - old) ** 2).sum(-1) / 1.5**2)
    assert np.allclose(attend(*heads[0], new, old), w / w.sum(1, keepdims=True))
    # the gradient against differences, with two heads
    v = flat(*start([2.0, 3.0]))
    v = v + 0.05 * rng.normal(size=v.shape) / 5
    Y, B = rng.normal(size=(6, 40)), rng.normal(size=(6, 7))
    _, g = loss(v, new, old, Y, B)
    step = 1e-6 * np.eye(len(v))
    slow = [
        (loss(v + s, new, old, Y, B)[0] - loss(v - s, new, old, Y, B)[0]) / 2e-6
        for s in step
    ]
    assert np.allclose(g, slow, atol=1e-6)
    # waves that move 3 degrees to the west: the head must look 3 degrees to the east
    line = np.c_[np.arange(-25, 25, 0.5), np.zeros(100)]
    phase, size = rng.uniform(0, 6.3, (60, 1, 12)), rng.normal(size=(60, 1, 12))
    long = np.linspace(0.3, 1.5, 12)
    wave = lambda x: (size * np.cos(long * x[None, :, None] + phase)).sum(-1)
    middle = np.arange(25, 75)
    look = {}
    for width in (1.0, 3.0):
        (heads, mix), _ = learn(
            [width],
            line[middle],
            line,
            wave(line[:, 0]),
            wave(line[middle, 0] + 3),
            bend=False,
        )
        look[width] = (
            attend(*heads[0], line[middle], line) @ line[:, 0] - line[middle, 0]
        )
    assert np.allclose(look[3.0], 3, atol=0.1) and mix[0] > 0.95
    assert (
        abs(look[1.0] - 3).min() > 1
    )  # a head that starts narrow doesn't see so far, and gets stuck
    # the cheap versions become exact
    P = softmax(rng.normal(size=(50, 30)))
    assert (
        np.allclose(nearest_only(P, 30), P)
        and np.isclose(nearest_only(P, 1).max(1), 1).all()
    )
    U, V = low_rank(P, [30], rng)[30]
    assert np.allclose(U @ V, P)
    q, k = rng.normal(size=(2, 20, 2))
    U, V = random_waves(q, k, 200_000, rng)
    assert np.allclose(
        U @ V.T, np.exp(-0.5 * ((q[:, None] - k) ** 2).sum(-1)), atol=0.02
    )
    # the maps: no map that we learn from comes after 2022, and a patch is what is around the place
    D = maps()
    (A, B), (C, E) = pairs(D["Z"])
    assert len(A) == len(B) == LEARN - WEEKS and len(C) == len(E) == 104 - WEEKS
    with np.load("data/level.npz") as d:
        year = (
            d["day"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        )
    assert year[LEARN - 1] == 2022 and year[LEARN] == 2023
    row = 30
    q = np.flatnonzero(np.nonzero(D["sea"])[0] == row)
    patch = patches(D, A[:3], row)[:, 50].reshape(3, 7, 29)
    i = q[50]
    assert np.allclose(patch[:, 3, 4], A[:3, i])
    j = np.flatnonzero(np.isclose(D["at"], D["at"][i] + [5, -1]).all(1))[0]
    assert np.allclose(patch[:, 1, 14], A[:3, j])
    assert asks(D["at"]).shape[1] == 11
    print("fine")
