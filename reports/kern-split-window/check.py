"""The formulas against slow versions of themselves. `python check.py`"""

import numpy as np
from geometry import places
from model import (
    columns,
    left_days,
    polynomial,
    powers,
    tree,
    waves,
    with_columns,
    with_kernel,
)

from geobench.tutorials.kernels import rbf
from geobench.tutorials.runs import rms


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(40, 4)), rng.normal(size=(7, 4))
    assert [len(powers(4, p)) for p in (1, 2, 3, 4)] == [5, 15, 35, 70]
    for p in (1, 2, 3):
        assert np.allclose(columns(A, p) @ columns(B, p).T, polynomial(A, B, p))
        one, two = (
            with_columns(0.3, lambda Z, p=p: columns(Z, p)),
            with_kernel(0.3, lambda a, b, p=p: polynomial(a, b, p)),
        )
        assert np.allclose(one(A, A[:, 0] ** 2, B), two(A, A[:, 0] ** 2, B))
    slow = np.array(
        [[np.exp(-((a - b) ** 2).sum() / 2 / 1.5**2) for b in B] for a in A]
    )
    assert np.allclose(rbf(A, B, 1.5), slow)
    many = (
        waves(A, rng.normal(size=(200_000, 4)) / 1.5)
        @ waves(B, rng.normal(size=(200_000, 4)) / 1.5).T
    )
    W = rng.normal(size=(200_000, 4)) / 1.5
    assert (
        abs(waves(A, W) @ waves(B, W).T - slow).max() < 0.02 < abs(many - slow).max()
    )  # the same waves on both sides, or it fails
    # a tree finds one step, in the right column and at the right place
    x = rng.uniform(size=(400, 3))
    assert np.allclose(
        tree(x, (x[:, 1] > 0.5) * 2.0, np.array([[0.1, 0.2, 0.9], [0.9, 0.8, 0.1]])),
        [0, 2],
    )
    # a day never sees its own readings
    d = dict(X=A, y=A[:, 0].copy(), day=np.repeat(range(4), 10))
    first = left_days(d, with_columns(0.1, lambda Z: columns(Z, 1)))
    d["y"][:10] += 100
    assert np.allclose(
        first[:10], left_days(d, with_columns(0.1, lambda Z: columns(Z, 1)))[:10]
    )
    # the slant of a place 60 degrees of longitude away from the satellite, on the equator: 60 degrees, and a bit for the triangle
    place = type(
        "Place",
        (),
        dict(
            semi_major_axis=6378137.0,
            semi_minor_axis=6356752.31414,
            perspective_point_height=35786023.0,
            longitude_of_projection_origin=-75.0,
        ),
    )
    grid = dict(
        goes_imager_projection=place, x=np.array([-1.0, 1.0]), y=np.array([1.0, -1.0])
    )
    slant = places(grid, np.array([0.0, 0.0, 0.0]), np.array([-15.0, -135.0, -75.0]))[2]
    triangle = 60 + np.degrees(
        np.arctan(np.sin(np.pi / 3) / (42164160 / 6378137 - np.cos(np.pi / 3)))
    )
    assert np.allclose(slant, [triangle, triangle, 0], atol=1e-3)
    print("fine", rms(first - A[:, 0]))
