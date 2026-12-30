"""The three ways against slow versions of themselves. `python check.py`"""

import numpy as np
from buoys import (
    RADIUS,
    along_surface,
    average,
    east_north,
    fair,
    folds,
    hours,
    kernel,
    left_out,
    local_line,
    on_globe,
    solve,
    squares,
)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    old, new = (
        np.c_[rng.uniform(-50, 50, 60), rng.uniform(-90, -20, 60)],
        np.c_[rng.uniform(-50, 50, 7), rng.uniform(-90, -20, 7)],
    )
    y = rng.normal(20, 5, 60)
    d = np.array(
        [
            [np.linalg.norm(on_globe(a[None])[0] - on_globe(b[None])[0]) for b in old]
            for a in new
        ]
    )
    assert np.allclose(np.sqrt(squares(new, old)), d)
    # one degree of latitude is 111 km, and east is east
    assert np.isclose(
        squares(np.array([[0.0, 0]]), np.array([[1.0, 0]]))[0, 0] ** 0.5,
        111.2,
        atol=0.1,
    )
    step = east_north(np.array([[40.0, -29], [41, -30]]), np.array([40.0, -30]))
    assert (
        step[0, 0] > 80
        and abs(step[0, 1]) < 1
        and step[1, 1] > 110
        and abs(step[1, 0]) < 1e-6
    )
    for shape in ("bell", "kink"):
        for h in (300.0, 1500.0):
            k = np.exp(-0.5 * (d / h) ** 2) if shape == "bell" else np.exp(-d / h)
            assert np.allclose(
                average(old, y, new, h, shape),
                [sum(a * b for a, b in zip(w, y, strict=True)) / sum(w) for w in k],
            )
            crowd = np.array(
                [kernel(squares(old, old[[n]]), h, shape).sum() for n in range(60)]
            )
            assert np.allclose(
                fair(old, y, new, h, shape),
                [(w / crowd) @ y / (w / crowd).sum() for w in k],
            )
            # the line is a least-squares fit with weights
            for i, w in enumerate(k):
                A = np.c_[np.ones(60), east_north(old, new[i])] * np.sqrt(w)[:, None]
                slow = np.linalg.lstsq(A, y * np.sqrt(w), rcond=1e-14)[0][0]
                assert np.isclose(
                    local_line(old, y, new[[i]], h, shape, small=0)[0], slow, rtol=1e-4
                )
            K = kernel(squares(old, old), h, shape) + 0.01 * np.eye(60)
            assert np.allclose(
                solve(old, y, new, h, 0.01, shape),
                y.mean() + k @ np.linalg.inv(K) @ (y - y.mean()),
            )
    # a flat field stays flat, and a line gives back a slope that an average flattens
    near = np.c_[rng.uniform(0, 5, 80), rng.uniform(-30, -25, 80)]
    edge = np.array([[5.0, -27.5]])
    slope = near[:, 0]
    assert (
        abs(local_line(near, slope, edge, 200.0, small=0)[0] - 5)
        < 0.02
        < 0.5
        < 5 - average(near, slope, edge, 200.0)[0]
    )
    arc = RADIUS * np.arccos(
        np.clip(on_globe(new) @ on_globe(old).T / RADIUS**2, -1, 1)
    )
    w = np.exp(-0.5 * (arc / 700) ** 2)
    assert np.allclose(along_surface(old, y, new, 700.0), w @ y / w.sum(1))
    # nobody sees a buoy that is hidden: if we change it, only its own error changes
    hour = hours()[0]
    other = dict(hour, y=hour["y"].copy())
    other["y"][0] += 100
    same = folds(len(hour["y"])) == folds(len(hour["y"]))[0]
    change = left_out(other, average, 200.0) - left_out(hour, average, 200.0)
    assert np.isclose(change[0], -100) and np.allclose(change[same][1:], 0)
    print("fine")
