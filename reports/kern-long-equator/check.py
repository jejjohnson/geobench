"""The formula for whole floats against fits without them, and the gradient against small steps.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python check.py
"""

import jax.numpy as jnp
import numpy as np
from fit import SETS, case, floats, groups, held_out, inputs, matern, slope


def left_out(X, y, numbers, logs, ridge):
    """The errors of each float from a fit without it, one after the other."""
    errors = np.zeros(len(y))
    for number in np.unique(numbers):
        out = numbers == number
        A = matern(X[~out], X[~out], logs) + ridge * jnp.eye((~out).sum())
        errors[out] = y[out] - matern(X[out], X[~out], logs) @ jnp.linalg.solve(
            A, y[~out]
        )
    return np.sqrt((errors**2).mean())


if __name__ == "__main__":
    d = floats()
    which = SETS["and the hour"]
    X, y, rows, _, _ = case(d, inputs(d), 0, 200)
    y = y - y.mean()
    numbers = np.zeros(len(y), int)
    for number, row in enumerate(rows):
        numbers[row[row >= 0]] = number
    assert (groups(numbers) == rows).all()
    dials = jnp.log(jnp.array([3.0, 0.6, 5.0, 2.0, 0.1]))
    fast = held_out(dials, which, X, y, rows)
    assert np.isclose(fast, left_out(X, y, numbers, dials[:4], 0.1), rtol=1e-8)
    change = np.asarray(slope(dials, which, X, y, rows)[1])
    for i in range(5):
        up, down = (dials.at[i].add(s) for s in (1e-5, -1e-5))
        slow = (
            held_out(up, which, X, y, rows) - held_out(down, which, X, y, rows)
        ) / 2e-5
        assert np.isclose(change[i], slow, rtol=1e-4, atol=1e-7), i
    print("all good")
