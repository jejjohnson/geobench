"""The kernel, the formula for hidden stretches and the known tides, against cases with a known answer.

env PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python check.py
"""

import jax.numpy as jnp
import numpy as np
from fit import CYCLES, held_out, known, mixture, peaks, slope


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t = np.arange(480) / 8
    day = np.arange(960) / 8
    signal = np.cos(2 * np.pi * CYCLES["M2"] * day + 1) + 0.5 * np.cos(2 * np.pi * CYCLES["O1"] * day)  # fmt: skip
    y = signal[:480] + 0.1 * rng.normal(size=480)
    # least squares with the right frequencies finds the two tides
    assert np.abs(known(t, y, day[480:]) - signal[480:]).max() < 0.25
    # the peaks lie within a tenth of a turn over the record
    assert np.abs(np.sort(peaks(y, 2)[0]) - [CYCLES["O1"], CYCLES["M2"]]).max() < 0.1 / 60  # fmt: skip
    # a valid kernel, with the sum of the weights at lag zero
    dials = jnp.array([*np.log([0.5, 0.1]), 1.93, 0.93, *np.log([0.002, 0.01]), np.log(0.01)])  # fmt: skip
    K = np.asarray(mixture(t[:, None] - t, dials, 2))
    assert np.isclose(K[0, 0], 0.6) and np.linalg.eigvalsh(K).min() > -1e-10
    # hidden stretches, from fits without them
    errors, rows = np.zeros(480), np.arange(480).reshape(3, 160)
    for out in rows:
        kept = np.setdiff1d(np.arange(480), out)
        A = K[np.ix_(kept, kept)] + 0.01 * np.eye(320)
        errors[out] = y[out] - K[np.ix_(out, kept)] @ np.linalg.solve(A, y[kept])
    value, change = slope(dials, "mixture", 2, 20, t, y)
    assert np.isclose(value, np.sqrt((errors**2).mean()), rtol=1e-7)
    for i in range(7):
        up, down = (held_out(dials.at[i].add(s), "mixture", 2, 20, t, y) for s in (1e-6, -1e-6))  # fmt: skip
        assert np.isclose(change[i], (up - down) / 2e-6, rtol=1e-3, atol=1e-6), i
    print("all good")
