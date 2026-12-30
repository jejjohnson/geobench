"""The count of patterns against identities it has to fulfil. `python check.py`"""

import numpy as np
from patterns import NAMES, NOISE, few_places, held, kernel, readings, solve_map


if __name__ == "__main__":
    places, _, seen, y = readings(2015, 400)
    X, new = places[seen], places[::50]
    for name in NAMES:
        K, across = kernel(name, X, X, 2, 0.8), kernel(name, new, X, 2, 0.8)
        values = np.linalg.eigvalsh(K)
        hat = np.linalg.solve(K + NOISE**2 * np.eye(400), K)
        # the count is the trace of the smoother, so the mean variance at the readings is noise x count / readings
        variance = np.diag(K - K @ np.linalg.solve(K + NOISE**2 * np.eye(400), K))
        assert np.isclose(held(values), np.trace(hat)) and np.isclose(
            variance.mean(), NOISE**2 * held(values) / 400
        )
        assert 0 < held(values) < 400 and np.isclose(values.sum(), 400 * 0.8**2)
        # bumps at every place: nothing is left out
        assert np.allclose(
            few_places(name, X, X, new, y, 2, 0.8), solve_map(K, across, y), atol=1e-4
        )
    print("fine")
