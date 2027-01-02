"""Series of different lengths: one factor says what each series' own law says."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from geobench.tutorials.prefixes import prefix_surprise


def test_each_series_has_its_own_density() -> None:
    x = np.arange(9.0)
    c = 2 * np.exp(-np.abs(x[:, None] - x) / 3) + 0.1 * np.eye(9) + 0.5 * np.outer(x, x)
    rng = np.random.default_rng(0)
    series = [rng.normal(size=n) for n in (3, 7, 1, 5)]  # none is as long as C
    wanted = [
        -multivariate_normal(np.zeros(n), c[:n, :n]).logpdf(y)
        for n, y in ((len(y), y) for y in series)
    ]
    np.testing.assert_allclose(prefix_surprise(c, series), wanted, rtol=1e-10)


def test_no_covariance_no_answer() -> None:
    with pytest.raises(np.linalg.LinAlgError):
        prefix_surprise(-np.eye(2), [np.zeros(2)])
