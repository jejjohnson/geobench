"""Tests of `geobench.tutorials.peaks`."""

import numpy as np
import pytest
from scipy.stats import expon

from geobench.tutorials.grids import GridPosterior
from geobench.tutorials.peaks import peak_level


def test_the_rare_peak_of_an_exponential_law_is_found():
    rng = np.random.default_rng(0)
    peaks = rng.exponential(2.0, size=3000)
    # the shape axis has one value, zero, so the law is exponential
    grid = GridPosterior(
        {"scale": (1.0, 3.0, 201), "shape": (0.0, 0.0, 1)},
        lambda scale, shape: 0 * scale,
        lambda y, scale, shape: expon.logpdf(y, scale=scale),
    )
    found = peak_level(
        peaks,
        1000,
        grid,
        lambda many, scale, shape: scale * np.log(many),
        period=100,
        rates=9,
        ends=(0.5, 0.05, 0.95),
    )
    # three peaks a year, so one in 300 passes the level
    middle, low, high = found["level"]
    assert middle == pytest.approx(2.0 * np.log(300), abs=0.4)
    assert low < 2.0 * np.log(300) < high
    assert (found["many"], found["shape"]) == (3000, 0.0)
