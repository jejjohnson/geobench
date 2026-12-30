"""The priors of a GEV, against the densities they stand for."""

import numpy as np
from scipy.stats import halfnorm, norm

from geobench.tutorials.gev import gev_log_prior


def test_the_log_prior_is_two_normals_and_a_half_normal():
    asked = {"centre": 60.0, "reach": 40.0, "spread": 50.0, "shape": 0.2}
    rng = np.random.default_rng(0)
    place, width, bend = (
        rng.normal(60, 40, 9),
        rng.uniform(1, 90, 9),
        rng.normal(0, 0.2, 9),
    )
    exact = (
        norm.logpdf(place, 60, 40)
        + halfnorm.logpdf(width, scale=50)
        + norm.logpdf(bend, 0, 0.2)
    )
    ours = gev_log_prior(asked)(location=place, scale=width, shape=bend)
    np.testing.assert_allclose(ours - ours[0], exact - exact[0], atol=1e-12)
