"""The worth of a sum over places that share their years, where the answer is known."""

import numpy as np

from geobench.tutorials.evidence import shared_evidence_worth


GRID = np.linspace(-0.4, 0.6, 51)
STEP = GRID[1] - GRID[0]


def parabolas(tops, sharp):
    """Each year has its own parabola, with its top at `tops`: (1, grid, year)."""
    return -0.5 * sharp * (GRID[:, None] - tops)[None] ** 2


def test_the_worth_of_parabolas_is_known():
    # curvature N h, slopes h (m_n - mean): worth N / (h sum (m_n - mean)^2)
    tops, sharp = 0.1 + np.array([-0.2, -0.1, 0.0, 0.1, 0.2]), 4.0
    years = parabolas(tops, sharp)
    worth = shared_evidence_worth(years.sum(-1), years, STEP)
    np.testing.assert_allclose(worth, 5 / (4 * 0.1), rtol=1e-9)


def test_copies_of_one_place_are_worth_one_place():
    years = parabolas(np.random.default_rng(0).normal(0.1, 0.1, 40), 100.0)
    one = shared_evidence_worth(years.sum(-1), years, STEP)
    seven = shared_evidence_worth(7 * years.sum(-1), 7 * years, STEP)
    np.testing.assert_allclose(seven, one / 7, rtol=1e-9)


def test_strangers_keep_all_of_their_evidence():
    # a year's top scatters with variance 1 / sharp, as a normal law says
    rng, sharp = np.random.default_rng(1), 100.0
    years = sum(parabolas(rng.normal(0.1, 0.1, 400), sharp) for _ in range(30))
    worth = shared_evidence_worth(years.sum(-1), years, STEP)
    # the sum of 400 squares scatters by sqrt(2 / 400) = 0.07
    np.testing.assert_allclose(worth, 1, atol=0.25)


def test_a_top_at_the_end_of_the_grid_is_read_one_point_in():
    tops = np.array([1.9, 2.0, 2.1])
    years = parabolas(tops, 2.0)
    worth = shared_evidence_worth(years.sum(-1), years, STEP)
    np.testing.assert_allclose(worth, 3 / (2 * 0.02), rtol=1e-6)
