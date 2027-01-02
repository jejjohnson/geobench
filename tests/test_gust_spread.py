"""Taylor's law against its two ends and against a walk with the same gusts."""

import numpy as np

from geobench.worlds.referees.gust_spread import gust_spread


def test_it_is_straight_at_first_and_a_walk_in_the_end():
    assert np.isclose(gust_spread(1e-4, 0.5, 100.0), 0.5e-4, rtol=1e-5)
    assert np.isclose(
        gust_spread(1e6, 0.5, 100.0), np.sqrt(2 * 0.25 * 100 * 1e6), rtol=1e-3
    )
    assert gust_spread(0.0, 0.5, 100.0) == 0
    # the two branches meet
    near = gust_spread(np.array([0.0999, 0.1001]), 1.0, 100.0)
    assert np.isclose(near[1] / near[0], 0.1001 / 0.0999, rtol=1e-4)


def test_particles_with_such_gusts_spread_as_it_says():
    rng = np.random.default_rng(0)
    step, memory, size = 0.5, 20.0, 0.7
    keep = np.exp(-step / memory)
    gust, place = size * rng.normal(size=20_000), np.zeros(20_000)
    for _ in range(120):
        place += gust * step / 2
        gust = keep * gust + size * np.sqrt(1 - keep**2) * rng.normal(size=20_000)
        place += gust * step / 2
    assert np.isclose(place.std(), gust_spread(60.0, size, memory), rtol=0.03)
