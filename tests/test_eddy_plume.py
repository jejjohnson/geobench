"""The plume in eddies: the wind has no divergence, and the gas is the leak's."""

import numpy as np
import pytest

from geobench.worlds.referees.eddy_plume import (
    Eddies,
    eddy_plume_column,
    wind_with_height,
)


RULE = {
    "step": 4.0,
    "puffs": 6,
    "roughness": 0.01,
    "surface_share": 0.05,
    "mixing": 1.0,
    "start": 8.0,
    "longer": 1.3,
    "waves": 32,
    "smallest": 16,
    "flat": (0.5, 2.0),
    "turns": 1.0,
}


def test_the_wind_grows_up_to_the_top_of_the_surface_layer() -> None:
    wind = wind_with_height(np.array([1.0, 10.0, 50.0, 900.0]), 3.0, 0.01, 1000, 0.05)
    # 3 ln(101) / ln(1001), 3, 3 ln(5001) / ln(1001), and the same above 50 m
    np.testing.assert_allclose(wind, [2.0040, 3.0, 3.6986, 3.6986], atol=1e-3)


def test_the_eddies_have_no_divergence_and_stay_in_the_layer() -> None:
    depth, step = 800.0, 1.0
    eddies = Eddies(np.random.default_rng(4), depth, 0.6, RULE)
    x, y, z = np.random.default_rng(5).uniform(0, 1, (3, 50)) * [[3e3], [3e3], [700.0]]
    z += 50
    slope = lambda k, at: (
        (
            eddies(*(a + step * (i == k) for i, a in enumerate(at)), 30.0)[k]
            - eddies(*(a - step * (i == k) for i, a in enumerate(at)), 30.0)[k]
        )
        / (2 * step)
    )
    parts = np.array([slope(k, (x, y, z)) for k in range(3)])
    # float32 waves: an error of 1e-4 in slopes of about 1e-2
    assert np.abs(parts.sum(0)).max() < 0.05 * np.abs(parts).max()
    for end in (0.0, depth):
        _, _, up = eddies(x, y, np.full(50, end), 30.0)
        assert np.abs(up).max() < 1e-4


def test_the_strength_is_that_of_the_vertical_wind() -> None:
    rng = np.random.default_rng(6)
    at = rng.uniform(0, 1, (3, 4000)) * [[2e5], [2e5], [1000.0]]
    up = [
        Eddies(np.random.default_rng(s), 1000.0, 0.6, RULE)(*at, 0.0)[2] for s in (1, 2)
    ]
    # 32 waves don't all have the same share: 10 %
    assert np.std(up) == pytest.approx(0.6, rel=0.1)


@pytest.fixture(scope="module")
def plumes():
    make = lambda seed: eddy_plume_column(
        np.random.default_rng(seed), 0.5, 3.0, 800.0, 0.5, 40.0, (80, 60), (40, 5), RULE
    )
    return [make(s) for s in range(12)]


def test_the_gas_moves_on_with_a_wind_between_ground_and_layer(plumes) -> None:
    gas = np.array(plumes)
    assert gas.min() >= 0
    # nothing upwind of the leak but the width of a puff
    assert gas[:, :, :2].sum() < 0.01 * gas.sum()
    # kg on each metre of way, 1,000 to 2,000 m downwind: the leak over the gas's speed,
    # which lies between the wind at 10 m and the 1.2 times of the mixed layer; the
    # mean of 12 plumes is good to about 10 %
    line = gas[:, :, 30:55].sum(1).mean() * 40.0
    assert 0.9 * 3.0 < 0.5 / line < 1.45 * 3.0


def test_the_same_seed_gives_the_same_plume(plumes) -> None:
    again = eddy_plume_column(
        np.random.default_rng(3), 0.5, 3.0, 800.0, 0.5, 40.0, (80, 60), (40, 5), RULE
    )
    np.testing.assert_array_equal(again, plumes[3])


def test_the_last_columns_hold_no_gas_that_has_left(plumes) -> None:
    ends = np.array(plumes)[:, :, -12:].sum(1).mean(0)
    assert ends[-1] < 2 * ends[:-3].mean()
