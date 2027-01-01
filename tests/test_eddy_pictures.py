"""The leak that changes, seen more than once: the gas is the leak's."""

import numpy as np
import pytest

from geobench.worlds.referees.eddy_pictures import eddy_pictures


RULE = {
    "step": 4.0,
    "puffs": 6,
    "roughness": 0.01,
    "surface_share": 0.05,
    "mixing": 1.0,
    "start": 8.0,
    "waves": 32,
    "smallest": 16,
    "flat": (0.5, 2.0),
    "turns": 1.0,
}


def pictures(seed=1, times=(300.0, 480.0), releases=(0.0, 120.0, 400.0)):
    return eddy_pictures(
        np.random.default_rng(seed),
        times,
        np.array(releases),
        wind_10m=3.0,
        depth=800.0,
        strength=0.5,
        cell_size=100.0,
        cells=(40, 60),
        source=(20.0, 10.0),
        rule=RULE,
    )


def test_each_picture_holds_what_has_left_by_then() -> None:
    gas = pictures()
    assert gas.shape == (2, 2, 40, 60)
    # nothing leaves the box of 4 x 5 km in 8 minutes of 3 m/s, so a leak of 1 kg/s puts
    # as many kg into a picture as seconds have passed in each span
    held = gas.sum((2, 3)) * 100.0**2
    np.testing.assert_allclose(held, [[120, 180], [120, 280]], rtol=1e-6)


def test_gas_that_left_first_is_further_away() -> None:
    along = pictures()[1].sum(1) @ np.arange(60)
    share = pictures()[1].sum((1, 2))
    early, late = along / share
    assert early > late + 3  # cells


def test_the_same_seed_gives_the_same_gas() -> None:
    np.testing.assert_array_equal(pictures(), pictures())
    assert not np.allclose(pictures(), pictures(seed=2))


def test_a_picture_before_the_leak_is_refused() -> None:
    with pytest.raises(ValueError, match="before any gas"):
        pictures(times=(0.0, 300.0))
