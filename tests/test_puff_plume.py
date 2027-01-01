"""The ragged plume: its gas is the leak's, and steady wind gives a smooth plume."""

import numpy as np
import pytest

from geobench.worlds.referees.gaussian_plume import gaussian_plume_column
from geobench.worlds.referees.puff_plume import puff_plume_column, wandering_gusts


CALM = {"strong": (0.0, 0.0), "lasts": (10.0, 10.0)}
STEADY = {
    "every": 1.0,
    "slow": CALM,
    "fast": CALM,
    "spread": {"near": 0.08, "bend": 1e-4},
    "wide": (1.0, 1.0),
    "uneven": (0.0, 0.0),
    "longer": {"reach": 0.5, "slowest": 1.0},
}
GUSTY = STEADY | {
    "slow": {"strong": (0.3, 0.3), "lasts": (100.0, 100.0)},
    "wide": (0.3, 2.5),
    "uneven": (0.8, 0.8),
}


@pytest.mark.parametrize("rule", [STEADY, GUSTY])
def test_the_gas_is_what_the_leak_let_go(rule) -> None:
    # the first puff gets half as far as the edge: 50 cells of 40 m at 4 m/s, 250 s
    gas = puff_plume_column(np.random.default_rng(3), 0.5, 4.0, 40.0, 100, rule)
    assert gas.min() >= 0
    np.testing.assert_allclose(gas.sum() * 40.0**2, 0.5 * 250, rtol=1e-3)


def test_a_steady_wind_makes_the_smooth_plume() -> None:
    rule = STEADY | {"longer": {"reach": 1.5, "slowest": 1.0}}
    gas = puff_plume_column(np.random.default_rng(0), 0.5, 4.0, 40.0, 60, rule)
    # per metre downwind there is Q / U, whatever way the wind blows
    at = (np.arange(60) - 29.5) * 40.0
    way = np.hypot(at[:, None], at[None, :])
    ring = (way > 400) & (way < 800)
    np.testing.assert_allclose(gas[ring].sum() * 40.0**2, 400 * 0.5 / 4.0, rtol=0.08)
    # and its densest cell at 600 m is that of the smooth plume, or a bit less, since
    # the wind is not along the grid
    smooth = gaussian_plume_column(0.5, 4.0, np.array([600.0]), np.array([0.0]), 40.0)
    densest = gas[(way > 560) & (way < 640)].max()
    assert 0.7 * smooth.max() < densest < 1.15 * smooth.max()


def test_gusts_remember_as_long_as_they_should() -> None:
    gusts = wandering_gusts(
        np.random.default_rng(1), 400_000, 1.0, (0.2, 0.2), (20.0, 20.0)
    )
    # spread 0.2, and a correlation of e⁻¹ after 20 s; 400,000 steps hold about
    # 10,000 independent gusts, so 1 % and 0.01 are one standard error
    assert gusts.std() == pytest.approx(0.2, rel=0.04)
    after = np.corrcoef(gusts[:-20], gusts[20:])[0, 1]
    assert after == pytest.approx(np.exp(-1), abs=0.04)


def test_the_same_seed_gives_the_same_plume() -> None:
    one, two = (
        puff_plume_column(np.random.default_rng(5), 1.0, 3.0, 40.0, 30, GUSTY)
        for _ in range(2)
    )
    np.testing.assert_array_equal(one, two)
