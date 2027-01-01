"""Ragged leaks in the unit of the pictures: the puffs of `geobench.worlds.referees`
with this report's settings."""

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.puff_plume import puff_plume_column


CONFIG = read_settings(__file__)


def ragged(rng, unit, size, wind, reach):
    """ppm m that 1 kg/h makes on `reach` x `reach` pixels with the source in the
    middle, the wind blowing anywhere. `unit` is the kg m-2 of 1 ppm m and `size` the
    side of a pixel in m."""
    return puff_plume_column(rng, 1 / 3600, wind, size, reach, CONFIG) / unit
