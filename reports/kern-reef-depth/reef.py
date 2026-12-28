"""What both pages share: the cells of the reef, their colours and depths, and a split by squares."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


def reef(day=0):
    """Which cells we use, their four colours (reflectances), their depths [m] and the number of the square of each."""
    with np.load(HERE / "data/reef.npz") as f:
        light, height = f["light"] / 1e4, f["height"]
    row, column = np.indices(height.shape)
    shore, slope = CONFIG["shore"]
    # the same cells on every day: those that were used on the first
    use = (height < -CONFIG["shallow"]) & (height > -CONFIG["deep"])
    use &= (light[0, 4] < CONFIG["dry"]) & (row < CONFIG["south"])
    use &= column > shore - slope * row
    down = -(-CONFIG["south"] // CONFIG["block"])  # squares from north to south
    square = row // CONFIG["block"] + down * (column // CONFIG["block"])
    assert square[use].max() < CONFIG["squares"], "more squares than reef.squares"
    return use, light[day, :4, use], -height[use].astype(float), square[use]


def split(square, seed, samples):
    """Cells to learn from, and cells to test on in a third of the squares."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.unique(square))
    hidden = np.isin(square, order[: len(order) // 3])
    return (
        rng.choice(np.flatnonzero(~hidden), samples, replace=False),
        rng.choice(np.flatnonzero(hidden), CONFIG["test"], replace=False),
    )


def logs(light):
    return np.log(np.maximum(light, CONFIG["smallest"]))


def scaled(values, learn):
    """The columns minus their mean, over their spread, both from the samples that we learn from."""
    return (values - values[learn].mean(0)) / values[learn].std(0)
