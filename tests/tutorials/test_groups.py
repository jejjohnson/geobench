"""Groups of touching pixels."""

import numpy as np

from geobench.tutorials.groups import touching_groups


def test_corners_touch_and_small_groups_are_dropped() -> None:
    mask = np.zeros((6, 6), bool)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = True  # a diagonal of three
    mask[0, 5] = True  # one pixel by itself
    mask[4:6, 4:6] = True  # a block of four

    names, count = touching_groups(mask, 3)
    assert count == 2
    assert (names > 0).sum() == 7
    assert names[0, 5] == 0
    assert names[0, 0] == names[2, 2] != names[4, 4] > 0
    assert touching_groups(mask)[1] == 3


def test_an_empty_mask_has_no_groups() -> None:
    names, count = touching_groups(np.zeros((3, 4), bool), 2)
    assert count == 0
    assert not names.any()
