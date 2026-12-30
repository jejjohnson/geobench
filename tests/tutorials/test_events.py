"""The day of the peak of each event."""

import numpy as np

from geobench.tutorials.events import peak_days


def test_the_peak_is_found_inside_its_own_event():
    # two events, 3 to 5 (with a quiet day in between) and 9; the first peak comes first
    rain = np.array([0, 4, 0, 30, 2, 12, 0, 0, 0, 8, 0], float)
    assert peak_days(rain, 5.0, np.array([5, 9])).tolist() == [3, 9]


def test_one_event_that_is_the_whole_record():
    assert peak_days(np.array([6.0, 8.0, 7.0]), 5.0, np.array([2])).tolist() == [1]
