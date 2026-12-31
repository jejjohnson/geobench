"""Which passes the map of a day may use."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.core.task import Task, task_of


DAY = np.datetime64("2017-03-01")


def test_each_task_ends_its_observations():
    assert Task("reanalysis").last(DAY) is None
    assert Task("analysis").last(DAY) == DAY
    assert Task("forecast", 2).last(DAY) == np.datetime64("2017-02-27")


@pytest.mark.parametrize(
    ("name", "lead", "match"),
    [
        ("nowcast", None, "must be one of"),
        ("forecast", None, "positive lead_days"),
        ("forecast", 0, "positive lead_days"),
        ("analysis", 3, "only a forecast"),
    ],
)
def test_a_task_that_makes_no_sense_is_refused(name, lead, match):
    with pytest.raises(ValueError, match=match):
        Task(name, lead)


def test_a_run_comes_before_its_experiment():
    whole = {"task": "forecast", "lead_days": 5}
    assert task_of({"task": "analysis"}, whole) == Task("analysis")
    assert task_of({}, whole) == Task("forecast", 5)
    with pytest.raises(KeyError, match="name no task"):
        task_of({}, {})
