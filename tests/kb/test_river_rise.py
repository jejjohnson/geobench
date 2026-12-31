"""When a river begins to rise: the reader of the gauges, the rises told from their
crests, the alarms, and the hours they lose, on rivers whose rises are known."""

from __future__ import annotations

import dataclasses
import zipfile
from pathlib import Path

import numpy as np
import pytest

from geobench.core.fields import AlarmedSeries, read_columns, write_columns
from geobench.kb import knowledge
from geobench.kb.backends.numpy import alarms
from geobench.kb.runners import river_rise
from geobench.worlds.observers.rivers import (
    GaugeRecord,
    Rises,
    find_rises,
    parts_by_rises,
    read_gauge,
)


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
FOUND = {"smoothed_over": 1, "least_rise": 0.3, "least_fall": 0.1, "start_share": 0.1}
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)


# --- the record ---


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "levels.zip"
    rows = "time,level\n2022-04-01T00:00:00+00:00,1.3\n2022-04-01T02:30:00+00:00,2.5\n"
    with zipfile.ZipFile(path, "w") as made:
        made.writestr("data/river.csv", rows)
        made.writestr("data/other.csv", rows)
    return path


def test_the_lowest_value_is_a_level_or_a_missing_one(archive):
    gauge = read_gauge(archive, "river.csv", lowest_is_missing=False)
    # 2022-04-01 is day 19083 since 1970
    assert (gauge.hours - 19083 * 24).tolist() == [0.0, 2.5]
    assert gauge.levels.tolist() == [1.3, 2.5]
    gauge = read_gauge(archive, "river.csv", lowest_is_missing=True)
    assert (gauge.levels.tolist(), gauge.lowest) == ([2.5], 1.3)


def test_a_table_that_is_not_there_is_an_error(archive):
    with pytest.raises(ValueError, match=r"0 tables named river\.txt"):
        read_gauge(archive, "river.txt", lowest_is_missing=False)


def test_rises_are_told_from_their_crests():
    # two rises, a bump too low to count, and a dip on the way up that ends nothing
    levels = [1.0, 1.0, 1.6, 1.55, 2.0, 1.4, 1.0, 1.2, 1.0, 1.02, 1.5, 1.5, 1.0]
    hours = np.arange(13.0)
    hours[10:] += 9.0
    rises = find_rises(GaugeRecord(hours, np.array(levels), 1.0), **FOUND)
    # the second starts at 1.02, the last reading within a tenth of the way up
    assert rises.starts.tolist() == [1.0, 9.0]
    assert rises.crests.tolist() == [4.0, 19.0]
    np.testing.assert_allclose(rises.heights, [1.0, 0.5])
    assert rises.longest_gaps.tolist() == [1.0, 10.0]


def test_a_level_river_has_no_rises():
    flat = GaugeRecord(np.arange(5.0), np.ones(5), 1.0)
    assert find_rises(flat, **FOUND).starts.size == 0


def test_an_echo_of_one_reading_is_no_rise():
    levels = np.array([1.0, 1.0, 5.0, 1.0, 1.0])
    gauge = GaugeRecord(np.arange(5.0), levels, 1.0)
    assert find_rises(gauge, **FOUND).starts.size == 1
    assert find_rises(gauge, **(FOUND | {"smoothed_over": 3})).starts.size == 0


# --- the alarms ---


def test_the_sum_follows_the_recursion_written_out():
    rng = np.random.default_rng(0)
    z = rng.normal(size=300) + np.where(np.arange(300) > 200, 1.0, 0.0)
    raised = alarms.cusum_change_point(np.arange(300.0), z, 0.5, 5.0, rest=np.inf)
    # S_t = max over s ≤ t of Σ (z − k), from s to t, and 0: the same sum, not recursive
    sums = np.concatenate([[0.0], np.cumsum(z - 0.5)])
    closed = sums - np.minimum.accumulate(sums)
    assert np.flatnonzero(raised).tolist() == [int(np.argmax(closed[1:] > 5.0))]


def test_the_sum_keeps_still_without_a_usual_level():
    z = np.array([2.0, np.nan, np.nan, 2.0])
    raised = alarms.cusum_change_point(np.arange(4.0), z, 0.5, 2.0, rest=0.0)
    assert raised.tolist() == [False, False, False, True]


def test_the_usual_level_never_sees_the_reading_it_judges():
    times, values = np.arange(48.0), np.random.default_rng(1).normal(size=48)
    before = alarms.previous_median(times, values, 24.0, 6)
    assert np.isnan(before[:6]).all()
    changed = np.where(times >= 30.0, 1e6, values)
    after = alarms.previous_median(times, changed, 24.0, 6)
    np.testing.assert_array_equal(after[:31], before[:31])


# --- the hours lost ---


def _exam(**changed) -> river_rise.Exam:
    hours = np.arange(40.0)
    starts, crests = np.array([10.0, 30.0]), np.array([14.0, 34.0])
    rises = Rises(starts, crests, np.ones(2), np.ones(2))
    of_time, of_rise = parts_by_rises(hours, rises, 2)
    judged = (hours < 6.0) | ((hours > 18.0) & (hours < 26.0))
    exam = river_rise.Exam(hours, rises, judged, 4.0, 12.0, 5.0, of_time, of_rise)
    return dataclasses.replace(exam, **changed)


def _at(*hours: int) -> np.ndarray:
    return np.isin(np.arange(40), hours)


def test_a_rise_costs_the_wait_for_its_alarm_and_the_false_ones():
    exam = _exam()
    # two hours late, and one rise with no alarm
    assert exam.delays(_at(12))[0] == 2.0
    assert np.isnan(exam.delays(_at(12))[1])
    assert exam.hours_lost(_at(12), 0).tolist() == [2.0]
    assert exam.hours_lost(_at(12), 1).tolist() == [12.0]
    # a little early is no wait, and only the first alarm of a rise counts
    assert exam.hours_lost(_at(7, 13), 0).tolist() == [0.0]
    # after the crest is too late, and not false either
    assert exam.hours_lost(_at(16), 0).tolist() == [12.0]
    # hours 3 and 19 are false: 5 hours each, on the one rise of the stretch
    assert exam.hours_lost(_at(3, 11, 19), 0).tolist() == [11.0]
    assert exam.total_lost(_at(3, 11, 19), [0, 1]) == 23.0


def test_a_late_alarm_costs_no_more_than_none():
    slow = Rises(np.array([0.0]), np.array([30.0]), np.ones(1), np.ones(1))
    zeros = np.zeros(40, dtype=int)
    exam = _exam(rises=slow, of_time=zeros, of_rise=zeros[:1])
    assert exam.hours_lost(_at(29), 0).tolist() == [12.0]


def _river(seed: int) -> GaugeRecord:
    # clean rises of 3 m in a day, a month apart, on a river whose usual level goes up
    # and down by 0.6 m through the year
    hours = np.arange(24.0 * 365)
    season = 1.6 - 0.3 * np.cos(2.0 * np.pi * hours / hours.size)
    levels = season + np.random.default_rng(seed).normal(scale=0.01, size=hours.size)
    for start in np.arange(13) * 650.0 + 300.0:
        since = hours - start
        levels += np.interp(since, [0.0, 24.0, 96.0], [0.0, 3.0, 0.0], right=0.0)
    return GaugeRecord(hours, levels, float(levels.min()))


@needs_the_knowledge_base
@pytest.mark.parametrize("moves", [True, False])
def test_the_settings_never_see_the_stretch_they_are_judged_on(moves):
    scenario = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)["river_begins_to_rise_v1"]
    scenario = scenario | {
        "limits": {"from": 1.0, "to": 100.0, "count": 5, "spaced": "by_a_factor"},
        "rivals": {"set_rise": {"from": 0.1, "to": 1.0, "count": 5}},
    }
    river, held = _river(2), 1
    exam, near, _ = river_rise._set_exam(river, scenario, 4)
    # noise as high as a rise, on the stretch held out alone
    noise = np.random.default_rng(3).normal(scale=2.0, size=river.levels.size)
    levels = river.levels + np.where(exam.of_time == held, noise, 0.0)
    changed = dataclasses.replace(river, levels=levels)
    usual = scenario["usual"] | {"moves": moves}
    settings = [
        river_rise._run_part(
            held, gauge, exam, near, usual, scenario, {"rival": "set_rise"}, 12.0, 0.5
        )[2]
        for gauge in (river, changed)
    ]
    assert settings[0] == settings[1]


@needs_the_knowledge_base
def test_a_reading_is_not_confirmed_by_the_stretch_held_out(monkeypatch):
    scenario = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)["river_begins_to_rise_v1"]
    river, held, learnt_from = _river(2), 1, []
    exam, near, _ = river_rise._set_exam(river, scenario, 4)

    def first_setting(rule, settings, cost):
        learnt_from.append(rule.__self__.levels)
        return settings[0]

    monkeypatch.setattr(river_rise, "tuned", first_setting)
    # the reading after the stretch must not take the stretch's last, lower level
    lower = np.where(exam.of_time == held, river.levels - 5.0, river.levels)
    for levels in (river.levels, lower):
        gauge = dataclasses.replace(river, levels=levels)
        variant = {"confirmed": True}
        river_rise._run_part(
            held, gauge, exam, near, scenario["usual"], scenario, variant, 12.0, 0.5
        )
    np.testing.assert_array_equal(learnt_from[0], learnt_from[2])


@pytest.mark.slow
@needs_the_knowledge_base
def test_the_runner_on_a_river_that_rises_cleanly(tmp_path):
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = knowledge_base["river_begins_to_rise_v1"]
    ran = [
        v for v in scenario["variants"] if v["id"] in ("baseline", "against_silence")
    ]
    scenario = {**scenario, "variants": ran}
    river, kept = _river(2), {}
    outcomes = river_rise.run_rise(
        knowledge_base,
        scenario,
        dict.fromkeys(scenario["gauges"], river),
        kept.__setitem__,
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    # what the method is for: no fixed level suits a wet season and a dry one
    assert found["baseline"].error < 0.6 * found["baseline"].baseline_error
    assert found["baseline"].extra["rises"] == 13.0
    assert found["baseline"].extra["caught"] == 13.0
    assert found["baseline"].extra["false_alarms"] <= 1.0
    # silence loses the full price of every rise, which is what it is there to show
    assert found["against_silence"].baseline_error == pytest.approx(12.0)
    # what is kept comes back from the file as it was
    assert set(kept) == {"baseline", "against_silence"}
    write_columns(tmp_path / "kept.nc", kept["baseline"])
    back = read_columns(tmp_path / "kept.nc", AlarmedSeries)
    np.testing.assert_array_equal(back.alarms, kept["baseline"].alarms)
    assert back.alarms.dtype == bool
