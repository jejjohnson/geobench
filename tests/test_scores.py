"""The rules for a verdict, the made-up fronts they are tried on, and the saved maps."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from geobench.core.fields import (
    FilledMaps,
    FilledSeries,
    ForecastMaps,
    MappedSections,
    read_columns,
    read_fields,
    read_filled,
    read_sections,
    write_columns,
    write_fields,
    write_filled,
    write_sections,
)
from geobench.scores import rules
from geobench.scores.published import compare_published
from geobench.scores.rules import Rule, RuleRecord, Scores
from geobench.worlds.referees.front import FrontWorld


ROOT = Path(__file__).resolve().parents[1]


def test_maps_come_back_as_they_were_saved(tmp_path):
    rng = np.random.default_rng(0)
    maps = rng.standard_normal((3, 2, 4, 5))
    days = np.array([735964, 735965])
    axes = np.arange(4.0), np.arange(5.0)
    saved = ForecastMaps(days, days + 10, np.array([1, 2]), *axes, *maps)
    write_fields(tmp_path / "deeper" / "a.nc", saved)
    found = read_fields(tmp_path / "deeper" / "a.nc")
    np.testing.assert_array_equal(found.targets, days + 10)
    np.testing.assert_array_equal(found.splits, [1, 2])
    # single precision holds seven digits
    np.testing.assert_allclose(found.rival, maps[1], rtol=1e-6)
    np.testing.assert_array_equal(found.longitudes, np.arange(5.0))


def test_filled_maps_come_back_with_their_masks_and_gaps(tmp_path):
    rng = np.random.default_rng(0)
    maps = rng.normal(15.0, 3.0, (3, 4, 2, 3))
    maps[1, 0, 0, 0] = np.nan
    seen = rng.random((4, 2, 3)) > 0.5
    saved = FilledMaps(
        days=np.arange(736695, 736699),
        splits=np.array([1, 1, 2, 2]),
        latitudes=np.array([33.0, 34.0]),
        longitudes=np.array([-65.0, -64.0, -63.0]),
        prediction=maps[0],
        rival=maps[1],
        reference=maps[2],
        seen=seen,
        judged=~seen,
    )
    write_filled(tmp_path / "a.nc", saved)
    found = read_filled(tmp_path / "a.nc")
    for field in dataclasses.fields(FilledMaps):
        kept, was = getattr(found, field.name), getattr(saved, field.name)
        np.testing.assert_allclose(kept, was, atol=1e-5)
    assert found.seen.dtype == bool


def test_a_filled_record_comes_back_with_its_masks_and_gaps(tmp_path):
    values = np.random.default_rng(0).normal(32.0, 3.0, (4, 6))
    values[3, 2] = np.nan
    seen = np.array([True, True, False, False, True, True])
    judged = np.array([False, False, False, True, False, False])
    saved = FilledSeries(
        np.arange(723600, 723606), *values, seen, judged, np.ones((3, 6))
    )
    write_columns(tmp_path / "a.nc", saved)
    found = read_columns(tmp_path / "a.nc", FilledSeries)
    for field in dataclasses.fields(FilledSeries):
        kept, was = getattr(found, field.name), getattr(saved, field.name)
        np.testing.assert_array_equal(kept, was)
    assert found.judged.dtype == bool


def test_mapped_sections_come_back_with_their_visits(tmp_path):
    maps = np.random.default_rng(0).normal(size=(4, 2, 3, 5, 6))
    saved = MappedSections(
        days=np.arange(723600, 723605),
        splits=np.array([1, 1, 1, 2, 2]),
        longitudes=np.arange(3.0),
        latitudes=np.arange(6.0),
        prediction=maps[0],
        spread=maps[1],
        visited=maps[0] > 0,
        rival=maps[2],
        rival_spread=maps[3],
        rival_visited=maps[2] > 0,
        reference=maps[0, 0],
    )
    write_sections(tmp_path / "deeper" / "a.nc", saved)
    found = read_sections(tmp_path / "deeper" / "a.nc")
    for field in dataclasses.fields(MappedSections):
        kept, was = getattr(found, field.name), getattr(saved, field.name)
        np.testing.assert_array_equal(kept, was)
        assert kept.dtype == was.dtype


# --- the rules ---


def _scores(error=1.0, spread=0.0, displacement=0.0, sharpness=1.0) -> Scores:
    years = tuple(error * np.array([1 - spread, 1 + spread, 1 - spread, 1 + spread]))
    return Scores(error, years, displacement, sharpness)


def test_the_margin_wants_more_than_the_spread_between_years():
    rival = _scores()
    # skills of 0.1 ± 0.18: a mean below one standard deviation, 0.208
    met = rules.conditions_met(_scores(0.9, spread=0.2), rival, 0.1, 1.0)
    assert met["beats"] and not met["margin"]
    met = rules.conditions_met(_scores(0.9, spread=0.05), rival, 0.1, 1.0)
    assert met["margin"]


def test_the_guard_counts_too_sharp_as_wrong_as_too_flat():
    rival = _scores()
    for sharpness, held in [(0.92, True), (0.8, False), (1.09, True), (1.25, False)]:
        method = _scores(0.5, sharpness=sharpness)
        assert rules.conditions_met(method, rival, 0.1, 1.0)["guard"] is held
    # a rival as flat allows it
    flat = _scores(sharpness=0.8)
    assert rules.conditions_met(_scores(sharpness=0.8), flat, 0.1, 1.0)["guard"]


def test_a_rule_asks_for_all_or_for_any():
    met = {"beats": True, "sharper": False}
    assert not rules.passes(Rule(("beats", "sharper")), met)
    assert rules.passes(Rule(("beats", "sharper"), any_will_do=True), met)


def test_a_rule_that_errs_in_one_case_is_never_chosen():
    records = {
        "best_on_average": RuleRecord(0.0, (1.0, 1.0), (0.0, 0.2), 1),
        "second": RuleRecord(0.0, (0.5, 0.5), (0.0, 0.1), 3),
    }
    assert rules.choose_rule(records, 0.1, 0.1, 0.05) == "second"


# --- the made-up fronts ---


def test_a_front_is_warm_in_the_south_and_moves_by_whole_cells():
    world = FrontWorld(20, 3, 8.0, 1.5, 1.0, 6.0, 0.0, 3.0)
    maps = world.draw(5, np.random.default_rng(0))
    truth = world.seen(maps)
    assert truth[:, 0].mean() == pytest.approx(4.0, abs=0.1)
    assert truth[:, -1].mean() == pytest.approx(-4.0, abs=0.1)
    moved = world.answer(maps, np.zeros(5), np.random.default_rng(1), move=3)
    # everything lies three rows further north
    np.testing.assert_array_equal(moved[:, 3:], truth[:, :-3])


def test_the_eddies_and_the_noise_have_the_size_asked_for():
    world = FrontWorld(20, 0, 0.0, 1.5, 0.0, 6.0, 0.7, 2.0)
    rng = np.random.default_rng(0)
    maps = world.draw(400, rng)
    # 400 maps of about 25 independent patches: a standard error under 1 %
    assert maps.std() == pytest.approx(0.7, rel=0.04)
    noisy = world.answer(maps, np.full(400, 0.3), rng)
    assert (noisy - maps).std() == pytest.approx(0.3, rel=0.04)


# --- the configs ---


@pytest.mark.parametrize(
    "path", sorted((ROOT / "configs" / "scores").glob("*.yaml")), ids=lambda p: p.stem
)
def test_every_variant_scored_is_one_whose_maps_are_saved(path):
    entry = yaml.safe_load(path.read_text())
    if "variants" not in entry:
        pytest.skip("no scenario of ours is scored")
    scenario = ROOT / "configs" / "scenarios" / f"{entry['scenario']}.yaml"
    variants = yaml.safe_load(scenario.read_text())["variants"]
    saved = [v["id"] for v in variants if v.get("save_fields")]
    assert entry["variants"] == saved


# --- the committed results ---


@pytest.mark.parametrize(
    "scenario", ["gulf_stream_temperature_forecast_v1"], ids=lambda name: name
)
def test_the_saved_maps_have_the_error_the_scenario_reported(scenario):
    # the scenario scores double-precision maps, the diagnostics the saved ones
    metrics = ROOT / "results" / "metrics"
    reported = json.loads((metrics / "kb" / f"{scenario}.json").read_text())
    scored = json.loads((metrics / "diagnostics" / f"{scenario}.json").read_text())
    entry = yaml.safe_load((ROOT / f"configs/scores/{scenario}.yaml").read_text())
    for variant in entry["variants"]:
        for name in ("rmse", "baseline_rmse"):
            key = f"{variant}.{name}"
            assert scored[key] == pytest.approx(reported[key], rel=1e-5), key


# --- the published scores of other people's maps ---

TOLERANCES = {"mu": {"absolute": 0.01}, "wavelength": {"relative": 0.02}}


@pytest.mark.parametrize(
    ("found", "agrees"),
    [
        ({"mu": 0.93, "wavelength": 1.44}, 1.0),
        ({"mu": 0.90, "wavelength": 1.42}, 0.0),
        ({"mu": 0.92, "wavelength": 1.50}, 0.0),
        ({"mu": 0.92, "wavelength": np.nan}, 0.0),
    ],
)
def test_our_scores_of_published_maps_agree_within_the_tolerance(found, agrees):
    published = {"mu": 0.92, "wavelength": 1.42}
    metrics = compare_published({**found, "sigma": 0.02}, published, TOLERANCES)
    assert metrics["within_tolerance"] == agrees
    assert metrics["mu_published"] == 0.92
    # a score that was not published is reported and not judged
    assert metrics["sigma"] == 0.02
    assert "sigma_within_tolerance" not in metrics


def test_every_published_score_has_a_tolerance_and_a_benchmark():
    entry = yaml.safe_load(
        (ROOT / "configs/scores/mapping_challenges.yaml").read_text()
    )
    for name, maps in entry["maps"].items():
        assert set(maps["published"]) <= set(entry["tolerances"]), name
        record = entry["benchmarks"][maps["benchmark"]]["record"]
        assert (ROOT / "configs" / "records" / f"{record}.yaml").is_file()
