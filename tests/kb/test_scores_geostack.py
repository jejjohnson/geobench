"""The diagnostics of a map with a front, on answers wrong in a known way, and the
scoring step from saved maps to numbers. They need diagnostix."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml


pytest.importorskip("diagnostix", reason="needs the geostack environment")

from geobench.core.fields import ForecastMaps, write_fields
from geobench.scores import fronts, rules
from geobench.scores.made_up import MadeUpYears
from geobench.worlds.referees.front import FrontWorld


ROOT = Path(__file__).resolve().parents[2]
EDGES = [400, 150]
LATITUDES = 33.125 + 0.25 * np.arange(40)
LONGITUDES = -64.875 + 0.25 * np.arange(40)
NO_NOISE = np.zeros(20)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fronts_drawn():
    world = FrontWorld(40, 5, 8.0, 1.5, 3.0, 6.0, 0.7, 3.0)
    return world, world.draw(20, np.random.default_rng(0))


def _diagnose(prediction, truth):
    return fronts.diagnose(prediction, truth, LATITUDES, LONGITUDES, 0.9, EDGES)


def test_a_perfect_forecast_has_nothing_to_report(fronts_drawn):
    world, maps = fronts_drawn
    found = _diagnose(world.seen(maps), world.seen(maps))
    assert found.pop("sharpness_ratio") == 1.0
    assert set(found.values()) == {0.0}


@pytest.mark.parametrize("cells", [1, 3])
def test_a_moved_front_is_as_sharp_and_that_far_away(fronts_drawn, cells):
    world, maps = fronts_drawn
    rng = np.random.default_rng(1)
    moved = world.answer(maps, NO_NOISE, rng, move=cells)
    found = _diagnose(moved, world.seen(maps))
    assert found["front_displacement"] == pytest.approx(cells * 0.25 * 111.195)
    assert found["sharpness_ratio"] == pytest.approx(1.0, abs=0.05)


def test_a_smoothed_front_is_in_its_place_and_flatter(fronts_drawn):
    world, maps = fronts_drawn
    rng = np.random.default_rng(1)
    smoothed = world.answer(maps, NO_NOISE, rng, smooth=2.0)
    found = _diagnose(smoothed, world.seen(maps))
    assert found["front_displacement"] == 0.0
    assert found["sharpness_ratio"] < 0.95


def test_the_bands_hold_all_of_the_error(fronts_drawn):
    world, maps = fronts_drawn
    truth = world.seen(maps)
    noisy = world.answer(maps, np.ones(20), np.random.default_rng(1), move=2)
    found = _diagnose(noisy, truth)
    bands = [found[name] for name in fronts.band_names(EDGES)]
    assert np.sum(np.square(bands)) == pytest.approx(np.mean((noisy - truth) ** 2))


def test_one_wave_is_found_in_its_own_band():
    # eight cells of 0.25° of latitude are 222 km
    y = np.arange(40)[None, :, None]
    wave = np.broadcast_to(np.sqrt(2.0) * np.sin(2 * np.pi * y / 8), (1, 40, 40))
    spacing = fronts.cell_size(LATITUDES, LONGITUDES)
    found = fronts.error_by_scale(wave, np.zeros_like(wave), spacing, EDGES)
    np.testing.assert_allclose(found, [0.0, 1.0, 0.0], atol=1e-9)


# --- the scoring step ---


def _saved(world, maps) -> ForecastMaps:
    truth = world.seen(maps)
    days = np.arange(20)
    return ForecastMaps(
        starts=days,
        targets=days + 10,
        splits=np.repeat([1, 2], 10),
        latitudes=LATITUDES,
        longitudes=LONGITUDES,
        prediction=world.answer(maps, NO_NOISE, np.random.default_rng(1), move=1),
        rival=world.answer(maps, NO_NOISE, np.random.default_rng(1), smooth=2.0),
        reference=truth,
    )


def test_a_variant_is_scored_whole_and_by_part_with_its_rival(fronts_drawn):
    fields = _saved(*fronts_drawn)
    entry = yaml.safe_load(
        (ROOT / "configs/scores/gulf_stream_temperature_forecast_v1.yaml").read_text()
    )
    found = fronts.diagnose_variant(fields, entry["diagnostics"])
    assert found["front_displacement"] == found["front_displacement_split_2"] > 0.0
    assert found["baseline_front_displacement"] == 0.0
    assert found["baseline_sharpness_ratio_split_1"] < found["sharpness_ratio_split_1"]
    halves = [found["rmse_split_1"], found["rmse_split_2"]]
    assert found["rmse"] ** 2 == pytest.approx(np.mean(np.square(halves)))


def test_a_gap_names_the_variant(fronts_drawn, tmp_path, monkeypatch):
    fields = _saved(*fronts_drawn)
    rival = fields.rival.copy()
    rival[3, 4, 5] = np.nan
    script = _script("score_scenario")
    monkeypatch.setattr(script, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(script, "METRICS", tmp_path)
    scenario = "gulf_stream_temperature_forecast_v1"
    gappy = dataclasses.replace(fields, rival=rival)
    write_fields(tmp_path / scenario / "baseline.nc", gappy)
    with pytest.raises(ValueError, match="baseline: a map has a gap"):
        script.score(scenario)


# --- the comparison of the rules ---


def test_a_diagnostic_that_prefers_the_rival_every_year_is_counted():
    # the method wins on error and is flatter than its rival, in each of three years
    metrics = {"a.rmse": 1.0, "a.baseline_rmse": 2.0}
    metrics |= {"a.sharpness_ratio": 0.6, "a.baseline_sharpness_ratio": 0.9}
    for year, sharpness in enumerate((0.60, 0.62, 0.58), start=1):
        metrics |= {f"a.rmse_split_{year}": 1.0, f"a.baseline_rmse_split_{year}": 2.0}
        metrics[f"a.sharpness_ratio_split_{year}"] = sharpness
        metrics[f"a.baseline_sharpness_ratio_split_{year}"] = 0.9
    found = rules.disagreements(metrics, "a", 3, 1.0)
    assert found == {
        "sharpness_ratio.years_against": 3.0,
        "sharpness_ratio.beyond_spread": 1.0,
    }


def test_a_year_of_made_up_fronts_scores_each_answer_as_it_was_made():
    path = ROOT / "configs" / "scores" / "deciding_rules_v1.yaml"
    truth = yaml.safe_load(path.read_text())["truth"]
    moved, smoothed = {"move": 2, "noise": 0.3}, {"smooth": 3.0, "noise": 0.3}
    years = MadeUpYears(truth, [moved, smoothed], 0.9)
    first, second = years.pair(moved, smoothed, np.random.default_rng(0))
    assert first.displacement == pytest.approx(2 * truth["spacing_km"][0])
    assert second.displacement == 0.0
    assert second.sharpness < first.sharpness == pytest.approx(1.0, abs=0.1)
    assert first.error == pytest.approx(np.mean(first.errors_by_year))
    assert len(first.errors_by_year) == truth["years"]
