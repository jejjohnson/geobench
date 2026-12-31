"""The sections' sentences: the filter and its rules against closed forms, the noise it
learns against the noise that made the readings, and each runner on synthetic maps."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

from geobench.kb.backends.libraries.cycling import noise_from_misfits
from geobench.kb.backends.numpy import cycling
from geobench.kb.runners import sea_sections
from geobench.worlds.observers.gridded import DailyMaps


SCENARIOS = Path(__file__).resolve().parents[2] / "configs" / "scenarios"
READING_VARIANCE = 0.25


def _model(cells: int, memory: float = 0.6) -> cycling.SectionModel:
    correlation = cycling.nearby_correlation(cells, 1.2, 1e-6)
    return cycling.SectionModel(memory, correlation, READING_VARIANCE)


def _sea(noise: np.ndarray, cycles: int, model: cycling.SectionModel, rng):
    # x_t = φ x_{t−1} + η_t, from the start the model settles to
    factor = np.linalg.cholesky(model.model_noise(noise[None])[0])
    x = factor @ rng.normal(size=noise.size) / np.sqrt(1.0 - model.memory**2)
    states = []
    for _ in range(cycles):
        x = model.memory * x + factor @ rng.normal(size=noise.size)
        states.append(x)
    return np.stack(states)


def _maps(noise: np.ndarray, rng: np.random.Generator) -> DailyMaps:
    """Five years of two sections, a map every ten days, two rows to a box   [m]."""
    start = datetime.date(2018, 1, 1).toordinal()
    dates = start + 10 * np.arange(182)
    model = _model(noise.size)
    states = [_sea(noise, dates.size, model, rng) for _ in range(2)]
    heights = 0.08 + 0.01 * np.repeat(np.stack(states, axis=2), 2, axis=1)
    rows = 34.0 + 0.25 * np.arange(2 * noise.size)
    return DailyMaps(dates, rows, np.array([-65.0, -60.0]), heights)


def _scenario(name: str, *keep: str) -> dict:
    scenario = yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text())
    scenario["variants"] = [v for v in scenario["variants"] if v["id"] in keep]
    years = [[2021, 2021], [2022, 2022]]
    return scenario | {"held_out_years": years, "repeats": 2, "rota_step": 3}


# --- the filter ---


def test_the_filter_is_the_gaussian_conditional_of_everything_it_read():
    cells, cycles, model = 4, 3, _model(4)
    rng = np.random.default_rng(0)
    noise = np.array([1.0, 2.0, 0.5, 1.5])
    readable = rng.normal(size=(1, cycles, cells))
    start = 3.0 * model.correlation
    boxes = cycling.rota(cycles, 2, cells, 1)
    found = cycling.cycle_filter(
        readable, noise[None], start[None], model, lambda t, _: boxes[None, t]
    )
    # the covariance of every state with every other, by hand
    P, joint = start, np.zeros((cycles, cells, cycles, cells))
    for t in range(cycles):
        P = model.memory**2 * P + model.model_noise(noise[None])[0]
        for later in range(t, cycles):
            joint[later, :, t] = model.memory ** (later - t) * P
            joint[t, :, later] = joint[later, :, t].T
    joint = joint.reshape(cycles * cells, -1)
    at = (np.arange(cycles)[:, None] * cells + boxes).ravel()
    of_readings = joint[np.ix_(at, at)] + READING_VARIANCE * np.eye(at.size)
    y = readable[0].ravel()[at]
    gain = np.linalg.solve(of_readings, joint[at]).T
    # after the last cycle, every reading has been used
    np.testing.assert_allclose(found.mean[0, -1], (gain @ y)[-cells:], rtol=1e-9)
    after = (joint - gain @ joint[at]).diagonal()[-cells:]
    np.testing.assert_allclose(found.variance[0, -1], after, rtol=1e-9)
    # −log 𝒩(y; 0, Σ_y) is the surprises added up
    _, log_det = np.linalg.slogdet(2.0 * np.pi * of_readings)
    whole = 0.5 * (y @ np.linalg.solve(of_readings, y) + log_det)
    assert found.surprise.sum() == pytest.approx(whole, rel=1e-9)


def test_a_rota_reaches_every_box_as_often_as_any_other():
    boxes = cycling.rota(20, 3, 20, 7, start=4)
    assert boxes[0].tolist() == [4, 11, 18]
    assert np.all(np.bincount(boxes.ravel(), minlength=20) == 3)


def test_a_rota_that_leaves_boxes_out_is_refused():
    with pytest.raises(ValueError, match="never reach"):
        cycling.rota(5, 3, 20, 5)


def test_the_first_box_is_the_one_that_leaves_the_least_error():
    rng = np.random.default_rng(1)
    root = rng.normal(size=(6, 6))
    covariance = root @ root.T
    left = []
    for j in range(6):
        column = covariance[:, j]
        after = covariance - np.outer(column, column) / (column[j] + READING_VARIANCE)
        left.append(np.trace(after))
    chosen = cycling.visits_that_shrink_the_error(covariance, 1, READING_VARIANCE)
    assert np.flatnonzero(chosen).tolist() == [int(np.argmin(left))]


def test_the_error_it_shrinks_counts_the_boxes_beside_and_the_error_bar_does_not():
    # box 2 varies the most, and boxes 0 and 1 are one
    covariance = np.array([[4.0, 4.0, 0.0], [4.0, 4.0, 0.0], [0.0, 0.0, 5.0]])
    shrinks = cycling.visits_that_shrink_the_error(covariance, 1, 0.1)
    widest = cycling.largest_error_bars(covariance, 1, 0.1)
    assert shrinks.tolist() == [True, False, False]
    assert widest.tolist() == [False, False, True]


# --- the noise it learns ---


def _learn(noise: np.ndarray, guess: float, prior_precision: np.ndarray, **limits):
    model = _model(noise.size)
    states = _sea(noise, 400, model, np.random.default_rng(2))
    boxes = cycling.rota(400, 2, noise.size, 1)
    start = guess**2 / (1.0 - model.memory**2) * model.correlation
    given = (
        np.take_along_axis(states, boxes, axis=1)[None],
        boxes[None],
        np.ones((1, 400), bool),
        model,
        prior_precision,
        start[None],
        np.array([guess]),
    )
    return noise_from_misfits(*given, **{"steps": 500, "slope": 1e-3} | limits), given


def test_the_noise_of_each_box_is_found_again():
    pytest.importorskip("jax")
    noise = np.array([1.0, 1.0, 6.0, 6.0, 2.0])
    found, given = _learn(noise, 3.0, 1e-6 * np.eye(5))
    # 160 readings a box, so within about 1 / √(2 · 160) = 6 %, taken three times over
    np.testing.assert_allclose(found[0], noise, rtol=0.18)

    # and no noise near it makes the readings more probable to the NumPy filter
    observed, boxes, _, model, _, start, _ = given
    readable = np.zeros((1, 400, 5))
    np.put_along_axis(readable, boxes, observed, axis=2)

    def surprise(sigma: np.ndarray) -> float:
        cycled = cycling.cycle_filter(
            readable, sigma, start, model, lambda t, _: boxes[:, t]
        )
        return cycled.surprise.sum()

    least = surprise(found)
    for box in range(5):
        for factor in (0.97, 1.03):
            near = found.copy()
            near[0, box] *= factor
            assert surprise(near) > least


def test_a_strong_prior_keeps_the_first_guess():
    pytest.importorskip("jax")
    found, _ = _learn(np.array([1.0, 6.0, 2.0]), 3.0, 1e8 * np.eye(3))
    np.testing.assert_allclose(found, 3.0, rtol=1e-4)


def test_a_search_cut_short_is_an_error():
    pytest.importorskip("jax")
    with pytest.raises(RuntimeError, match="stopped early"):
        _learn(np.array([1.0, 6.0, 2.0]), 3.0, 1e-6 * np.eye(3), steps=1)


# --- the runners ---


def test_the_boxes_are_means_of_their_cells_in_centimetres():
    heights = np.arange(2 * 4 * 2, dtype=float).reshape(2, 4, 2)
    heights[0, 0, 0] = np.nan
    maps = DailyMaps(np.array([1, 11]), np.arange(4.0), np.arange(2.0), heights)
    boxes = sea_sections.section_boxes(maps, 2)
    assert boxes.shape == (2, 2, 2)
    # the missing cell takes its value of the other day, 8 m; the one beside it has 2 m
    assert boxes[0, 0].tolist() == [500.0, 500.0]
    assert boxes[1, 1].tolist() == [1000.0, 1400.0]


def test_a_filter_learns_only_from_the_years_before_and_every_box_is_read():
    maps = _maps(np.full(10, 5.0), np.random.default_rng(3))
    runs = sea_sections.lay_out(_scenario("gulf_stream_noise_learned_v1"), maps)
    # two years, two repeats, two sections
    assert runs.truth.shape == (8, 182, 10)
    last_learned = maps.years[np.where(runs.past, np.arange(182), 0).max(axis=1)]
    assert last_learned.tolist() == [2020] * 4 + [2021] * 4
    assert not np.any(runs.past & runs.held)
    assert set(runs.rota[0].ravel()) == set(range(10))
    # a reading is the truth and its own error, about the model's mean
    spread = np.std(runs.readable[:4] - runs.truth[:4])
    assert spread == pytest.approx(2.0, rel=0.05)


def test_visits_go_where_the_noise_is(knowledge_base):
    pytest.importorskip("jax")
    noise = np.where(np.arange(10) < 7, 2.0, 25.0)
    maps = _maps(noise, np.random.default_rng(4))
    scenario = _scenario(
        "gulf_stream_visits_chosen_v1",
        "baseline",
        "noise_the_wrong_way_round",
        "against_choosing_with_one_size",
        "against_a_rota_that_spreads_out",
    )
    kept = {}
    base, turned, spread_out, one_size = sea_sections.run_visits(
        knowledge_base, scenario, maps, kept.__setitem__
    )
    assert base.passed and one_size.passed
    assert base.skill > 0.3
    assert turned.skill < 0.0
    # that rota is the scenario's own here, started over with the year held out
    assert spread_out.skill == pytest.approx(base.skill, abs=0.1)
    # the maps it hands over are those it scored, and only of the variants marked
    assert set(kept) == {
        variant["id"] for variant in scenario["variants"] if variant.get("save_fields")
    }
    mapped = kept["noise_the_wrong_way_round"]
    off = mapped.prediction - mapped.reference
    assert np.sqrt(np.mean(off**2)) == pytest.approx(turned.extra["rmse"])
    assert np.all(mapped.visited.sum(axis=-1) == scenario["visits"])


def test_the_noise_is_learned_and_the_small_error_bars_are_wrong(knowledge_base):
    pytest.importorskip("jax")
    noise = np.where(np.arange(10) < 7, 3.0, 20.0)
    maps = _maps(noise, np.random.default_rng(5))
    learned, bars = sea_sections.run_noise(
        knowledge_base,
        _scenario(
            "gulf_stream_noise_learned_v1", "baseline", "tuned_on_its_own_error_bars"
        ),
        maps,
    )
    assert learned.extra["noise_off_by"] < 1.35
    assert learned.extra["baseline_noise_off_by"] > 2.0
    assert learned.skill > 0.0
    # tuned on its own error bars it takes the smallest size there is
    assert bars.extra["largest_noise"] == 1.0
    assert bars.extra["rmse"] > 5.0 * bars.extra["reported_rmse"]
