"""The Argo float's sentences: the reader, each curve against a closed form, and each
runner on synthetic profiles whose answer is known."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import io

from geobench.core.fields import EstimatedReadings
from geobench.kb import knowledge
from geobench.kb.backends.numpy import profiles
from geobench.kb.runners import float_profiles
from geobench.worlds.observers import argo


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)


def _write(path: Path, columns: dict[str, tuple[np.ndarray, list[bytes]]]) -> None:
    # the variables of a float's file that the reader looks at
    with io.netcdf_file(str(path), "w") as file:
        rows, levels = next(iter(columns.values()))[0].shape
        file.createDimension("N_PROF", rows)
        file.createDimension("N_LEVELS", levels)
        for name, (values, flags) in columns.items():
            shape = ("N_PROF", "N_LEVELS")
            file.createVariable(f"{name}_ADJUSTED", "f", shape)[:] = values
            marks = np.array([list(row.decode()) for row in flags], dtype="S1")
            file.createVariable(f"{name}_ADJUSTED_QC", "c", shape)[:] = marks
        # a day and a half after the start of 1950, then ten days later
        file.createVariable("JULD", "d", ("N_PROF",))[:] = 1.5 + 10.0 * np.arange(rows)


# --- the reader ---


def test_only_good_readings_are_kept_from_the_surface_down(tmp_path):
    path = tmp_path / "1_prof.nc"
    pressure = np.array([[6.0, 4.0, 2.0, 99999.0], [2.0, 4.0, 6.0, 8.0]])
    _write(
        path,
        {
            "PRES": (pressure, [b"111 ", b"1111"]),
            "TEMP": (10.0 + pressure, [b"111 ", b"1411"]),
            "PSAL": (35.0 + pressure / 100.0, [b"131 ", b"4444"]),
        },
    )
    first, second = argo.read_float(path, [1])
    assert first.pressure.tolist() == [2.0, 4.0, 6.0]
    assert first.temperature.tolist() == [12.0, 14.0, 16.0]
    # one salinity is probably bad, which loses no temperature
    assert np.isfinite(first.salinity).tolist() == [True, False, True]
    assert first.with_salinity().pressure.tolist() == [2.0, 6.0]
    assert second.pressure.tolist() == [2.0, 6.0, 8.0]
    assert second.with_salinity().pressure.size == 0
    days = [datetime.date(1950, 1, 2), datetime.date(1950, 1, 12)]
    assert [first.day, second.with_salinity().day] == [d.toordinal() for d in days]
    # a flag that is asked for is taken
    assert np.isfinite(argo.read_float(path, [1, 3])[0].salinity).all()


# --- the curves ---


def test_the_spline_solves_the_equations_of_the_knowledge_base():
    rng = np.random.default_rng(0)
    x, f = np.sort(rng.uniform(0.0, 10.0, 7)), rng.standard_normal(7)
    h = np.diff(x)
    # h_{i−1} M_{i−1} + 2 (h_{i−1} + h_i) M_i + h_i M_{i+1} = 6 Δ slope
    system = (
        np.diag(2.0 * (h[:-1] + h[1:])) + np.diag(h[1:-1], 1) + np.diag(h[1:-1], -1)
    )
    inner = np.linalg.solve(system, 6.0 * np.diff(np.diff(f) / h))
    second = np.concatenate([[0.0], inner, [0.0]])
    middle = (x[:-1] + x[1:]) / 2.0
    # at the middle of an interval both cubes are (h/2)³
    expected = (f[:-1] + f[1:]) / 2.0 - h**2 * (second[:-1] + second[1:]) / 16.0
    found = profiles.cubic_spline_interpolation(x, f, middle)
    np.testing.assert_allclose(found, expected, atol=1e-12)


def test_a_polynomial_of_two_inputs_has_every_term_once():
    terms = profiles.polynomial_features(np.array([[2.0, 3.0]]), 3)
    assert terms.tolist() == [[2.0, 3.0, 4.0, 6.0, 9.0, 8.0, 12.0, 18.0, 27.0]]


# --- the runners ---


def _scenario(name: str, **changes: object) -> dict:
    return yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text()) | changes


def _profile(temperature: np.ndarray, salinity: np.ndarray) -> argo.Profile:
    return argo.Profile(2.0 * np.arange(temperature.size), temperature, salinity)


@needs_the_knowledge_base
def test_the_spline_wins_on_a_wave_and_overshoots_a_jump():
    levels = np.arange(1000)
    # a wave eight kept levels long, and a mixed layer over a jump of 10 °C
    wave = _profile(np.sin(2.0 * np.pi * levels / 136.0), np.full(1000, np.nan))
    jump = _profile(np.where(levels < 100, 20.0, 10.0), np.full(1000, np.nan))
    short = _profile(np.zeros(800), np.zeros(800))
    entries = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)

    def run(profile: argo.Profile) -> dict:
        scenario = _scenario("argo_missing_depths_v1", stretches=1)
        found = float_profiles.run_depths(entries, scenario, [profile, short])
        return {outcome.variant: outcome for outcome in found}

    smooth, broken = run(wave), run(jump)
    assert smooth["baseline"].skill > 0.9
    # the profile with too few readings is not used
    assert smooth["baseline"].extra["profiles"] == 1.0
    assert broken["baseline"].skill < 0.0
    assert broken["baseline"].extra["largest_overshoot"] > 0.5
    assert broken["invented_extremes"].error == broken["baseline"].error
    # the jump is at 200 dbar: far below it nothing happens but the spline's ripple
    assert broken["below_200"].error < broken["upper_200"].error
    monotone = broken["against_a_monotone_curve"]
    assert monotone.baseline_error < broken["baseline"].error


@needs_the_knowledge_base
def test_a_kept_reading_is_never_scored():
    # a profile that is wrong at one reading: whoever keeps it is wrong around it, and
    # with one reading in two kept each hidden one is the mean of its neighbours
    values = np.zeros(901)
    values[450] = 1.0
    scenario = _scenario("argo_missing_depths_v1", stretches=1, keep_one_in=2)
    scenario["variants"] = scenario["variants"][:1]
    (outcome,) = float_profiles.run_depths(
        knowledge.load(KNOWLEDGE_BASE, SCENARIOS), scenario, [_profile(values, values)]
    )
    # one start hides the odd reading, an error of 1; the other keeps it, and is out
    # by a half on either side
    hidden = 450 + 449
    assert outcome.baseline_error == pytest.approx((1.0 + 2 * 0.25) / hidden)


@needs_the_knowledge_base
def test_salinity_is_found_in_the_water_learnt_from_and_not_in_other():
    rng = np.random.default_rng(0)
    levels = np.linspace(0.0, 1.0, 950)

    def water(offset: float) -> argo.Profile:
        temperature = 4.0 + 16.0 * np.exp(-3.0 * levels) + 0.5 * rng.standard_normal()
        salinity = 35.0 + np.sin(temperature / 2.0) + offset * (levels < 0.2)
        noise = 0.01 * rng.standard_normal(levels.size)
        return _profile(temperature, salinity + noise)

    changes = {"readings": 100, "draws": 1, "score_one_in": 20}
    scenario = _scenario("argo_lost_salinity_v1", **changes)
    kept = {"baseline", "interval_in_the_same_water", "below_200"}
    scenario["variants"] = [v for v in scenario["variants"] if v["id"] in kept]
    entries = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)

    saved_for: dict[str, EstimatedReadings] = {}

    def run(offsets: list[float]) -> dict:
        found = [water(offset) for offset in offsets]
        outcomes = float_profiles.run_salinity(
            entries, scenario, found, saved_for.__setitem__
        )
        return {outcome.variant: outcome for outcome in outcomes}

    alike = run([0.0] * 6)
    # as good as the noise lets it be, where a cubic cannot follow the wave
    assert alike["baseline"].extra["rmse"] < 0.015
    assert alike["baseline"].skill > 0.5
    assert 0.8 < alike["baseline"].extra["coverage"] <= 1.0
    assert alike["baseline"].extra["draws_won"] == 1.0
    # the last third of the float's life in water a unit saltier above 380 dbar
    other = run([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert other["baseline"].extra["rmse"] > 0.2
    mixed = other["interval_in_the_same_water"].extra
    assert mixed["coverage"] > other["baseline"].extra["coverage"]
    # what is saved for a page gives the same scores again
    assert set(saved_for) == {
        v["id"] for v in scenario["variants"] if v.get("save_fields")
    }
    saved = saved_for["baseline"]
    rmse = np.sqrt(np.mean((saved.prediction - saved.reference) ** 2))
    assert rmse == pytest.approx(other["baseline"].extra["rmse"])
    inside = np.abs(saved.prediction - saved.reference) <= 1.6449 * saved.spread
    assert inside.mean() == pytest.approx(other["baseline"].extra["coverage"], abs=0.01)
    assert set(saved.splits.tolist()) == {1, 2, 3}
    assert set(saved.draws.tolist()) == set(range(1, scenario["draws"] + 1))
