"""The climate indices' sentences: the readers of NOAA's files, and each runner on a
synthetic climate whose rule is known."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from geobench.kb import knowledge
from geobench.kb.runners import climate_indices
from geobench.worlds.observers import indices


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)


def _file(rows: dict[int, list[float]]) -> bytes:
    # a file of NOAA's: the years it spans, a line a year, its sign for no value, a note
    lines = [f" {min(rows)} {max(rows)}"]
    lines += [f"{year} " + " ".join(f"{v:.2f}" for v in rows[year]) for year in rows]
    return "\n".join([*lines, "  -99.99", "  NINA34", " 5N-5S 170W-120W"]).encode()


def _folder(folder: Path, nino: bytes, years: range) -> Path:
    (folder / "nina34.data").write_bytes(nino)
    rows = [f"{y} {m} {y - 2000 + m / 100:.2f} -999.0" for y in years for m in MONTHS]
    (folder / "global_temperature.asc").write_text("\n".join(rows))
    return folder


MONTHS = range(1, 13)


# --- the readers ---


def test_the_header_the_notes_and_the_other_years_are_left_out():
    content = _file({1950: [1.0] * 12, 1951: [2.0] * 12, 1952: [-99.99] * 12})
    kept = indices.kept_years(content, 1950, 1951).decode().splitlines()
    assert [line.split()[0] for line in kept] == ["1950", "1951"]


def test_the_indices_are_read_over_the_months_they_share(tmp_path):
    rows = {year: [year + month / 100 for month in MONTHS] for year in (2000, 2001)}
    nino = indices.kept_years(_file(rows), 2000, 2001)
    record = indices.read_indices(_folder(tmp_path, nino, range(1999, 2004)))
    assert record.years.tolist() == [2000] * 12 + [2001] * 12
    assert record.months.tolist() == [*MONTHS, *MONTHS]
    table = record.table(["global_temperature", "nina34"])
    np.testing.assert_allclose(table[13], [1.02, 2001.02])


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ({2000: [1.0] * 12, 2002: [1.0] * 12}, "a month missing"),
        ({2000: [1.0] * 11 + [-99.99]}, "a month with no value"),
    ],
)
def test_a_hole_in_an_index_stops_the_run(tmp_path, rows, reason):
    nino = indices.kept_years(_file(rows), 2000, 2002)
    with pytest.raises(ValueError, match=reason):
        indices.read_indices(_folder(tmp_path, nino, range(2000, 2003)))


# --- the runners ---


def _record(values: dict[str, np.ndarray]) -> indices.MonthlyIndices:
    count = len(values["nina34"]) // 12
    years = np.repeat(np.arange(1950, 1950 + count), 12)
    return indices.MonthlyIndices(years, np.tile(MONTHS, count), values)


def _by_variant(outcomes: list) -> dict:
    return {outcome.variant: outcome for outcome in outcomes}


@needs_the_knowledge_base
def test_the_rule_wins_where_one_index_drives_another():
    # the PDO is what Niño 3.4 was a month before, so on its own it cannot be forecast
    # as well as with Niño 3.4 beside it; the others are noise
    rng = np.random.default_rng(0)
    values = {name: rng.standard_normal(900) for name in climate_indices.INDICES}
    for month in range(1, 900):
        values["nina34"][month] += 0.95 * values["nina34"][month - 1]
    values["pdo"][1:] = values["nina34"][:-1] + 0.5 * values["pdo"][1:]
    # an index with a season of its own, which has to be taken out first
    values["nina34"] += 20.0 * np.sin(2.0 * np.pi * np.arange(900) / 12.0)
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = knowledge_base["climate_indices_forecast_v1"]
    found = _by_variant(
        climate_indices.run_index_forecast(knowledge_base, scenario, _record(values))
    )
    assert found["pacific_decadal"].skill > 0.05
    assert found["baseline"].passed
    # one pattern cannot hold them all
    assert found["one_pattern"].error > found["baseline"].error


@needs_the_knowledge_base
def test_the_fit_finds_the_warming_and_the_delayed_response():
    rng = np.random.default_rng(1)
    nino = rng.standard_normal(900)
    values = {name: rng.standard_normal(900) for name in climate_indices.INDICES}
    values["nina34"] = nino
    decades = np.arange(900) / 120.0
    warmth = 0.2 * decades + 0.05 * rng.standard_normal(900)
    warmth[3:] += 0.1 * nino[:-3]
    values["global_temperature"] = warmth
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = knowledge_base["el_nino_and_global_temperature_v1"]
    found = _by_variant(
        climate_indices.run_index_response(knowledge_base, scenario, _record(values))
    )
    baseline = found["baseline"]
    assert baseline.passed
    assert baseline.extra["warming_per_decade"] == pytest.approx(0.2, abs=0.01)
    assert baseline.extra["warming_per_nino_degree"] == pytest.approx(0.1, abs=0.01)
    # misfits with no memory, for which the textbook interval is right
    assert found["textbook_interval"].passed
    assert found["textbook_interval_in_every_period"].passed
    assert baseline.extra["misfit_memory"] == pytest.approx(0.0, abs=0.1)
    # Niño 3.4 of the wrong month says nothing, and one wrong month ruins the fit
    assert found["no_delay"].skill < 0.05
    assert found["one_missing_code"].skill < -1.0
    # with no eruption in the record, leaving its months out gains nothing
    assert not found["without_pinatubo"].passed
