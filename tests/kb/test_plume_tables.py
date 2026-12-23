"""The plume tables' sentences: the reader of the published tables, the steps, and each
runner on plumes whose sources and sizes are known."""

from __future__ import annotations

import datetime
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from geobench.kb import knowledge
from geobench.kb.backends.numpy import clustering, extremes
from geobench.kb.runners import plume_tables
from geobench.worlds.observers.plumes import PlumeTable, kept_sheet, read_plumes


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)
METRES_PER_DEGREE = 111_195.0


# --- the reader ---


def test_the_plumes_are_put_in_the_order_they_were_seen(tmp_path):
    path = tmp_path / "plumes.csv"
    path.write_text(
        "source_id,candidate_id,plume_lat,plume_lon,date,qplume,sigma_qplume\n"
        "P2,GAO20191016t171935p0000-E,32.0,-103.0,2019-10-16,50.0,5.0\n"
        "P1,ang20191016t145145-2,31.0,-102.0,2019-10-16,700.0,70.0\n"
        "P2,ang20190922t192642-2,32.0,-103.0,2019-09-22,90.0,9.0\n"
    )
    table = read_plumes(path)
    assert table.sources.tolist() == ["P2", "P1", "P2"]
    assert table.aircraft.tolist() == ["ang", "ang", "GAO"]
    # each source once, with the rate it was first seen at
    assert table.first_seen().rates.tolist() == [90.0, 700.0]
    assert str(table.days[0]) == "2019-09-22"


def test_the_sheet_keeps_the_rows_inside_the_box(monkeypatch):
    # xlrd is only in the environment records, so its part of the work is stated here
    def row(*values):
        return [
            SimpleNamespace(value=v, ctype=3 if v == 43754.0 else 2) for v in values
        ]

    header = [SimpleNamespace(value=name) for name in ("rate", "lat", "date")]
    rows = [header, row(5.0, 32.0, 43754.0), row(6.0, 40.0, 43754.0)]
    sheet = SimpleNamespace(get_rows=lambda: iter(rows))
    book = SimpleNamespace(datemode=0, sheet_by_name=lambda name: sheet)
    epoch = datetime.datetime(1899, 12, 30)
    xlrd = SimpleNamespace(
        XL_CELL_DATE=3,
        open_workbook=lambda file_contents: book,
        xldate_as_datetime=lambda day, mode: epoch + datetime.timedelta(day),
    )
    monkeypatch.setitem(sys.modules, "xlrd", xlrd)
    kept = kept_sheet(b"", "plumes", ["date", "rate"], {"lat": [30.5, 34.5]})
    assert kept.decode() == "date,rate\n2019-10-16,5.0\n"


# --- the steps ---


def test_density_clustering_is_the_definition():
    # against the definition, point by point, on groups that touch and points alone
    rng = np.random.default_rng(0)
    points = rng.uniform(0.0, 10.0, (150, 2))
    for fewest in (1, 3, 5):
        labels = clustering.density_clustering(points, 0.8, fewest)
        gaps = np.linalg.norm(points[:, None] - points[None], axis=-1)
        near = gaps <= 0.8
        core = near.sum(axis=1) >= fewest
        assert np.array_equal(labels < 0, ~np.any(near & core, axis=1))
        # core points within reach share a cluster, and clusters start in order
        first, second = np.nonzero(near & core & core[:, None])
        assert np.array_equal(labels[first], labels[second])
        starts = [np.flatnonzero(core & (labels == k))[0] for k in range(labels.max())]
        assert starts == sorted(starts)
        # a border point joins the earliest cluster it reaches
        for border in np.flatnonzero(~core & (labels >= 0)):
            assert labels[border] == labels[near[border] & core].min()


def test_a_cluster_is_no_larger_than_its_links():
    points = np.array([[0.0], [1.0], [2.0], [4.0], [5.0]])
    assert clustering.density_clustering(points, 1.0, 2).tolist() == [0, 0, 0, 1, 1]


def test_the_index_of_a_random_grouping_is_about_nothing():
    rng = np.random.default_rng(0)
    labels, truth = rng.integers(0, 20, (2, 5000))
    assert abs(clustering.adjusted_rand_index(labels, truth)) < 0.01


def test_the_cut_lognormal_is_a_cut_normal_of_the_logarithm():
    # log x is a normal cut off at log u, so p(x) = p(log x) / x
    x = np.geomspace(2.0, 4000.0, 50)
    for centre, spread in ((0.5, 1.0), (-40.0, 8.0)):
        logs = stats.truncnorm((np.log(2.0) - centre) / spread, np.inf, centre, spread)
        density = extremes.cut_lognormal_log_density(x, 2.0, centre, spread)
        assert density == pytest.approx(logs.logpdf(np.log(x)) - np.log(x))


# --- the fits ---


def test_the_fits_find_the_distribution_they_were_drawn_from():
    rng = np.random.default_rng(0)
    pareto = stats.genpareto.rvs(0.4, 600.0, 500.0, size=20000, random_state=rng)
    fit = extremes.fit_pareto(pareto, 600.0)
    assert fit.shape == pytest.approx(0.4, abs=0.03)
    assert not fit.no_maximum
    sizes = stats.lognorm.rvs(1.0, scale=400.0, size=40000, random_state=rng)
    fit = extremes.fit_lognormal(sizes[sizes > 600.0], 600.0)
    known = stats.lognorm.sf([1800.0, 600.0], 1.0, scale=400.0)
    assert fit.share_above(1800.0) == pytest.approx(known[0] / known[1], abs=0.01)
    assert not fit.no_maximum


def test_a_fit_without_a_maximum_says_so():
    # sizes that crowd at their largest: the Pareto's density there grows without bound
    crowded = np.array([610.0, 1400.0, 1480.0, 1495.0, 1499.0, 1500.0])
    assert extremes.fit_pareto(crowded, 600.0).no_maximum
    # sizes with a tail heavier than a power law's: no lognormal is the best
    heavy = 600.0 * np.exp(np.array([0.001, 0.002, 0.01, 0.05, 0.3, 5.0]))
    assert extremes.fit_lognormal(heavy, 600.0).no_maximum


# --- the runners ---


def _plumes(rng: np.random.Generator, years: list[str]) -> PlumeTable:
    # 400 sources, each seen three times to within ten metres, 600 m apart in the south
    # and 3 km apart in the north; every tenth has the next one twenty metres away, and
    # no distance can tell them apart
    sources = np.repeat(np.arange(400), 3)
    row, column = np.divmod(sources, 20)
    step = np.where(row < 10, 600.0, 3000.0)
    north, east = 3000.0 * row, step * column
    east[sources % 10 == 1] -= step[sources % 10 == 1] - 20.0
    count = sources.size
    rates = np.repeat(
        600.0 + stats.genpareto.rvs(0.4, 0.0, 500.0, 400, random_state=rng), 3
    )
    return PlumeTable(
        sources=sources.astype(str),
        aircraft=np.array(["GAO", "ang"])[np.arange(count) % 2],
        days=np.resize(np.array(years, dtype="datetime64[D]"), count),
        latitudes=32.0 + (north + rng.normal(0.0, 10.0, count)) / METRES_PER_DEGREE,
        longitudes=-103.0
        + (east + rng.normal(0.0, 10.0, count))
        / (METRES_PER_DEGREE * np.cos(np.radians(32.0))),
        rates=rates,
    )


def _by_variant(outcomes: list) -> dict:
    return {outcome.variant: outcome for outcome in outcomes}


@needs_the_knowledge_base
def test_sources_far_apart_are_found_and_close_ones_are_not():
    rng = np.random.default_rng(0)
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = knowledge_base["same_leak_from_position_v1"]
    tables = _plumes(rng, ["2019-10-01"]), _plumes(rng, ["2020-07-01"])
    found = _by_variant(plume_tables.run_grouping(knowledge_base, scenario, *tables))
    assert found["baseline"].extra["sources_whole"] == pytest.approx(0.8, abs=0.02)
    # a pair taken for one joins 15 pairs of plumes where 6 are right: with 40 pairs and
    # 320 sources alone, 1200 of the 1560 pairs joined are right
    assert found["baseline"].extra["agreement"] == pytest.approx(2400 / 2760, abs=0.02)
    # sources this far apart suit a grid as well, so the gain is a tie and no win
    assert 0.0 < found["baseline"].skill < 0.01
    assert not found["baseline"].passed
    # the crowded sources touch at this radius, and none has five plumes
    assert not found["radius_of_a_satellite"].passed
    assert found["five_plumes_make_a_source"].extra["sources_whole"] == 0.0
    # one year is one split
    assert len(found["later_flights"].split_skills) == 1


@needs_the_knowledge_base
def test_the_heavy_tail_wins_on_leaks_that_have_one():
    rng = np.random.default_rng(1)
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = {**knowledge_base["large_leak_sizes_v1"], "draws": 20}
    later = _plumes(rng, ["2020-07-01"] * 3 + ["2021-07-01"] * 3 + ["2021-08-01"] * 3)
    tables = _plumes(rng, ["2019-10-01"]), later
    found = _by_variant(plume_tables.run_sizes(knowledge_base, scenario, *tables))
    baseline = found["baseline"]
    assert baseline.extra["shape"] == pytest.approx(0.4, abs=0.15)
    assert baseline.extra["leaks_fitted"] == 400
    assert baseline.extra["leaks_held_out"] == 400
    assert found["against_a_light_tail"].passed
    # the score is the geometric mean of 1 / p: above the density's own spread of sizes
    assert baseline.error == pytest.approx(500.0 * np.exp(1.0 + 0.4), rel=0.15)
    # a tail this heavy seldom looks as if it ended, though it can in ten leaks
    assert baseline.extra["rules_a_leak_out"] == 0.0
    assert 0.0 < found["ten_leaks"].extra["rules_a_leak_out"] < 0.7
    # fits to ten leaks are worse than the fit to them all
    assert found["ten_leaks"].error > baseline.error
