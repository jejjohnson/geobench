"""The browser of the docs: its scores against a hand computation, and its records
against what the repository holds. New data and plots go into the browser with the
change that adds them (``.claude/rules/browser.md``)."""

from __future__ import annotations

import ast
import base64
import dataclasses
import datetime
import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from geobench.browser import alarms, estimates, fills, gaps, records, sections
from geobench.core.fields import (
    AlarmedSeries,
    EstimatedReadings,
    FilledMaps,
    FilledSeries,
    MappedSections,
)
from geobench.figures.packed import pack_field


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs" / "browser"
METRICS = ROOT / "results" / "metrics" / "browser"
PLOTS = ROOT / "docs" / "apps" / "browser" / "plots.js"
if not CONFIGS.is_dir():
    # A built distribution ships tests/ without the repository root.
    pytest.skip("configs/browser is not present", allow_module_level=True)


def _yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


BENCHES = [_yaml(path) for path in sorted((CONFIGS / "benches").glob("*.yaml"))]
RAN = [bench for bench in BENCHES if bench.get("results")]
OF_SCENARIOS = [bench for bench in RAN if "scenario" in bench]
OF_REPORTS = [bench for bench in RAN if "report" in bench]


@pytest.fixture(scope="module")
def shown() -> dict:
    return records.read_records(CONFIGS, METRICS)


# --- what the repository holds ---


def test_everything_the_repository_holds_is_in_the_browser(shown):
    present = {
        "scenarios": {p.stem for p in (ROOT / "configs" / "scenarios").glob("*.yaml")},
        "records": {p.stem for p in (ROOT / "configs" / "records").glob("*.yaml")},
        "reports": {p.parent.name for p in (ROOT / "reports").glob("*/README.md")},
    }
    # the source of the two apps of plots, and not a report on data
    present["reports"].discard("plot-standards")
    lines = records.missing(shown, present, _yaml(CONFIGS / "not_shown.yaml"))
    assert not lines, (
        "\n".join(lines) + "\nAdd its record to configs/browser/ in this change; "
        ".claude/rules/browser.md says how. Do not add it to not_shown.yaml."
    )


@pytest.mark.parametrize("bench", OF_SCENARIOS, ids=lambda bench: bench["id"])
def test_a_bench_agrees_with_its_scenario_and_its_stage(bench):
    scenario = _yaml(ROOT / "configs" / "scenarios" / f"{bench['scenario']}.yaml")
    saved = {v["id"] for v in scenario["variants"] if v.get("save_fields")}
    # a scenario may have several benches, such as one for each of its gauges
    together = [b for b in OF_SCENARIOS if b["scenario"] == bench["scenario"]]
    results = [result for b in together for result in b["results"]]
    used = {name for result in results for name in result["maps"].values()}
    # a variant saved and not shown would be new data that nobody sees
    assert used == saved
    stage = _yaml(ROOT / "dvc.yaml")["stages"]["browser_bench"]["foreach"]
    assert stage[bench["id"]]["scenario"] == bench["scenario"]


@pytest.mark.parametrize("bench", OF_REPORTS, ids=lambda bench: bench["id"])
def test_a_bench_agrees_with_its_report(bench):
    settings = _yaml(ROOT / "configs" / "reports" / f"{bench['report']}.yaml")
    (own,) = [part for part in settings.values() if part.get("bench") == bench["id"]]
    results = {result["id"] for result in bench["results"]}
    scored = json.loads((METRICS / f"{bench['id']}.json").read_text())
    # every method that was scored is shown, and every split
    assert results == {name.split(".")[0] for name in scored if ".all.rmse" in name}
    splits = {name.split("_split_")[1] for name in scored if "_split_" in name}
    assert len(splits) == len(bench["splits"])
    assert {case["method"] for case in own["verdicts"]} <= results


@pytest.mark.parametrize("bench", RAN, ids=lambda bench: bench["id"])
def test_a_bench_answers_every_question_with_a_plot_or_a_reason(bench):
    drawn = set(re.findall(r'PLOTS\["([\w-]+)"\]', PLOTS.read_text(encoding="utf-8")))
    for question in records.QUESTIONS:
        answer = bench["plots"][question]
        assert ("plot" in answer) != ("none" in answer), question
    named = [answer.get("plot", []) for answer in bench["plots"].values()]
    names = {n for name in named for n in ([name] if isinstance(name, str) else name)}
    assert names <= drawn


RULE = _yaml(CONFIGS / "plots.yaml")
KINDS = [kind for one in _yaml(CONFIGS / "categories.yaml") for kind in one["kinds"]]


@pytest.mark.parametrize("bench", RAN, ids=lambda bench: bench["id"])
def test_a_page_has_the_plots_of_its_problem(bench):
    assert records.departures(bench, RULE) == []


@pytest.mark.parametrize(
    "bench", [b for b in BENCHES if "figures" in b], ids=lambda bench: bench["id"]
)
def test_a_page_shows_every_figure_of_its_report(bench):
    folder = ROOT / "reports" / bench["report"]
    # a report of several pages has a script, a stage and a bench for each
    draw = bench.get("drawn_by", "draw")
    drawing = ast.parse((folder / f"{draw}.py").read_text(encoding="utf-8"))
    (figures,) = [
        ast.literal_eval(line.value)
        for line in drawing.body
        if isinstance(line, ast.Assign) and line.targets[0].id == "FIGURES"
    ]
    assert bench["figures"] == figures
    outs = _yaml(folder / "dvc.yaml")["stages"][draw]["outs"]
    assert f"../../docs/apps/browser/data/{bench['id']}" in outs


def test_every_problem_has_its_plots():
    assert set(RULE["problems"]) == {kind["id"] for kind in KINDS}
    for problem, plots in RULE["problems"].items():
        assert tuple(plots) == tuple(records.QUESTIONS), problem
    questions = [
        names for plots in RULE["problems"].values() for names in plots.values()
    ]
    named = {name for names in questions for name in names}
    assert named == set(RULE["plots"])


def test_a_plot_is_drawn_as_a_standard_one_that_exists():
    named = {plot["standard"] for plot in RULE["plots"].values()} - {None}
    assert named <= set(_yaml(ROOT / "docs" / "apps" / "plots" / "plots.yaml"))


def test_the_table_of_plots_for_readers_is_the_rule():
    page = ROOT / "docs" / "design" / "standard_plots.md"
    lines = page.read_text(encoding="utf-8").splitlines()
    for kind in KINDS:
        plots = RULE["problems"][kind["id"]].values()
        cells = [", ".join(f"`{name}`" for name in names) or "none" for names in plots]
        assert " | ".join([f"| {kind['name']}", *cells]) + " |" in lines
    for name, plot in RULE["plots"].items():
        what = plot["what"][0].upper() + plot["what"][1:]
        standard = f"`{plot['standard']}`" if plot["standard"] else "to be drawn"
        assert f"| `{name}` | {what} | {standard} |" in lines


def test_the_browser_has_the_scores_the_scenario_reported():
    # two ways to the same numbers: the run itself, and the maps it saved
    kb = ROOT / "results" / "metrics" / "kb" / "gulf_stream_cloud_gaps_v1.json"
    reported = json.loads(kb.read_text())
    scored = json.loads((METRICS / "gulf-stream-clouds.json").read_text())
    same = {
        "all": "baseline",
        "two_days": "hidden_two_days_at_most",
        "ten_days": "hidden_ten_days_or_more",
        "front": "along_the_front",
        "readings": "satellite_readings",
    }
    for part, variant in same.items():
        for result, name in (("patterns", "rmse"), ("line", "baseline_rmse")):
            expected = pytest.approx(reported[f"{variant}.{name}"], rel=1e-6)
            assert scored[f"{result}.{part}.rmse"] == expected
    for result, variant in (("patterns", "baseline"), ("one_pattern", "one_pattern")):
        expected = pytest.approx(reported[f"{variant}.front_kept"], rel=1e-6)
        assert scored[f"{result}.slope_kept"] == expected


def test_the_florida_gaps_have_the_scores_the_scenario_reported():
    kb = ROOT / "results" / "metrics" / "kb" / "florida_current_gaps_v1.json"
    reported = json.loads(kb.read_text())
    scored = json.loads((METRICS / "florida-gaps.json").read_text())
    long_memory = "time_scale_ten_times_too_long"
    for result, name in {
        "gp": "baseline.error",
        "line": "baseline.baseline_error",
        "gp_long_memory": f"{long_memory}.error",
    }.items():
        assert scored[f"{result}.all.rmse"] == pytest.approx(reported[name], rel=1e-6)
    for result, name in {"gp": "baseline", "gp_long_memory": long_memory}.items():
        held = pytest.approx(100 * reported[f"{name}.coverage"], rel=1e-6)
        assert scored[f"{result}.inside"] == held


def test_the_lost_salinity_has_the_scores_the_scenario_reported():
    kb = ROOT / "results" / "metrics" / "kb" / "argo_lost_salinity_v1.json"
    reported = json.loads(kb.read_text())
    scored = json.loads((METRICS / "argo-lost-salinity.json").read_text())
    for part, variant in {
        "upper": "interval_in_the_upper_200",
        "below": "below_200",
    }.items():
        for name, expected in {
            f"polynomial.{part}.rmse": reported[f"{variant}.baseline_rmse"],
            f"gp.{part}.rmse": reported[f"{variant}.rmse"],
            f"gp.{part}.inside": 100 * reported[f"{variant}.coverage"],
            f"gp.{part}.draws_won": 100 * reported[f"{variant}.draws_won"],
        }.items():
            assert scored[name] == pytest.approx(expected, rel=1e-6), name


@pytest.mark.parametrize(
    ("bench", "scenario", "same"),
    [
        (
            "gulf-stream-noise",
            "gulf_stream_noise_learned_v1",
            {
                "one_size": "baseline.baseline_rmse",
                "learned": "baseline.rmse",
                "full_maps": "against_the_noise_of_the_full_maps.baseline_rmse",
                "error_bars": "tuned_on_its_own_error_bars.rmse",
            },
        ),
        (
            "gulf-stream-visits",
            "gulf_stream_visits_chosen_v1",
            {
                "round": "against_a_rota_that_spreads_out.baseline_rmse",
                "noisy_round": "against_the_noisy_half_spread_out.baseline_rmse",
                "chosen": "against_a_rota_that_spreads_out.rmse",
                "one_size": "against_choosing_with_one_size.baseline_rmse",
                "turned": "noise_the_wrong_way_round.rmse",
            },
        ),
    ],
)
def test_the_sections_have_the_scores_the_scenario_reported(bench, scenario, same):
    kb = ROOT / "results" / "metrics" / "kb" / f"{scenario}.json"
    reported = json.loads(kb.read_text())
    scored = json.loads((METRICS / f"{bench}.json").read_text())
    for result, name in same.items():
        expected = pytest.approx(reported[name], rel=1e-6)
        assert scored[f"{result}.all.rmse"] == expected, name


# --- the records ---


RIVER = [b for b in OF_SCENARIOS if b["scenario"] == "river_begins_to_rise_v1"]


def test_every_variant_of_the_rivers_is_on_a_page():
    path = ROOT / "configs/scenarios/river_begins_to_rise_v1.yaml"
    ran = {variant["id"] for variant in yaml.safe_load(path.read_text())["variants"]}
    shown = {v for b in RIVER for r in b["results"] for v in r["maps"].values()}
    assert shown == ran


@pytest.mark.parametrize("bench", RIVER, ids=lambda bench: bench["id"])
def test_the_rises_have_the_scores_the_scenario_reported(bench):
    ran = json.loads(
        (ROOT / "results/metrics/kb/river_begins_to_rise_v1.json").read_text()
    )
    scored = json.loads((METRICS / f"{bench['id']}.json").read_text())
    for result in bench["results"]:
        rival = result["from"] == "rival_alarms"
        for part, variant in result["maps"].items():
            key, who = f"{result['id']}.{part}", "rival_" if rival else ""
            loss = "baseline_error" if rival else "error"
            pairs = [("loss", loss)]
            pairs += [(name, f"{who}{name}") for name in ("caught", "false_alarms")]
            for ours, theirs in pairs:
                assert scored[f"{key}.{ours}"] == pytest.approx(
                    ran[f"{variant}.{theirs}"]
                ), (key, ours)
            assert scored[f"{part}.cells"] == ran[f"{variant}.rises"]


def test_a_typed_name_that_is_no_metric_is_an_error():
    assert records.filled(["{a.b:.1f} of {n:,.0f}"], {"a.b": 1.26, "n": 1e3}) == [
        "1.3 of 1,000"
    ]
    with pytest.raises(KeyError):
        records.filled("{gone}", {})


def test_the_list_of_what_is_not_shown_has_to_shrink():
    known = {"benches": [{"scenario": "a"}], "datasets": []}
    present = {"scenarios": {"a", "b", "c"}}
    lines = records.missing(known, present, {"scenarios": ["a", "b", "gone"]})
    assert [line.split(":")[1].split()[0] for line in lines] == ["c", "a", "gone"]


def _write(folder: Path, name: str, content: object) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content), encoding="utf-8")


def test_records_that_do_not_fit_together_are_errors(tmp_path):
    _write(tmp_path, "categories.yaml", [{"id": "c", "kinds": [{"id": "p"}]}])
    rule = {"plots": {"map": {"what": "a map"}}, "problems": {"p": {"right": ["map"]}}}
    _write(tmp_path, "plots.yaml", rule)
    bench = {"id": "b", "problem": "p", "dataset": "d", "rival": "m"}
    _write(tmp_path, "benches/b.yaml", bench)
    with pytest.raises(ValueError, match="b names d"):
        records.read_records(tmp_path, tmp_path)
    _write(tmp_path, "datasets/d.yaml", {"id": "d"})
    _write(tmp_path, "models/m.yaml", {"id": "m"})
    found = records.read_records(tmp_path, tmp_path)
    problem = {"id": "p", "category": "c", "page": False, "plots": {"right": ["a map"]}}
    assert found["problems"] == [problem]

    _write(tmp_path, "benches/b.yaml", bench | {"results": [{"model": "m"}]})
    with pytest.raises(FileNotFoundError, match="browser_bench"):
        records.read_records(tmp_path, tmp_path)
    _write(tmp_path, "benches/b.yaml", bench)
    _write(tmp_path, "problems/q.yaml", {"id": "q"})
    with pytest.raises(ValueError, match="no category lists: q"):
        records.read_records(tmp_path, tmp_path)
    _write(tmp_path, "problems/q.yaml", {"id": "p"})
    with pytest.raises(ValueError, match=r"q\.yaml holds the record p"):
        records.read_records(tmp_path, tmp_path)


# --- the scores of maps with holes ---


def _filled() -> FilledMaps:
    # two splits of five days on 6 by 6 cells, the temperature rising by a degree a row
    truth = np.broadcast_to(np.arange(6.0)[:, None], (10, 6, 6)).copy()
    seen = np.ones(truth.shape, bool)
    seen[1, 2:5, 2:5] = False
    seen[6:9, 1:5, 1:5] = False
    # the method is off by 2 in the first split and by 1 in the second
    off = np.where(np.arange(10) < 5, 2.0, 1.0)[:, None, None]
    return FilledMaps(
        days=np.arange(737000, 737010),
        splits=np.repeat([1, 2], 5),
        latitudes=np.arange(33.0, 39.0),
        longitudes=np.arange(-65.0, -59.0),
        prediction=np.where(seen, truth, truth + off),
        rival=np.where(seen, truth, truth - 3.0),
        reference=truth,
        seen=seen,
        judged=~seen,
    )


BENCH = {
    "score": {"unit": "°C"},
    "parts": [{"id": "all"}, {"id": "one_day", "gap_days": [1, 1]}],
    "results": [
        {"id": "method", "from": "prediction", "maps": {"maps": "run"}},
        {"id": "rival", "from": "rival", "maps": {"maps": "run"}},
    ],
    "ages": [[1, 1], [2, 5]],
    "shown": {"split": 2, "step": 0.1, "error_step": 0.01},
}


def test_a_bench_scores_each_part_by_hand():
    metrics = fills.score_bench(BENCH, {"front_share": 0.5}, lambda _: _filled())
    # 9 cells hidden for a day and off by 2, 48 hidden for three days and off by 1
    assert metrics["all.cells"] == 57
    assert metrics["method.all.rmse"] == pytest.approx(np.sqrt((9 * 4 + 48) / 57))
    assert metrics["method.all.rmse_split_1"] == pytest.approx(2.0)
    assert metrics["method.one_day.rmse"] == pytest.approx(2.0)
    assert metrics["method.hidden_2_to_5_days.rmse"] == pytest.approx(1.0)
    assert metrics["hidden_2_to_5_days.cells"] == 48
    assert metrics["rival.all.rmse"] == pytest.approx(3.0)
    # a fill that is off by a constant inside the hole keeps the slope there
    assert metrics["method.slope_kept"] == pytest.approx(1.0)


def test_a_part_that_a_result_did_not_run_has_no_score():
    part = {"id": "readings", "truth": "readings"}
    metrics = fills.score_bench(
        BENCH | {"parts": [*BENCH["parts"], part]},
        {"front_share": 0.5},
        lambda _: _filled(),
    )
    assert not [name for name in metrics if "readings" in name]


def _unpack(packed: dict) -> np.ndarray:
    # what `unpack` of docs/apps/shared/engine.js does
    raw = zlib.decompress(base64.b64decode(packed["packed"]), -15)
    low, high = np.frombuffer(raw, np.uint8).reshape(2, -1).astype(np.int64)
    zigzag = low | (high << 8)
    whole = np.where(zigzag & 1, -(zigzag + 1) // 2, zigzag // 2)
    whole = whole.reshape(packed["shape"])
    for axis, times in enumerate(packed["along"]):
        for _ in range(times):
            whole = np.cumsum(whole, axis=axis)
    whole %= 65536
    values = packed["low"] + (whole - 1) * packed["step"]
    return np.where(whole == 0, np.nan, values)


@pytest.mark.parametrize("along", [(0, 0, 0), (1, 1, 1), (2, 0, 1)])
def test_a_packed_field_comes_back_to_half_a_step(along):
    values = np.random.default_rng(0).normal(15, 8, (4, 5, 6))
    values[1, 2, 3] = np.nan
    back = _unpack(pack_field(values, 0.1, along))
    np.testing.assert_allclose(back, values, atol=0.0501)


def test_a_step_too_small_for_16_bits_is_an_error():
    with pytest.raises(ValueError, match="too small"):
        pack_field(np.array([0.0, 1.0]), 1e-6, (0,))


def test_the_maps_of_a_page_are_those_of_the_split_it_shows():
    files = fills.bench_maps(BENCH, lambda _: _filled())
    assert set(files) == {"maps", "fill-method", "fill-rival", "errors"}
    maps = files["maps"]
    # days since 1970, as the engine counts them
    assert maps["days"][0] == 737005 - 719163
    truth = _filled().reference[5:]
    np.testing.assert_allclose(_unpack(maps["truth"]), truth, atol=0.0501)
    fill = _unpack(files["fill-method"]["fill"])
    assert np.isfinite(fill).sum() == 48
    np.testing.assert_allclose(fill[1, 2, 2], truth[1, 2, 2] + 1.0, atol=0.0501)
    # hidden on one day of the first split and three of the second: √((4 + 3) / 4)
    errors = _unpack(files["errors"]["rmse"]["method"])
    assert errors[2, 2] == pytest.approx(np.sqrt(7 / 4), abs=0.01)
    # a cell that was never hidden has no error
    assert np.isnan(errors[0, 0])


# --- the scores of a record with gaps ---


def _filled_series() -> FilledSeries:
    # twenty days across a new year, day k reads k; three hidden days, then five, and
    # one day on which nothing was ever read
    truth = np.arange(20.0)
    judged = np.zeros(20, bool)
    judged[2:5] = judged[10:15] = True
    truth[17] = np.nan
    first = datetime.date(1999, 12, 24).toordinal()
    return FilledSeries(
        days=first + np.arange(20),
        # off by 1 in the first gap, by 2 in the second, with an error of 1 stated
        prediction=np.arange(20.0) + np.where(np.arange(20) < 8, 1.0, 2.0),
        spread=np.ones(20),
        rival=np.full(20, 4.0),
        reference=truth,
        seen=~judged & np.isfinite(truth),
        judged=judged,
        # one path that moves twice as much as the readings, and one that stands still
        draws=np.stack([2 * np.arange(20.0), np.zeros(20)]),
    )


GAPS = {
    "score": {"unit": "Sv"},
    "splits": [1999, 2000],
    "parts": [
        {"id": "all"},
        {"id": "edge", "days_away": [1, 1]},
        {"id": "long", "gap_days": [4, 10]},
    ],
    "results": [
        {"id": "method", "from": "prediction", "maps": {"maps": "run"}},
        {"id": "rival", "from": "rival", "maps": {"maps": "run"}},
    ],
    "ages": [[1, 1], [2, 3], [4, 9]],
    "crps_levels": 200,
    "shown": {"step": 0.01},
}
SCENARIO = {"expected": {"interval": 0.9}}


def test_a_record_with_gaps_is_scored_by_hand():
    metrics = gaps.score_gaps(GAPS, SCENARIO, lambda _: _filled_series())
    assert (metrics["gaps"], metrics["days"]) == (2, 20)
    assert (metrics["read"], metrics["given"]) == (19, 11)
    assert [metrics[f"{part}.cells"] for part in ("all", "edge", "long")] == [8, 4, 5]
    assert metrics["method.all.rmse"] == pytest.approx(np.sqrt((3 * 1 + 5 * 4) / 8))
    assert metrics["method.edge.rmse"] == pytest.approx(np.sqrt((2 * 1 + 2 * 4) / 4))
    assert metrics["method.long.rmse"] == pytest.approx(2.0)
    assert metrics["method.all.rmse_split_1"] == pytest.approx(1.0)
    assert metrics["method.all.rmse_split_2"] == pytest.approx(2.0)
    assert metrics["away_2_to_3_days.cells"] == 4
    # no hidden day lies that far from a reading
    assert "method.away_4_to_9_days.rmse" not in metrics
    assert metrics["method.mean_error"] == pytest.approx(13 / 8)
    # the 90 % range reaches 1.64 to both sides, which only the first gap is within
    assert metrics["method.inside"] == pytest.approx(100 * 3 / 8)
    assert "rival.inside" not in metrics
    # an answer that is off by a constant in each gap moves as the readings do
    assert metrics["method.movement_kept"] == pytest.approx(1.0)
    assert metrics["rival.movement_kept"] == 0.0
    assert metrics["method.draws_movement_kept"] == pytest.approx(1.0)
    assert "rival.draws_movement_kept" not in metrics
    assert metrics["method.inside_split_1"] == pytest.approx(100.0)
    assert metrics["method.inside_split_2"] == 0.0
    # CRPS of a normal: σ (z (2 Φ(z) − 1) + 2 φ(z) − 1 / √π), at z = 1 and z = 2
    assert metrics["method.crps"] == pytest.approx((3 * 0.6024 + 5 * 1.4528) / 8, 1e-3)
    # and of a single value: |4 − y|, over 2, 3, 4 and 10 to 14
    assert metrics["rival.crps"] == pytest.approx((2 + 1 + 0 + 6 + 7 + 8 + 9 + 10) / 8)


def test_the_files_of_a_record_hold_its_gaps_and_the_ranges():
    files = gaps.gap_files(GAPS, SCENARIO, lambda _: _filled_series())
    assert set(files) == {
        "record",
        "calibration",
        "fill-method",
        "fill-rival",
        "paths-method",
    }
    record = files["record"]
    # days since 1970, as the engine counts them
    assert (
        record["start"]
        == (datetime.date(1999, 12, 24) - datetime.date(1970, 1, 1)).days
    )
    assert record["gaps"] == [[2, 4], [10, 14]]
    assert record["half"] == pytest.approx(1.6449)
    readings = _unpack(record["readings"])
    assert np.isnan(readings[17])
    assert readings[12] == pytest.approx(12.0)
    # a value for every day without a reading, the one that nobody read too
    fill = _unpack(files["fill-method"]["fill"])
    assert np.flatnonzero(np.isfinite(fill)).tolist() == [2, 3, 4, *range(10, 15), 17]
    assert "spread" not in files["fill-rival"]
    paths = _unpack(files["paths-method"]["paths"])
    assert paths.shape == (2, 20)
    assert np.array_equal(np.isfinite(paths[0]), np.isfinite(fill))
    assert paths[:, 12] == pytest.approx([24.0, 0.0])
    calibration = files["calibration"]
    assert set(calibration["inside"]) == {"method"}
    # a range of 69 % reaches 1.02, and one of 68 % only 0.99
    assert calibration["stated"][67:69] == [0.68, 0.69]
    assert calibration["inside"]["method"][67:69] == [0.0, 3 / 8]


# --- the scores of estimated profiles ---


def _estimated(off: float = 1.0) -> EstimatedReadings:
    # two profiles with a reading at 10 and at 500 dbar, a stretch each, asked in two
    # draws; the rows go stretch by stretch, as the scenario saves them
    rows = [(s, d, s - 1, p) for s in (1, 2) for d in (1, 2) for p in (10.0, 500.0)]
    splits, draws, profiles, pressure = (np.array(c) for c in zip(*rows, strict=True))
    truth = 35.0 + profiles + pressure / 1000
    # off by 1 in the first draw and by 3 in the second, and a tenth of it below
    errors = off * np.where(draws == 1, 1.0, 3.0) * np.where(pressure < 200, 1.0, 0.1)
    return EstimatedReadings(
        splits=splits,
        draws=draws,
        profiles=profiles,
        days=datetime.date(1970, 1, 1).toordinal() + 10 * profiles,
        pressure=pressure,
        temperature=20.0 - pressure / 100,
        reference=truth,
        prediction=truth + errors,
        spread=np.ones(8),
        rival=truth - 2.0,
        rival_spread=np.full(8, 0.5),
    )


ESTIMATES = {
    "score": {"unit": ""},
    "rival": "simple",
    "parts": [
        {"id": "upper", "depths": [0, 200]},
        {"id": "below", "depths": [200, 3000]},
        {"id": "random", "depths": [0, 200], "hides": "random"},
    ],
    "results": [
        {
            "id": "rival",
            "model": "simple",
            "from": "rival",
            "maps": {"maps": "run", "random": "other"},
        },
        {
            "id": "method",
            "model": "gp",
            "from": "prediction",
            "maps": {"maps": "run", "random": "other"},
        },
        {
            "id": "second",
            "model": "gp",
            "from": "prediction",
            "maps": {"maps": "worse"},
        },
    ],
    "layers": [0, 100, 1000],
    "shown": {"step": 0.001, "axis": "Practical salinity"},
}
DRAWN = {"expected": {"interval": 0.9}, "draws": 2, "readings": 7}


def _read(name: str) -> EstimatedReadings:
    return _estimated({"run": 1.0, "other": 0.5, "worse": 5.0}[name])


def test_estimated_profiles_are_scored_by_hand():
    metrics = estimates.score_estimates(ESTIMATES, DRAWN, _read)
    counts = [metrics[n] for n in ("profiles", "readings", "draws", "learnt")]
    assert counts == [2, 4, 2, 7]
    assert metrics["upper.cells"] == metrics["below.cells"] == 2
    # off by 1 and by 3 above, and by a tenth of that below
    assert metrics["method.upper.rmse"] == pytest.approx(np.sqrt(5))
    assert metrics["method.below.rmse"] == pytest.approx(np.sqrt(0.05))
    assert metrics["method.upper.rmse_split_2"] == pytest.approx(np.sqrt(5))
    assert metrics["rival.upper.rmse"] == pytest.approx(2.0)
    # the range reaches 1.64 for the method, and half of that for the rival
    assert metrics["method.upper.inside"] == pytest.approx(50.0)
    assert metrics["method.below.inside"] == pytest.approx(100.0)
    assert metrics["rival.upper.inside"] == 0.0
    # the rival is off by 2, more than in the first draw and less than in the second
    assert metrics["method.upper.draws_won"] == pytest.approx(50.0)
    assert metrics["method.below.draws_won"] == pytest.approx(100.0)
    assert "rival.upper.draws_won" not in metrics
    # the other way of hiding, which one result did not run
    assert metrics["method.random.rmse"] == pytest.approx(np.sqrt(5) / 2)
    assert "second.random.rmse" not in metrics
    assert metrics["second.layer_0_to_100.rmse"] == pytest.approx(5 * np.sqrt(5))
    assert metrics["second.layer_100_to_1000.inside"] == pytest.approx(100.0)


def test_the_files_of_the_profiles_hold_every_draw():
    files = estimates.profile_files(ESTIMATES, DRAWN, _read)
    assert set(files) == {
        "profiles",
        "answer-rival",
        "answer-method",
        "answer-second",
    }
    profiles = files["profiles"]
    assert (profiles["starts"], profiles["days"]) == ([0, 2, 4], [0, 10])
    assert (profiles["splits"], profiles["draws"]) == ([1, 2], 2)
    assert (profiles["share"], profiles["half"]) == (0.9, pytest.approx(1.6449))
    assert profiles["scale"]["title"] == "Practical salinity"
    truth = np.array([35.01, 35.5, 36.01, 36.5])
    np.testing.assert_allclose(_unpack(profiles["truth"]), truth, atol=0.0006)
    pressure = _unpack(profiles["pressure"])
    np.testing.assert_allclose(pressure, [10, 500, 10, 500], atol=0.051)
    value = _unpack(files["answer-method"]["value"])
    np.testing.assert_allclose(value[0] - truth, [1, 0.1, 1, 0.1], atol=0.0011)
    np.testing.assert_allclose(value[1] - truth, [3, 0.3, 3, 0.3], atol=0.0011)
    spread = _unpack(files["answer-rival"]["spread"])
    np.testing.assert_allclose(spread, 0.5, atol=0.0006)


# --- sections that a filter maps ---


def _mapped() -> MappedSections:
    # one section of eight boxes over two cycles, a split each, mapped in one try; the
    # four northern boxes vary ten times as much as the others
    size = np.repeat([1.0, 10.0], 4)
    truth = np.array([[size, -size]])
    errors = np.repeat([1.0, 3.0], 4) * np.array([[1.0], [2.0]])
    visited = np.zeros((1, 1, 2, 8), bool)
    visited[..., 0, 0] = visited[..., 1, 7] = True
    rival_visited = np.zeros_like(visited)
    rival_visited[..., 0] = True
    return MappedSections(
        days=datetime.date(1970, 1, 1).toordinal() + np.array([10, 20]),
        splits=np.array([1, 2]),
        longitudes=np.array([-60.0]),
        latitudes=33.0 + 0.5 * np.arange(8),
        prediction=(truth + errors)[None],
        spread=np.full((1, 1, 2, 8), 2.0),
        visited=visited,
        rival=truth[None] - 5.0,
        rival_spread=np.full((1, 1, 2, 8), 1.0),
        rival_visited=rival_visited,
        reference=truth,
    )


MAPPED = {
    "score": {"unit": "cm"},
    "parts": [{"id": part, "boxes": part} for part in ("all", "lively", "quiet")],
    "results": [
        {"id": "round", "from": "rival", "maps": {"maps": "run"}},
        {"id": "chosen", "from": "prediction", "maps": {"maps": "run"}},
    ],
    "distances": [[0, 0], [1, 7]],
    "interval": 0.9,
    "shown": {"step": 0.1},
}


def test_mapped_sections_are_scored_by_hand():
    metrics = sections.score_sections(MAPPED, lambda _: _mapped())
    counts = [metrics[n] for n in ("tries", "sections", "cycles", "boxes", "visits")]
    assert counts == [1, 1, 2, 8, 1]
    assert (metrics["all.cells"], metrics["lively.cells"]) == (16, 8)
    # off by 1 and by 2 in the quiet half, and by 3 and by 6 in the lively one
    assert metrics["chosen.quiet.rmse"] == pytest.approx(np.sqrt(2.5))
    assert metrics["chosen.lively.rmse"] == pytest.approx(np.sqrt(22.5))
    assert metrics["chosen.all.rmse"] == pytest.approx(np.sqrt(12.5))
    assert metrics["chosen.all.rmse_split_1"] == pytest.approx(np.sqrt(5))
    assert metrics["round.lively.rmse"] == pytest.approx(5.0)
    # one of its two visits went to the lively half, and none of the rival's
    assert metrics["chosen.lively.visits"] == pytest.approx(50.0)
    assert metrics["round.lively.visits"] == 0.0
    # it read a quiet box, off by 1, and then a lively one, off by 6
    assert metrics["chosen.away_0_to_0.rmse"] == pytest.approx(np.sqrt(18.5))
    assert metrics["chosen.away_1_to_7.share"] == pytest.approx(87.5)
    # the range reaches 3.3: every error is inside but the 6
    assert metrics["chosen.inside"] == pytest.approx(75.0)
    assert (metrics["chosen.stated"], metrics["round.inside"]) == (2.0, 0.0)


def test_the_files_of_the_sections_hold_the_maps_and_the_visits(monkeypatch):
    # diagnostix is only in the geostack environment
    monkeypatch.setattr(sections, "_spectrum", lambda *_: (np.ones(1), np.ones(1)))
    files = sections.section_files(MAPPED, lambda _: _mapped())
    assert set(files) == {
        "sections",
        "answer-round",
        "answer-chosen",
        "errors",
        "calibration",
        "spectrum",
    }
    given, chosen = files["sections"], files["answer-chosen"]
    assert (given["days"], given["lat"]) == ([10, 20], [33.0, 36.5])
    assert given["km_per_box"] == pytest.approx(55.6, abs=0.1)
    mapped = _mapped()
    np.testing.assert_allclose(_unpack(given["truth"]), mapped.reference, atol=0.051)
    np.testing.assert_allclose(_unpack(chosen["value"]), mapped.prediction, atol=0.051)
    np.testing.assert_array_equal(_unpack(chosen["visited"]) == 1, mapped.visited)
    # a row for each box, a column for the section, over the two cycles
    rmse = _unpack(files["errors"]["rmse"]["chosen"])
    expected = np.sqrt(2.5) * np.repeat([1.0, 3.0], 4)
    np.testing.assert_allclose(rmse[:, 0], expected, atol=0.0051)
    # an error of half the spread is inside from 38.3 % on, and one of three never
    inside = files["calibration"]["inside"]["chosen"]
    assert (inside[37], inside[38]) == (0.0, 0.25)
    assert inside[98] == 0.75


def _marks(*where):
    return np.isin(np.arange(9), where)


# nine hourly readings: a rise from 2 to 4 in the first stretch, and one from 7 to 8
ALARMED = AlarmedSeries(
    seconds=3600 * np.arange(9),
    splits=np.array([1, 1, 1, 1, 1, 2, 2, 2, 2]),
    levels=np.array([1.0, 1.0, 1.0, 1.5, 2.0, 1.2, 1.0, 1.0, 1.6]),
    usual=np.ones(9),
    rising=_marks(2, 3, 4, 7, 8),
    judged=_marks(0, 5),
    # an hour early for the second rise, and missing the first with a false one
    alarms=_marks(0, 5, 6),
    # an hour late for the first rise, and again before it is over
    rival_alarms=_marks(3, 4),
)
RISES = {
    "parts": [{"id": "all"}],
    "results": [
        {"id": "sum", "from": "alarms", "maps": {"all": "tiny"}},
        {"id": "level", "from": "rival_alarms", "maps": {"all": "tiny"}},
    ],
    "shown": {"step": 0.1, "around_h": 1},
}
PRICES = {
    "score": {"early_h": 1, "missed_h": 12, "false_alarm_h": 12},
    "variants": [{"id": "tiny", "score": {"false_alarm_h": 6}}],
}


def test_alarms_are_scored_by_hand():
    metrics = alarms.score_alarms(RISES, PRICES, lambda variant: ALARMED)
    # the first rise is missed (12) with a false alarm (6); the second is caught
    # early (0), after a false alarm (6)
    assert metrics["sum.all.loss_split_1"] == pytest.approx(18)
    assert metrics["sum.all.loss_split_2"] == pytest.approx(6)
    assert metrics["sum.all.loss"] == pytest.approx(12)
    assert (metrics["sum.all.caught"], metrics["sum.all.false_alarms"]) == (1, 2)
    assert metrics["sum.all.precision"] == pytest.approx(100 / 3)
    assert metrics["sum.all.delay_h"] == 0
    # the rival is an hour late for the first rise, and misses the second
    assert metrics["level.all.loss_split_1"] == pytest.approx(1)
    assert metrics["level.all.loss_split_2"] == pytest.approx(12)
    assert metrics["level.all.loss"] == pytest.approx(6.5)
    assert metrics["level.all.precision"] == pytest.approx(100)
    assert (metrics["all.cells"], metrics["readings"]) == (2, 9)


def test_a_method_that_caught_nothing_has_no_delay():
    silent = dataclasses.replace(ALARMED, alarms=_marks())
    metrics = alarms.score_alarms(RISES, PRICES, lambda variant: silent)
    assert metrics["sum.all.loss"] == pytest.approx(12)
    assert "sum.all.precision" not in metrics
    assert "sum.all.delay_h" not in metrics


def test_the_file_of_the_alarms_says_what_became_of_each():
    record = alarms.alarm_files(RISES, PRICES, lambda variant: ALARMED)["record"]
    assert record["alarms"]["all"]["sum"] == [[0, -1], [5, -1], [6, 1]]
    assert record["alarms"]["all"]["level"] == [[3, 1], [4, 0]]
    assert record["delays"]["all"] == {"sum": [None, 0.0], "level": [1.0, None]}
    # the false alarm of hour 5 is within an hour of a rise, that of hour 0 is not
    assert record["moments"] == [
        {"from": 0, "to": 0, "rise": False},
        {"from": 2, "to": 4, "rise": True},
        {"from": 7, "to": 8, "rise": True},
    ]
    assert record["start"] == 0
    np.testing.assert_allclose(_unpack(record["minutes"]), [0] + [60] * 8)
    np.testing.assert_allclose(_unpack(record["levels"]), ALARMED.levels, atol=0.051)
