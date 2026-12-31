"""How a report scores its methods and says which one won."""

from __future__ import annotations

import json

import numpy as np
import pytest

from geobench.tutorials.benches import as_belief, judge, period_of, score, write_bench


def test_a_belief_is_of_the_logarithm():
    belief = as_belief({"a": [2.0, 3.0], "b": [1.0, 2.0]})
    np.testing.assert_allclose(belief.mean, np.log([2.0, 1.0]))
    np.testing.assert_allclose(belief.spread, np.log([3.0, 2.0]))


def test_a_period_holds_its_first_and_its_last_year():
    years = np.array([1988, 1989, 1993, 1994, 1999])
    assert period_of(years, [(1989, 1993), (1994, 1998)]).tolist() == [0, 1, 1, 2, 0]


def test_scores_are_by_part_and_by_split():
    miss = np.array([3.0, 4.0, 0.0, 2.0])
    parts = {"all": np.ones(4, bool), "odd": np.array([True, False, True, False])}
    found = score({"m": miss}, parts, np.array([1, 1, 2, 2]))
    assert found["odd.cells"] == 2
    assert found["m.all.rmse"] == pytest.approx(np.sqrt(29 / 4))
    assert found["m.all.rmse_split_1"] == pytest.approx(np.sqrt(12.5))
    assert found["m.odd.rmse_split_2"] == 0


def test_a_split_without_a_reading_is_an_error():
    parts = {"first": np.array([True, False])}
    with pytest.raises(ValueError, match="split 2"):
        score({"m": np.zeros(2)}, parts, np.array([1, 2]))


def test_a_gain_smaller_than_its_spread_is_no_win(capsys):
    case = {"id": "x", "method": "m", "rival": "r", "part": "all", "expect": "pass"}
    config = {"verdicts": [case], "margin_spreads": 1.0}
    splits, every = np.array([1, 2]), {"all": np.ones(2, bool)}
    rival = np.array([2.0, 2.0])
    uneven = score({"m": np.array([0.1, 2.2]), "r": rival}, every, splits)
    found = judge(uneven, config, 2)
    assert found["verdict.x.skill"] > 0
    assert found["verdict.x.passed"] == 0
    even = score({"m": np.array([1.0, 1.1]), "r": rival}, every, splits)
    assert judge(even, config, 2)["verdict.x.passed"] == 1
    assert "expected pass" in capsys.readouterr().out


def test_a_bench_is_written_where_the_browser_reads_it(tmp_path):
    write_bench(tmp_path, "b", {"m.all.rmse": 1.0}, [{"name": "é"}])
    scores = tmp_path / "results/metrics/browser/b.json"
    assert json.loads(scores.read_text()) == {"m.all.rmse": 1.0}
    curves = tmp_path / "docs/apps/browser/data/b/curves.json"
    assert json.loads(curves.read_text(encoding="utf-8")) == [{"name": "é"}]
