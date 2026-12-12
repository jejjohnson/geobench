"""The timing helpers, and that each strategy a cost batch times answers right."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from geobench.core import timing
from geobench.kb.backends.libraries.costs import LIBRARY_CASES, REQUIRES
from geobench.kb.backends.numpy.costs import CASES as NUMPY_CASES


CASES = {**NUMPY_CASES, **LIBRARY_CASES}


BATCHES = Path(__file__).resolve().parents[2] / "configs" / "costs"


def test_the_constant_is_the_median_ratio_and_the_spread_its_range():
    constant, spread = timing.constant_of([2.0, 8.0, 30.0], [1.0, 4.0, 10.0])
    # ratios 2, 2, 3
    assert (constant, spread) == (2.0, 1.5)


def test_a_form_must_be_positive_at_every_size():
    with pytest.raises(timing.TimingError):
        timing.constant_of([1.0], [0.0])
    with pytest.raises(timing.TimingError):
        timing.constant_of([1.0, 2.0], [1.0])


def test_best_seconds_needs_a_run():
    with pytest.raises(timing.TimingError):
        timing.best_seconds(lambda: None, repeats=0)


def test_peak_bytes_sees_an_array_the_call_makes():
    # 10⁵ float64 numbers: 800 000 bytes
    assert timing.peak_bytes(lambda: np.ones(100_000)) >= 800_000


def test_the_rate_is_positive():
    assert timing.arithmetic_rate(10_000, repeats=2) > 0.0


def test_timed_scores_are_flat_and_numbered():
    timed = timing.Timed("f", True, ({"n": 1.0}, {"n": 2.0}))
    assert timed.scores() == {"size0.n": 1.0, "size1.n": 2.0}
    assert timed.as_expected


@pytest.mark.parametrize(
    ("batch", "strategy"),
    [
        (path.stem, name)
        for path in sorted(BATCHES.glob("*.yaml"))
        for name in yaml.safe_load(path.read_text())["strategies"]
    ],
)
def test_every_timed_strategy_gives_the_right_answer(batch, strategy):
    # a library's strategy runs in the libraries environment, and skips elsewhere
    if strategy in REQUIRES:
        pytest.importorskip(REQUIRES[strategy])
    settings = yaml.safe_load((BATCHES / f"{batch}.yaml").read_text())
    case = CASES[strategy]
    inputs = case.inputs(
        settings["strategies"][strategy]["check"], np.random.default_rng(0)
    )
    assert case.check(inputs, case.run(**case.arguments(inputs)))


def test_a_wrong_answer_fails_its_check():
    case = CASES["sort_by_key"]
    inputs = case.inputs({"n": 50}, np.random.default_rng(0))
    # the identity order is not descending for random keys
    assert not case.check(inputs, np.arange(50))


def _cost_packages_script():
    script = Path(__file__).resolve().parents[2] / "scripts" / "cost_packages.py"
    spec = importlib.util.spec_from_file_location("cost_packages", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_cost_packages_are_those_the_lock_holds(tmp_path):
    # the cost stages depend on configs/costs/packages.json, not on pixi.lock, so it
    # must say what the lock holds (the stage cost_packages writes it)
    script = _cost_packages_script()
    committed = json.loads((BATCHES / "packages.json").read_text())
    if committed["platform"] != script.lock_platform():
        pytest.skip(f"packages.json was written on {committed['platform']}")
    out = tmp_path / "packages.json"
    script.write(out=out)
    assert json.loads(out.read_text()) == committed


def test_a_package_built_from_this_checkout_is_left_out():
    script = _cost_packages_script()
    committed = json.loads((BATCHES / "packages.json").read_text())
    every = committed["default"] + committed["libraries"]
    assert not [source for source in every if source.startswith(script.LOCAL)]
    assert not [source for source in every if "geoknowledge" in source]
