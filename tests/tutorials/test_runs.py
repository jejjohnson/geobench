"""Jobs side by side, timings, and what a chain or an error is worth."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from geobench.tutorials.runs import effective_draws, median_seconds, rms, run_jobs


def square(number: int, name: str) -> dict[str, Any]:
    return {"name": name, "square": number**2, "all": [number]}


def test_rms_of_any_shape() -> None:
    assert rms(np.array([[1.0, 7.0], [5.0, 5.0]])) == 5.0


def test_effective_draws_of_a_slow_chain() -> None:
    # xₜ = a xₜ₋₁ + e has n (1 − a) / (1 + a) independent draws: 5,263 here. The
    # estimate of the sum of correlations spreads by about 5 % at this length.
    rng, slow, count = np.random.default_rng(0), 0.9, 100_000
    chain = rng.normal(size=count)
    for step in range(1, count):
        chain[step] += slow * chain[step - 1]
    assert effective_draws(chain) == pytest.approx(count / 19, rel=0.2)


def test_median_seconds_counts_its_runs() -> None:
    calls: list[int] = []
    median_seconds(lambda: calls.append(1), fewest=2, at_least=0.0)
    assert len(calls) == 1 + 2
    calls.clear()
    median_seconds(lambda: calls.append(1), at_least=60.0, most=5)
    assert len(calls) == 1 + 5


def test_run_jobs_keeps_the_order(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # run_jobs sets these for its processes; monkeypatch puts back what was there
    monkeypatch.setenv("XLA_FLAGS", "")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    results = run_jobs(square, [(3, "a"), (2, "b")], cores=2, tasks_per_process=1)
    assert results == [square(3, "a"), square(2, "b")]
    assert capfd.readouterr().out.splitlines()[0] == "{'name': 'a', 'square': 9}"
