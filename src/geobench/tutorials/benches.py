"""How a report puts methods to a bench of the browser: scores by part and by held-out
split, which gains count as a win, and the two files the bench's page reads."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geobench.core.record import write_metrics
from geobench.scores.rules import beyond_spread
from geobench.tutorials.balances import Belief
from geobench.tutorials.runs import rms


def as_belief(wide: Mapping[str, Sequence[float]]) -> Belief:
    """Means and factors of positive numbers, as a belief about their logarithms.

    Examples:
        >>> as_belief({"growth": [1.0, np.e]}).spread.tolist()
        [1.0]
    """
    table = np.log([wide[name] for name in wide])
    return Belief(table[:, 0], table[:, 1])


def period_of(years: np.ndarray, periods: Sequence[Sequence[int]]) -> np.ndarray:
    """The held-out period each year is in, counted from 1, and 0 for none.

    Args:
        years: One year for each reading.
        periods: The first and the last year of each period, which don't overlap.

    Examples:
        >>> years = np.array([1990, 1995, 2001])
        >>> period_of(years, [(1989, 1993), (1994, 1998)]).tolist()
        [1, 2, 0]
    """
    years = np.asarray(years)
    found = np.zeros(years.shape, int)
    for k, (first, last) in enumerate(periods, 1):
        found[(years >= first) & (years <= last)] = k
    return found


def score(
    misses: Mapping[str, np.ndarray],
    parts: Mapping[str, np.ndarray],
    splits: np.ndarray,
) -> dict[str, float]:
    """The root mean square of every method's misses, by part and by held-out split.

    Args:
        misses: For each method, one miss for each reading.
        parts: For each part, whether a reading is in it.
        splits: The held-out split each reading is from, counted from 1.

    Returns:
        ``<part>.cells``, ``<method>.<part>.rmse`` and
        ``<method>.<part>.rmse_split_<k>``.

    Raises:
        ValueError: If a part has no reading in one of the splits.

    Examples:
        >>> every = np.array([True, True])
        >>> found = score({"line": np.array([3.0, -4.0])}, {"all": every}, [1, 2])
        >>> found["all.cells"], found["line.all.rmse_split_2"]
        (2.0, 4.0)
    """
    metrics = {f"{part}.cells": float(inside.sum()) for part, inside in parts.items()}
    for part, inside in parts.items():
        for split in np.unique(splits):
            if not (inside & (np.asarray(splits) == split)).any():
                raise ValueError(f"split {split} has no reading in the part {part}")
    for method, miss in misses.items():
        for part, inside in parts.items():
            metrics[f"{method}.{part}.rmse"] = rms(miss[inside])
            for split in np.unique(splits):
                here = inside & (np.asarray(splits) == split)
                metrics[f"{method}.{part}.rmse_split_{split}"] = rms(miss[here])
    return metrics


def judge(
    metrics: Mapping[str, float], config: Mapping[str, Any], count: int
) -> dict[str, float]:
    """Whether each method beats its rival by more than its gain varies between splits.

    The gain is 1 − MSE / MSE of the rival, and `beyond_spread` is the rule.

    Args:
        metrics: What `score` returns.
        config: ``verdicts``, each with an ``id``, a ``method``, a ``rival``, a ``part``
            and what was ``expect``-ed, and ``margin_spreads``.
        count: How many splits there are.

    Examples:
        >>> errors = {"a.all.rmse": 1.0, "b.all.rmse": 2.0}
        >>> for k in (1, 2):
        ...     errors |= {f"a.all.rmse_split_{k}": 1.0, f"b.all.rmse_split_{k}": 2.0}
        >>> case = dict(id="main", method="a", rival="b", part="all", expect="pass")
        >>> found = judge(errors, dict(verdicts=[case], margin_spreads=1.0), 2)
        main             skill +0.75, gain +0.75 ± 0.00: pass, expected pass
        >>> found["verdict.main.passed"]
        1.0
    """
    found = {}
    for case in config["verdicts"]:

        def error(method: str, end: str = "", part: str = case["part"]) -> float:
            return metrics[f"{method}.{part}.rmse{end}"] ** 2

        ends = [f"_split_{k}" for k in range(1, count + 1)]
        method, rival = case["method"], case["rival"]
        gains = [1 - error(method, end) / error(rival, end) for end in ends]
        skill = 1 - error(method) / error(rival)
        # the rule of `held_out_years.wins`, which needs the knowledge base to import
        passed = skill > 0 and beyond_spread(gains, config["margin_spreads"])
        gain, spread = float(np.mean(gains)), float(np.std(gains, ddof=1))
        found |= {
            f"verdict.{case['id']}.skill": skill,
            f"verdict.{case['id']}.gain": gain,
            f"verdict.{case['id']}.gain_spread": spread,
            f"verdict.{case['id']}.passed": float(passed),
        }
        print(
            f"{case['id']:<16} skill {skill:+.2f}, gain {gain:+.2f} ± {spread:.2f}: "
            f"{'pass' if passed else 'fail'}, expected {case['expect']}"
        )
    return found


def write_bench(
    root: Path, bench: str, metrics: Mapping[str, float], curves: Sequence[Any]
) -> None:
    """The scores of a bench, committed, and what its plots draw, kept by DVC.

    Args:
        root: The repository.
        bench: The bench's id.
        metrics: Its scores, for ``results/metrics/browser``.
        curves: What its plots draw, for ``docs/apps/browser/data``.
    """
    write_metrics(root / f"results/metrics/browser/{bench}.json", metrics)
    folder = root / f"docs/apps/browser/data/{bench}"
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(curves, ensure_ascii=False, allow_nan=False)
    (folder / "curves.json").write_text(text, encoding="utf-8")
