"""What the epidemic and the drug share beside the package: how a guess is scored."""

import json
from pathlib import Path

import numpy as np

from geobench.core.record import write_metrics
from geobench.scores.rules import beyond_spread
from geobench.tutorials.runs import rms


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def as_belief(wide):
    """Means and factors of positive numbers, as a belief about their logarithms."""
    table = np.log([wide[name] for name in wide])
    return table[:, 0], table[:, 1]


def score(misses, parts, splits):
    """The root mean square of every method's misses, by part and by held-out split.

    `misses` maps a method to one miss for each reading, `parts` maps a name to the
    readings in it, and `splits` says which held-out split each reading is from, from 1.
    """
    metrics = {f"{part}.cells": float(inside.sum()) for part, inside in parts.items()}
    for method, miss in misses.items():
        for part, inside in parts.items():
            metrics[f"{method}.{part}.rmse"] = rms(miss[inside])
            for split in np.unique(splits):
                here = inside & (splits == split)
                metrics[f"{method}.{part}.rmse_split_{split}"] = rms(miss[here])
    return metrics


def judge(metrics, config, count):
    """Whether each method beats its rival by more than its gain varies between splits."""
    found = {}
    for case in config["verdicts"]:
        of = lambda method, end="": metrics[f"{method}.{case['part']}.rmse{end}"] ** 2
        gains = [1 - of(case["method"], f"_split_{k}") / of(case["rival"], f"_split_{k}") for k in range(1, count + 1)]
        skill = 1 - of(case["method"]) / of(case["rival"])
        # the rule of `held_out_years.wins`, which needs the knowledge base to import
        passed = skill > 0 and beyond_spread(gains, config["margin_spreads"])
        found |= {f"verdict.{case['id']}.skill": skill, f"verdict.{case['id']}.gain": float(np.mean(gains)), f"verdict.{case['id']}.gain_spread": float(np.std(gains, ddof=1)), f"verdict.{case['id']}.passed": float(passed)}
        print(f"{case['id']:<16} skill {skill:+.2f}, gain {np.mean(gains):+.2f} ± {np.std(gains, ddof=1):.2f}: {'pass' if passed else 'fail'}, expected {case['expect']}")
    return found


def write(bench, metrics, curves):
    """The scores of a bench, committed, and what its plots draw, on Azure."""
    write_metrics(ROOT / "results" / "metrics" / "browser" / f"{bench}.json", metrics)
    folder = ROOT / "docs" / "apps" / "browser" / "data" / bench
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "curves.json").write_text(json.dumps(curves, ensure_ascii=False, allow_nan=False), encoding="utf-8")
