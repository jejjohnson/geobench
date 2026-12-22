"""Write the tables of ``docs/kb/results.md`` from the bench's metrics files.

A table sits between ``<!-- table: <scenario> <kind> -->`` and ``<!-- end table -->``;
everything outside those markers is prose written by hand. ``--check`` fails when a
table differs from what the metrics files give (``tests/kb/test_results_page.py``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cyclopts
import yaml
from loguru import logger


REPOSITORY = Path(__file__).resolve().parent.parent
PAGE = REPOSITORY / "docs" / "kb" / "results.md"
METRICS = REPOSITORY / "results" / "metrics" / "kb"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
MARKED = re.compile(
    r"(<!-- table: (?P<scenario>\w+) (?P<kind>\w+) -->\n)"
    r"(?P<body>.*?)"
    r"(<!-- end table -->)",
    re.DOTALL,
)

app = cyclopts.App(help="Write the results page's tables from the metrics files.")


def _percent(value: float, sign: bool = False) -> str:
    text = f"{value:+.1%}" if sign else f"{value:.0%}"
    return text.replace("-", "−").replace("%", " %")


def _tests(name: str) -> str:
    kind, _, what = name.partition("/")
    return "the sentence" if kind == "sentence" else f"{kind} `{what}`"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _outcome(metrics: dict, variant: dict) -> list[str]:
    passed = metrics[f"{variant['id']}.passed"] == 1.0
    return ["pass" if passed else "fail", variant["expect"]]


def _splits_won(metrics: dict, variant: dict) -> str:
    prefix = f"{variant['id']}.skill_split_"
    skills = [value for name, value in metrics.items() if name.startswith(prefix)]
    return f"{sum(skill > 0.0 for skill in skills)} of {len(skills)}"


def table(scenario: str, kind: str) -> str:
    """One table of the page, from a scenario's file and its metrics."""
    entry = yaml.safe_load((SCENARIOS / f"{scenario}.yaml").read_text())
    metrics = json.loads((METRICS / f"{scenario}.json").read_text())
    variants = entry["variants"]
    if kind == "flux":
        rows = [
            [
                v["label"],
                _percent(metrics[f"{v['id']}.relative_error"], sign=True),
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = ["Variant", "Flux error", "Outcome", "Expected", "Tests"]
        return _table(header, rows)
    if kind == "map":
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.skill']:.2f}",
                f"{metrics[f'{v["id"]}.calibration']:.2f}",
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = ["Variant", "Skill", "Calibration", "Outcome", "Expected", "Tests"]
        return _table(header, rows)
    if kind == "detection":
        rows = []
        for v in variants:
            scenes = int(metrics[f"{v['id']}.scenes"])
            said_yes = round(metrics[f"{v['id']}.yes_rate"] * scenes)
            rows.append(
                [
                    v["label"],
                    f"{said_yes} of {scenes}",
                    *_outcome(metrics, v),
                    _tests(v["tests"]),
                ]
            )
        header = ["Variant", "Scenes saying yes", "Outcome", "Expected", "Tests"]
        return _table(header, rows)
    if kind == "curve":
        measure = entry["measure"]
        rates = [float(rate) for rate in measure["source_rates_kg_per_h"]]
        rows = []
        for strategy in measure["strategies"]:
            prefix = f"measure.{strategy}.detection_rate."
            shares = [_percent(metrics[f"{prefix}{rate:g}"]) for rate in rates]
            rows.append([f"`{strategy}`, scenes detected", *shares])
        header = ["Source rate (kg h⁻¹)", *[f"{rate:g}" for rate in rates]]
        return _table(header, rows)
    if kind == "fit":
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.curve_error']:.2f}",
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = ["Variant", "Largest gap to the curve", "Outcome", "Expected", "Tests"]
        return _table(header, rows)
    if kind == "fits":
        rows = []
        for strategy in entry["measure"]["strategies"]:
            prefix = f"measure.{strategy}.curve_error"
            rows.append(
                [
                    f"`{strategy}`",
                    f"{metrics[prefix + '.min']:.2f}",
                    f"{metrics[prefix + '.mean']:.2f}",
                    f"{metrics[prefix + '.max']:.2f}",
                ]
            )
        header = ["Strategy", "Smallest gap", "Mean gap", "Largest gap"]
        return _table(header, rows)
    if kind == "comparison":
        rows = [
            [
                v["label"],
                _percent(metrics[f"{v['id']}.better_rate"]),
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = ["Variant", "Studies saying better", "Outcome", "Expected", "Tests"]
        return _table(header, rows)
    if kind == "tests":
        rows = [
            [
                f"`{strategy}`",
                _percent(metrics[f"measure.{strategy}.power"]),
                _percent(metrics[f"measure.{strategy}.false_rate"]),
            ]
            for strategy in entry["measure"]["strategies"]
        ]
        header = ["Strategy", "Says better when it is", "Says better when equal"]
        return _table(header, rows)
    if kind == "interval":
        rows = [
            [
                v["label"],
                _percent(metrics[f"{v['id']}.coverage"]),
                _percent(metrics[f"{v['id']}.median_error"], sign=True),
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Years held",
            "Median error",
            "Outcome",
            "Expected",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "attribution":
        rows = [
            [
                v["label"],
                _percent(metrics[f"{v['id']}.coverage"]),
                f"{metrics[f'{v["id"]}.median_log_error']:+.2f}",
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Records held",
            "Median log error",
            "Outcome",
            "Expected",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "currents":
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.skill']:.2f}",
                f"{metrics[f'{v["id"]}.calibration']:.2f}",
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = ["Variant", "Skill", "Calibration", "Outcome", "Expected", "Tests"]
        return _table(header, rows)
    if kind in ("skills", "ratios"):
        measure = entry["measure"]
        quantity = "skill" if kind == "skills" else "ratio"
        labels = {v["id"]: v["label"] for v in variants}
        rows = [
            [
                f"`{strategy}`",
                *[
                    f"{metrics[f'measure.{strategy}.{quantity}.{name}']:.2f}"
                    for name in measure["variants"]
                ],
            ]
            for strategy in measure["strategies"]
        ]
        header = ["Strategy", *[labels[name] for name in measure["variants"]]]
        return _table(header, rows)
    if kind == "gaps":
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.true_error']:.2f}",
                f"{metrics[f'{v["id"]}.estimated_error']:.2f}",
                f"{metrics[f'{v["id"]}.ratio']:.2f}",
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Error under clouds (K)",
            "Estimated (K)",
            "Ratio",
            "Outcome",
            "Expected",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "series":
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.error']:.2f}",
                f"{metrics[f'{v["id"]}.baseline_error']:.2f}",
                f"{metrics[f'{v["id"]}.skill']:+.3f}",
                _percent(metrics[f"{v['id']}.coverage"]),
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Error (Sv)",
            "Straight line (Sv)",
            "Skill over the line",
            "Days held by the 90 % interval",
            "Outcome",
            "Expected",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "forecast":
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.skill']:+.2f}",
                f"{metrics[f'{v["id"]}.long_run_skill']:+.2f}",
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Skill, one year",
            "Skill, long record",
            "Outcome",
            "Expected",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "station":
        # a prediction made before the first run, where the record showed otherwise
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.error']:.3f}",
                f"{metrics[f'{v["id"]}.baseline_error']:.3f}",
                f"{metrics[f'{v["id"]}.skill']:+.3f}",
                _splits_won(metrics, v),
                _outcome(metrics, v)[0],
                v.get("predicted", v["expect"]),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Score",
            "Baseline",
            "Skill",
            "Decades won",
            "Outcome",
            "Predicted",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "seasons":
        parts = ["", *[f"_{season}" for season in entry["seasons"]]]
        rows = [
            [
                v["label"],
                *[_percent(metrics[f"{v['id']}.coverage{part}"]) for part in parts],
            ]
            for v in variants
            if "each_season" not in v
        ]
        header = ["Variant", "All days", *[s.capitalize() for s in entry["seasons"]]]
        return _table(header, rows)
    if kind == "counts":
        rows = [
            [
                v["label"],
                _percent(metrics[f"{v['id']}.fitted_chance"]),
                _percent(metrics[f"{v['id']}.mean_chance"]),
            ]
            for v in variants
        ]
        first = variants[0]["id"]
        rows.append(
            [
                "every hot day its own event",
                _percent(metrics[f"{first}.fitted_chance_every_day"]),
                _percent(metrics[f"{first}.mean_chance_every_day"]),
            ]
        )
        rows.append(
            [
                "what happened",
                _percent(metrics[f"{first}.fitted_share_reached"]),
                _percent(metrics[f"{first}.share_reached"]),
            ]
        )
        return _table(["Count", "Years fitted", "Years held out"], rows)
    raise ValueError(f"unknown table kind {kind!r}")


@app.default
def write(check: bool = False) -> None:
    """Write every marked table of the page, or with ``--check`` only compare.

    Args:
        check: Fail, and change nothing, when a table is not what the files give.
    """
    page = PAGE.read_text()
    tables = list(MARKED.finditer(page))

    def replace(match: re.Match[str]) -> str:
        body = table(match["scenario"], match["kind"])
        return match.group(1) + body + match.group(5)

    written = MARKED.sub(replace, page)
    if check:
        if written != page:
            logger.error(
                f"{PAGE.relative_to(REPOSITORY)} is stale: run pixi run results-tables"
            )
            sys.exit(1)
        logger.info(f"{len(tables)} tables current")
        return
    PAGE.write_text(written)
    logger.info(f"wrote {len(tables)} tables of {PAGE.relative_to(REPOSITORY)}")


if __name__ == "__main__":
    app()
