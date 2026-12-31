"""Write the tables of ``docs/kb/results.md`` from the bench's metrics files.

A table sits between ``<!-- table: <scenario> <kind> -->`` and ``<!-- end table -->``;
everything outside those markers is prose written by hand. ``--check`` fails when a
table differs from what the metrics files give (``tests/kb/test_results_page.py``).
"""

from __future__ import annotations

import itertools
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
DIAGNOSTICS = REPOSITORY / "results" / "metrics" / "diagnostics"
SCENARIOS = REPOSITORY / "configs" / "scenarios"
SCORES = REPOSITORY / "configs" / "scores"
MARKED = re.compile(
    r"(<!-- table: (?P<scenario>\w+) (?P<kind>\w+) -->\n)"
    r"(?P<body>.*?)"
    r"(<!-- end table -->)",
    re.DOTALL,
)

app = cyclopts.App(help="Write the results page's tables from the metrics files.")


def _percent(value: float, sign: bool = False, digits: int = 0) -> str:
    text = f"{value:+.1%}" if sign else f"{value:.{digits}%}"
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


# The kinds whose variants name rival strategies: the scores each shows, and how.
RIVAL_SCORES = {
    "features": {"largest_error": "small"},
    "runs": {"relative_error": "small", "updates": "count"},
    "smoothers": {"mean_gap": "decimal", "variance_gap": "decimal"},
    "paths": {"coverage": "percent"},
}
SCORE_WORDS = {
    "largest_error": "Largest error",
    "relative_error": "Error at the end",
    "updates": "Corrections of the whole run",
    "mean_gap": "Gap of the estimate (standard deviations)",
    "variance_gap": "Gap of its variance (share)",
    "coverage": "Days held",
}


def _score(value: float, shown: str, cut: float = float("inf")) -> str:
    if shown == "percent":
        return _percent(value)
    if shown == "count":
        return f"{value:.0f}" if value else "stepped"
    if shown == "decimal":
        return "ran away" if value >= cut else f"{value:.3f}"
    # a number that spans decades: 6.3 × 10⁻⁶
    digits, _, power = f"{value:.1e}".partition("e")
    raised = str(int(power)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{digits} × 10{raised}"


def _splits_won(metrics: dict, variant: dict) -> str:
    prefix = f"{variant['id']}.skill_split_"
    skills = [value for name, value in metrics.items() if name.startswith(prefix)]
    return f"{sum(skill > 0.0 for skill in skills)} of {len(skills)}"


def _is_of(name: str, variant: dict) -> bool:
    return name.startswith(f"{variant['id']}.")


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
    if kind in RIVAL_SCORES:
        # what the scenario says stands for an estimate that ran away
        cut = entry["expected"].get("largest_gap", float("inf"))
        rows = [
            [
                v["label"],
                *[
                    _score(metrics[f"{v['id']}.{score}"], shown, cut)
                    for score, shown in RIVAL_SCORES[kind].items()
                ],
                *_outcome(metrics, v),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = ["Variant", *[SCORE_WORDS[score] for score in RIVAL_SCORES[kind]]]
        return _table([*header, "Outcome", "Expected", "Tests"], rows)
    if kind == "feature_errors":
        measure = entry["measure"]
        labels = {v["id"]: v["label"] for v in variants}
        rows = [
            [
                f"`{strategy}`",
                *[
                    _score(metrics[f"measure.{strategy}.largest_error.{name}"], "small")
                    for name in measure["variants"]
                ],
            ]
            for strategy in measure["strategies"]
        ]
        # a variant's label may name the rule it runs; the column holds them all
        header = ["Strategy"]
        for name in measure["variants"]:
            header.append(measure["labels"].get(name, labels[name]))
        return _table(header, rows)
    if kind == "draws":
        measure = entry["measure"]
        rows = []
        for strategy in measure["strategies"]:
            for days in measure["days"]:
                numbers = [
                    metrics[f"measure.{strategy}.{name}.{days}_days"]
                    for name in (
                        "draws_per_thousand_passes",
                        "worst_day_draws",
                        "steps_per_draw",
                    )
                ]
                shown = [f"{numbers[0]:.1f}", f"{numbers[1]:.2f}", f"{numbers[2]:.0f}"]
                rows.append([f"`{strategy}`", str(days), *shown])
        header = [
            "Strategy",
            "Days",
            "Draws per 1000 passes, median day",
            "Worst day",
            "Steps for one draw, median day",
        ]
        return _table(header, rows)
    if kind in ("station", "network"):
        # a prediction made before the first run, where the record showed otherwise
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.error']:.3f}",
                f"{metrics[f'{v["id"]}.baseline_error']:.3f}",
                f"{metrics[f'{v["id"]}.skill']:+.3f}",
                _splits_won(metrics, v),
                _outcome(metrics, v)[0],
                "added later"
                if v.get("added_later")
                else v.get("predicted", v["expect"]),
                _tests(v["tests"]),
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Score",
            "Baseline",
            "Skill",
            "Decades won" if kind == "station" else "Parts won",
            "Outcome",
            "Predicted",
            "Tests",
        ]
        return _table(header, rows)
    if kind == "degrees":
        # the same scores as a root mean square, and the slope the front keeps
        header = ["Variant", "Error (°C)", "The rival's (°C)"]
        slopes = f"{variants[0]['id']}.front_kept" in metrics
        if slopes:
            header += ["Slope kept along the front", "The rival's"]
        rows = []
        for v in variants:
            names = ["rmse", "baseline_rmse"]
            row = [v["label"], *(f"{metrics[f'{v["id"]}.{n}']:.2f}" for n in names)]
            for name in ("front_kept", "baseline_front_kept") if slopes else ():
                kept = metrics.get(f"{v['id']}.{name}")
                row.append("" if kept is None else _percent(kept))
            rows.append(row)
        return _table(header, rows)
    if kind == "buoys":
        # the errors in the units of a current, and how the two currents go together
        header = [
            "Variant",
            "Cases",
            "Buoys",
            "Typical error (m/s)",
            "The mean current's",
            "Correlation",
            "Buoy per unit of height's current",
        ]
        rows = [
            [
                v["label"],
                *(f"{metrics[f'{v["id"]}.{n}']:,.0f}" for n in ("cases", "buoys")),
                *(
                    f"{metrics[f'{v["id"]}.{n}']:.2f}"
                    for n in (
                        "rmse",
                        "baseline_rmse",
                        "correlation",
                        "buoy_over_height",
                    )
                ),
            ]
            for v in variants
        ]
        return _table(header, rows)
    if kind == "holes":
        header = [
            "Variant",
            "Typical error (cm)",
            "The rival's (cm)",
            "Spread of the hidden height (cm)",
            "Patterns, typically",
        ]
        rows = [
            [
                v["label"],
                *(
                    f"{100.0 * metrics[f'{v["id"]}.{n}']:.1f}"
                    for n in ("rmse", "baseline_rmse", "spread_in_the_holes")
                ),
                f"{metrics[f'{v["id"]}.patterns']:g}",
            ]
            for v in variants
        ]
        return _table(header, rows)
    if kind == "noises":
        # the noise each box was given, and what the filter says of its own error
        header = [
            "Variant",
            "Error (cm)",
            "The rival's (cm)",
            "Error the filter reports (cm)",
            "Noise of a box, least to most (cm)",
            "Off the full maps' noise by a factor",
            "The rival's",
        ]
        rows = []
        for v in variants:
            of = {n.split(".")[1]: x for n, x in metrics.items() if _is_of(n, v)}
            rows.append(
                [
                    v["label"],
                    *(
                        f"{of[n]:.1f}"
                        for n in ("rmse", "baseline_rmse", "reported_rmse")
                    ),
                    f"{of['smallest_noise']:.0f} to {of['largest_noise']:.0f}",
                    *(
                        f"{of[n]:.2f}"
                        for n in ("noise_off_by", "baseline_noise_off_by")
                    ),
                ]
            )
        return _table(header, rows)
    if kind == "visits":
        # where the filter went, and what its misfits there would make one believe
        header = [
            "Variant",
            "Error (cm)",
            "The rival's (cm)",
            "Forecast error where it looked (cm)",
            "Over the whole section (cm)",
            "Visits to its ten favourite boxes",
            "Boxes never visited, of 20",
        ]
        rows = []
        for v in variants:
            of = {n.split(".")[1]: x for n, x in metrics.items() if _is_of(n, v)}
            errors = (
                "rmse",
                "baseline_rmse",
                "misfit_where_it_looked",
                "misfit_everywhere",
            )
            rows.append(
                [
                    v["label"],
                    *(f"{of[n]:.1f}" for n in errors),
                    _percent(of["share_to_the_busy_half"]),
                    f"{of['boxes_never_visited']:.0f}",
                ]
            )
        return _table(header, rows)
    if kind == "learn_and_choose":
        # the four filters that learn, choose, do both or neither, from the variants
        # that hold them
        even, chosen = (
            "against_a_rota_that_spreads_out",
            "against_choosing_with_one_size",
        )
        header = ["Error (cm)", "On the round that spreads out", "Choosing its visits"]
        cells = [
            (
                "one_size_against_a_rota_that_spreads_out.baseline_rmse",
                f"{chosen}.baseline_rmse",
            ),
            (f"{even}.baseline_rmse", f"{chosen}.rmse"),
        ]
        names = ("One size of noise for every box", "The noise of each box learned")
        rows = [
            [name, *(f"{metrics[cell]:.1f}" for cell in row)]
            for name, row in zip(names, cells, strict=True)
        ]
        return _table(header, rows)
    if kind == "warming":
        # what each fit says of the warming and of El Niño, and what its interval holds
        header = [
            "Variant",
            "Error (°C)",
            "The rival's (°C)",
            "Warming per decade (°C)",
            "Per degree of Niño 3.4 (°C)",
            "Interval held",
            "In the worst period",
        ]
        rows = [
            [
                v["label"],
                *(
                    f"{metrics[f'{v["id"]}.{n}']:.3f}"
                    for n in (
                        "rmse",
                        "baseline_rmse",
                        "warming_per_decade",
                        "warming_per_nino_degree",
                    )
                ),
                *(
                    _percent(metrics[f"{v['id']}.{n}"])
                    for n in ("coverage", "least_coverage")
                ),
            ]
            for v in variants
        ]
        return _table(header, rows)
    if kind == "groups":
        # how far the groups agree with the authors' sources, on pairs and one by one
        header = [
            "Variant",
            "Agreement",
            "The rival's",
            "Sources found whole",
            "By the rival",
            "Radius (m)",
        ]
        rows = []
        for v in variants:
            low, high = (
                metrics[f"{v['id']}.{n}"] for n in ("radius_min", "radius_max")
            )
            rows.append(
                [
                    v["label"],
                    f"{metrics[f'{v["id"]}.agreement']:.2f}",
                    f"{metrics[f'{v["id"]}.rival_agreement']:.2f}",
                    _percent(metrics[f"{v['id']}.sources_whole"]),
                    _percent(metrics[f"{v['id']}.rival_sources_whole"]),
                    f"{low:.0f}" if low == high else f"{low:.0f} to {high:.0f}",
                ]
            )
        return _table(header, rows)
    if kind == "waits":
        # what was seen after each wait, and the chance each method gave it
        edges = entry["wait_edges_h"]
        names = [
            f"up to {edges[0]:g} h",
            *(f"{a:g} to {b:g} h" for a, b in itertools.pairwise(edges)),
            f"over {edges[-1]:g} h",
        ]
        others = {"rival", "grouped_within_m", "cut_along", "waits_from_h"}
        shown = [v for v in variants if not others & set(v)]
        first = variants[0]["id"]
        header = ["Wait", "Looks", "Seen again", *(v["label"] for v in shown)]
        rows = [
            [
                name,
                f"{metrics[f'{first}.wait_{g}_looks']:.0f}",
                _percent(metrics[f"{first}.wait_{g}_seen"]),
                *(_percent(metrics[f"{v['id']}.wait_{g}_chance"]) for v in shown),
            ]
            for g, name in enumerate(names, start=1)
        ]
        return _table(header, rows)
    if kind == "switching":
        # the three numbers of each on-off source, over the parts held out
        header = ["Variant", "Seen while on", "Share of the time on", "Memory (h)"]
        rows = []
        for v in variants:
            if f"{v['id']}.memory_h_min" not in metrics or {"rival", "cut_along"} & set(
                v
            ):
                continue
            row = [v["label"]]
            for name in ("seen_while_on", "share_on", "memory_h"):
                ends = [metrics[f"{v['id']}.{name}_{end}"] for end in ("min", "max")]
                hours = name == "memory_h"
                shown = [
                    f"{float(f'{end:.2g}'):g}" if hours else _percent(end)
                    for end in ends
                ]
                row.append(" to ".join(dict.fromkeys(shown)))
            rows.append(row)
        return _table(header, rows)
    if kind == "alarms":
        # what each rule caught, what it flagged wrongly, and the settings it was given
        header = ["Variant", "Rises"]
        names = ("Caught", "False alarms", "After the start (h)", "Setting")
        header += [f"{name}, {who}" for who in ("method", "rival") for name in names]
        rows = []
        for v in variants:
            name = v["id"]
            row = [v["label"], f"{metrics[f'{name}.rises']:.0f}"]
            for who, setting in (("", "limit"), ("rival_", "rival")):
                caught = metrics[f"{name}.{who}caught"]
                ends = (metrics[f"{name}.{setting}_{end}"] for end in ("min", "max"))
                # a rival that never raises an alarm has nothing to set
                silent = v.get("rival") == "silence" and who
                row += [
                    f"{caught:.0f}",
                    f"{metrics[f'{name}.{who}false_alarms']:.0f}",
                    f"{metrics[f'{name}.{who}delay_h']:.1f}" if caught else "",
                    ""
                    if silent
                    else " to ".join(dict.fromkeys(f"{end:.3g}" for end in ends)),
                ]
            rows.append(row)
        return _table(header, rows)
    if kind == "sizes":
        # what each fit says of the largest leaks, and whether it was a maximum at all
        header = [
            "Variant",
            "Leaks fitted",
            "Leaks judged",
            "Shape",
            f"Expected above {entry['very_large_kg_per_h']:,} kg/h",
            "By the rival",
            "Found",
            "Fits with no maximum",
            "Of the rival's",
            "Fits that rule a leak out",
        ]
        shares = (
            "share_very_large",
            "rival_share_very_large",
            "found_very_large",
            "no_maximum",
            "rival_no_maximum",
            "rules_a_leak_out",
        )
        rows = [
            [
                v["label"],
                f"{metrics[f'{v["id"]}.leaks_fitted']:.0f}",
                f"{metrics[f'{v["id"]}.leaks_held_out']:.0f}",
                f"{metrics[f'{v["id"]}.shape']:.2f}",
                *(_percent(metrics[f"{v['id']}.{n}"]) for n in shares),
            ]
            for v in variants
        ]
        return _table(header, rows)
    if kind == "days_ahead":
        # the errors in the units of the readings, the weight, and what it costs in days
        header = [
            "Variant",
            "Typical error (Sv)",
            "The rival's",
            "Weight on the newest",
            "Season late by (days)",
            "First day ahead won",
            "Days ahead won",
            "Lost",
        ]
        rows = []
        for v in variants:
            low, high = (metrics[f"{v['id']}.{n}"] for n in ("alpha_min", "alpha_max"))
            won = metrics[f"{v['id']}.first_lead_won_d"]
            leads = v.get("leads_d", entry["leads_d"])
            rows.append(
                [
                    v["label"],
                    f"{metrics[f'{v["id"]}.rmse']:.2f}",
                    f"{metrics[f'{v["id"]}.baseline_rmse']:.2f}",
                    f"{low:g}" if low == high else f"{low:g} to {high:g}",
                    f"{abs(metrics[f'{v["id"]}.days_late']):.0f}",
                    f"{won:.0f}" if won else "none",
                    f"{metrics[f'{v["id"]}.leads_won']:.0f} of {len(leads)}",
                    f"{metrics[f'{v["id"]}.leads_lost']:.0f}",
                ]
            )
        return _table(header, rows)
    if kind in ("levels", "salinity"):
        # the same scores as a root mean square, and what else the test looks at
        if kind == "levels":
            header = ["Variant", "Error (°C)", "The rival's (°C)"]
            shares = {"overshoot_share": "Readings put outside their two neighbours"}
        else:
            header = ["Variant", "Error", "The rival's"]
            shares = {
                "draws_won": "Draws won",
                "coverage": "Interval held",
                "baseline_coverage": "The rival's interval held",
            }
        rows = [
            [
                v["label"],
                *(
                    f"{metrics[f'{v["id"]}.{n}']:.3f}"
                    for n in ("rmse", "baseline_rmse")
                ),
                *(_percent(metrics[f"{v['id']}.{n}"], digits=1) for n in shares),
            ]
            for v in variants
        ]
        return _table([*header, *shares.values()], rows)
    if kind == "claims":
        first = f"{variants[0]['id']}."
        truth = metrics[first + "truth"]
        claims = [("random stations", metrics[first + "random_claim"])]
        claims += [(v["label"], metrics[f"{v['id']}.claim"]) for v in variants]
        rows = [
            [label, f"{claim:.2f}", f"{truth:.2f}", _percent(claim / truth - 1.0, True)]
            for label, claim in claims
        ]
        header = ["Held out", "Error claimed (°C)", "Error made (°C)", "Difference"]
        return _table(header, rows)
    if kind == "coverage":
        rows = [
            [
                v["label"],
                _percent(metrics[f"{v['id']}.coverage"]),
                _percent(metrics[f"{v['id']}.baseline_coverage"]),
                f"{metrics[f'{v["id"]}.log_deviation']:.2f}",
            ]
            for v in variants
        ]
        header = [
            "Variant",
            "Interval held",
            "The baseline's held",
            "Standard deviation of the logarithm",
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


def _diagnostics_table(scenario: str) -> str:
    # each diagnostic of the method, with the rival's after "against"
    metrics = json.loads((DIAGNOSTICS / f"{scenario}.json").read_text())
    scored = yaml.safe_load((SCORES / f"{scenario}.yaml").read_text())["variants"]
    entry = yaml.safe_load((SCENARIOS / f"{scenario}.yaml").read_text())
    labels = {v["id"]: v["label"] for v in entry["variants"]}
    first = f"{scored[0]}."
    bands = [
        key.removeprefix(first)
        for key in metrics
        if key.startswith(f"{first}error_") and "_split_" not in key
    ]

    def both(variant: str, name: str, digits: int) -> str:
        method = metrics[f"{variant}.{name}"]
        rival = metrics[f"{variant}.baseline_{name}"]
        return f"{method:.{digits}f} against {rival:.{digits}f}"

    header = ["Variant", "Front from its place (km)", "Sharpness (1 is right)"]
    for band in bands:
        words = band.removeprefix("error_").replace("_", " ")
        header.append(f"Error {words} (°C)")
    rows = [
        [
            labels[variant],
            both(variant, "front_displacement", 0),
            both(variant, "sharpness_ratio", 2),
            *(both(variant, band, 2) for band in bands),
        ]
        for variant in scored
    ]
    return _table(header, rows)


def _rules_table(comparison: str) -> str:
    # what each rule for a verdict did on the made-up fronts and on the real record
    metrics = json.loads((DIAGNOSTICS / f"{comparison}.json").read_text())
    entry = yaml.safe_load((SCORES / f"{comparison}.yaml").read_text())
    scored = yaml.safe_load((SCORES / f"{entry['scenario']}.yaml").read_text())
    (later,) = entry["added_later"]["cases"]
    rows = []
    for name in entry["rules"]:
        passed = [metrics[f"real.{v}.{name}.passed"] for v in scored["variants"]]
        rows.append(
            [
                name.replace("_", " "),
                _percent(metrics[f"{name}.chance"]),
                _percent(metrics[f"{name}.right"]),
                _percent(metrics[f"{name}.wrong"]),
                _percent(metrics[f"{name}.wrong.{later}"]),
                f"{sum(passed):.0f} of {len(passed)}",
            ]
        )
    header = [
        "Rule",
        "Passes a copy by chance",
        "Passes the better answer",
        "Passes the worse one, in the worst case",
        "Passes the blur over the moved front (added later)",
        "Real variants passed",
    ]
    return _table(header, rows)


# The tables read from results/metrics/diagnostics, and what each is of.
DIAGNOSTIC_TABLES = {"diagnostics": _diagnostics_table, "rules": _rules_table}


@app.default
def write(check: bool = False) -> None:
    """Write every marked table of the page, or with ``--check`` only compare.

    Args:
        check: Fail, and change nothing, when a table is not what the files give.
    """
    page = PAGE.read_text()
    tables = list(MARKED.finditer(page))

    def replace(match: re.Match[str]) -> str:
        written = DIAGNOSTIC_TABLES.get(match["kind"])
        name = match["scenario"]
        body = written(name) if written else table(name, match["kind"])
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
