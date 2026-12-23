"""Put the candidate rules for a verdict to their tests: made-up fronts whose better
answer is known, two copies of one method, and the maps of a real scenario.

The DVC stage ``score_rules@<comparison>`` runs this in the ``geostack`` environment. It
reports which rule the evidence supports, and changes no verdict.
"""

from __future__ import annotations

import json
from pathlib import Path

import cyclopts
import numpy as np
import yaml
from loguru import logger

from geobench.core import record
from geobench.kb.backends.numpy.fields import steepness
from geobench.scores import fronts, rules
from geobench.scores.rules import Rule, RuleRecord, Scores
from geobench.worlds.referees.front import FrontWorld


REPOSITORY = Path(__file__).resolve().parent.parent
SCORES = REPOSITORY / "configs" / "scores"
METRICS = REPOSITORY / "results" / "metrics" / "diagnostics"

app = cyclopts.App(help="Compare the rules that could decide whether a method passes.")

Limits = dict[str, float]


# --- made-up fronts ---


class MadeUpYears:
    """Pairs of answers to the same made-up years, scored as a rule reads them."""

    def __init__(self, truth: dict, cases: list[dict], quantile: float) -> None:
        moves = [answer.get("move", 0) for answer in cases]
        shape = ["cells", "step", "front_width", "meander", "meander_length"]
        shape += ["eddies", "eddy_length"]
        self.world = FrontWorld(
            spare=max(moves), **{name: truth[name] for name in shape}
        )
        self.years = truth["years"]
        self.maps_per_year = truth["maps_per_year"]
        self.year_spread = truth["year_spread"]
        self.spacing = tuple(truth["spacing_km"])
        self.quantile = quantile
        # degrees on the equator that give the spacing, for the steepness
        cells = np.arange(truth["cells"], dtype=float)
        degree = fronts.cell_size(np.array([0.0, 1.0]), np.array([0.0, 1.0]))[0]
        centred = cells - cells.mean()
        self.latitudes = centred * self.spacing[0] / degree
        self.longitudes = centred * self.spacing[1] / degree

    def _slopes(self, maps: np.ndarray) -> np.ndarray:
        return steepness(maps, self.latitudes, self.longitudes)

    def pair(
        self, first: dict, second: dict, rng: np.random.Generator
    ) -> tuple[Scores, Scores]:
        """The scores of two answers to one draw of the years."""
        maps = self.world.draw(self.years * self.maps_per_year, rng)
        truth = self.world.seen(maps)
        true_slopes = self._slopes(truth)
        # a hard year is hard for both
        hardness = np.exp(self.year_spread * rng.standard_normal(self.years))
        hardness = np.repeat(hardness, self.maps_per_year)
        scored = []
        for entry in (first, second):
            changes = {name: v for name, v in entry.items() if name != "noise"}
            noise = entry["noise"] * hardness
            answer = self.world.answer(maps, noise, rng, **changes)
            slopes = self._slopes(answer)
            errors = np.mean((answer - truth) ** 2, axis=(1, 2))
            by_year = errors.reshape(self.years, -1).mean(axis=1)
            scored.append(
                Scores(
                    float(errors.mean()),
                    tuple(by_year.tolist()),
                    fronts.front_displacement(slopes, true_slopes, self.spacing),
                    fronts.sharpness_ratio(slopes, true_slopes, self.quantile),
                )
            )
        return scored[0], scored[1]


def _pass_shares(
    pairs: list[tuple[Scores, Scores]], named: dict[str, Rule], limits: Limits
) -> dict[str, float]:
    # how often the first of each pair passes against the second
    met = [rules.conditions_met(first, second, **limits) for first, second in pairs]
    return {
        name: float(np.mean([rules.passes(rule, m) for m in met]))
        for name, rule in named.items()
    }


# --- the real scenario ---


def _real_scores(metrics: dict, prefix: str) -> Scores:
    years = 1
    while f"{prefix}rmse_split_{years}" in metrics:
        years += 1
    by_year = [metrics[f"{prefix}rmse_split_{y}"] ** 2 for y in range(1, years)]
    return Scores(
        metrics[f"{prefix}rmse"] ** 2,
        tuple(by_year),
        metrics[f"{prefix}front_displacement"],
        metrics[f"{prefix}sharpness_ratio"],
    )


def _gains(metrics: dict, variant: str, name: str, years: int) -> list[float]:
    # how much better the method is than its rival in each year, by one score
    def badness(prefix: str, year: int) -> float:
        value = metrics[f"{variant}.{prefix}{name}_split_{year}"]
        return abs(np.log(value)) if name == "sharpness_ratio" else value

    span = range(1, years + 1)
    return [badness("baseline_", year) - badness("", year) for year in span]


def disagreements(metrics: dict, variant: str, years: int) -> dict[str, float]:
    """For each diagnostic, in how many years it prefers the other method than the
    squared error does, and whether that is beyond the spread between years."""
    whole = f"{variant}.baseline_"
    skip = len(whole)
    names = [
        key[skip:] for key in metrics if key.startswith(whole) and "_split_" not in key
    ]
    by_error = np.sign(_gains(metrics, variant, "rmse", years))
    found = {}
    for name in names:
        if name == "rmse":
            continue
        gains = np.array(_gains(metrics, variant, name, years))
        against = int(np.sum(np.sign(gains) * by_error < 0))
        beyond = rules.beyond_spread((np.sign(gains.mean()) * gains).tolist(), 1.0)
        found[f"{name}.years_against"] = float(against)
        found[f"{name}.beyond_spread"] = float(beyond)
    return found


# --- the comparison ---


@app.default
def compare(comparison: str) -> None:
    """Write ``results/metrics/diagnostics/<comparison>.json``.

    Args:
        comparison: The name of its file in ``configs/scores``.
    """
    entry = yaml.safe_load((SCORES / f"{comparison}.yaml").read_text())
    scenario = entry["scenario"]
    scores = yaml.safe_load((SCORES / f"{scenario}.yaml").read_text())
    real = json.loads((METRICS / f"{scenario}.json").read_text())
    quantile = scores["diagnostics"]["sharpness_ratio"]["quantile"]
    named = {name: rules.parse_rule(rule) for name, rule in entry["rules"].items()}
    limits: Limits = entry["limits"]
    known, copies = entry["known_cases"], entry["chance"]

    # --- the draws, scored once for every rule and limit ---
    added = entry["added_later"]
    cases = known["cases"] | added["cases"]
    answers = [case[side] for case in cases.values() for side in case]
    made_up = MadeUpYears(entry["truth"], [*answers, copies["copy"]], quantile)
    rng = np.random.default_rng(entry["seed"])
    pairs = {
        name: [
            made_up.pair(case["better"], case["worse"], rng)
            for _ in range(known["draws"])
        ]
        for name, case in known["cases"].items()
    }
    copy = copies["copy"]
    chance = [made_up.pair(copy, copy, rng) for _ in range(copies["draws"])]
    later = {
        name: [
            made_up.pair(case["better"], case["worse"], rng)
            for _ in range(added["draws"])
        ]
        for name, case in added["cases"].items()
    }

    def judge(limits: Limits, pairs: dict = pairs) -> dict[str, RuleRecord]:
        right = {name: _pass_shares(p, named, limits) for name, p in pairs.items()}
        wrong = {
            name: _pass_shares([(worse, better) for better, worse in p], named, limits)
            for name, p in pairs.items()
        }
        by_chance = _pass_shares(chance, named, limits)
        return {
            name: RuleRecord(
                by_chance[name],
                tuple(right[case][name] for case in pairs),
                tuple(wrong[case][name] for case in pairs),
                len(rule.conditions),
            )
            for name, rule in named.items()
        }

    # --- the rules, with the limits set in advance and with others ---
    choice = entry["choice"]
    allowed = {k: choice[k] for k in ("chance_at_most", "wrong_at_most", "tie_within")}
    records = judge(limits)
    chosen = rules.choose_rule(records, **allowed)
    metrics: dict[str, float] = {}
    for name, held in records.items():
        metrics[f"{name}.chance"] = held.chance
        metrics[f"{name}.right"] = float(np.mean(held.right))
        metrics[f"{name}.wrong"] = max(held.wrong)
        for case, right, wrong in zip(pairs, held.right, held.wrong, strict=True):
            metrics[f"{name}.right.{case}"] = right
            metrics[f"{name}.wrong.{case}"] = wrong
        metrics[f"{name}.chosen"] = float(name == chosen)
        logger.info(
            f"{name}: by chance {held.chance:.1%}, right {np.mean(held.right):.1%}, "
            f"wrong at worst {max(held.wrong):.1%}"
            + ("  <- chosen" if name == chosen else "")
        )
    # the same choice, had the cases added later been among them
    with_later = judge(limits, pairs | later)
    chosen_later = rules.choose_rule(with_later, **allowed)
    for name, held in with_later.items():
        metrics[f"{name}.chosen_with_added_later"] = float(name == chosen_later)
        shares = zip(pairs | later, held.right, held.wrong, strict=True)
        for case, right, wrong in shares:
            if case in later:
                metrics[f"{name}.right.{case}"] = right
                metrics[f"{name}.wrong.{case}"] = wrong
    for limit, values in entry["other_limits"].items():
        for value in values:
            others = judge(limits | {limit: value})
            other = rules.choose_rule(others, **allowed)
            for name, held in others.items():
                key = f"{name}.{limit}_{value:g}"
                metrics[f"{key}.chance"] = held.chance
                metrics[f"{key}.right"] = float(np.mean(held.right))
                metrics[f"{key}.wrong"] = max(held.wrong)
                metrics[f"{key}.chosen"] = float(name == other)

    # --- the real record ---
    needed = False
    for variant in scores["variants"]:
        method = _real_scores(real, f"{variant}.")
        rival = _real_scores(real, f"{variant}.baseline_")
        met = rules.conditions_met(method, rival, **limits)
        for name, rule in named.items():
            passed = rules.passes(rule, met)
            metrics[f"real.{variant}.{name}.passed"] = float(passed)
        found = disagreements(real, variant, len(method.errors_by_year))
        metrics |= {f"real.{variant}.{name}": v for name, v in found.items()}
        needed |= any(
            value >= choice["years_that_agree"]
            and found[name.replace("years_against", "beyond_spread")] == 1.0
            for name, value in found.items()
            if name.endswith("years_against")
        )
    metrics["real.scores_disagree"] = float(needed)
    logger.info(
        f"supported: {chosen}, or {chosen_later} with the cases added later; "
        f"the real scores disagree: {needed}"
    )
    record.write_metrics(METRICS / f"{comparison}.json", metrics)


if __name__ == "__main__":
    app()
