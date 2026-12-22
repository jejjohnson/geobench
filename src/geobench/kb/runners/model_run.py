"""The model-run scenario: a small model stepped to the end of a run by the plan's
scheme, or solved for every step at once, against its trajectory to round-off.
"""

from __future__ import annotations

import numpy as np
from geokb._src.entries import Entry, KnowledgeBase

from geobench.kb.backends.numpy import stepping
from geobench.kb.runners.rivals import RivalOutcome, planned_strategy
from geobench.worlds.referees.dynamical_systems import SYSTEMS, end_state


def run_model(scenario: Entry, variant: Entry, strategy: str) -> dict[str, float]:
    """The error at the end of the run, and what the scheme did to get there.

    Returns:
        ``relative_error``, |x_T − x(T)| / |x(T)| by the largest element,
        ``updates``, how often all steps were corrected (0 when stepping), and
        ``converged``, 1 or 0. A run that did not converge has the error of its last
        finite guess.

    Raises:
        KeyError: If the bench has no notation of the strategy or of the first guess.
    """
    run = {**scenario["run"], **variant.get("run", {})}
    system = SYSTEMS[run["system"]]
    start = np.array(run["start"], dtype=float)
    step, count = run["step"], round(run["length"] / run["step"])
    if strategy == "runge_kutta_step":
        path = stepping.step_through(system, start, step, count)
        updates, converged = 0, True
    elif strategy == "parallel_newton_integration":
        newton = scenario["newton"]
        kind = variant["guess"]
        if kind == "start_state":
            guess = np.tile(start, (count, 1))
        elif kind == "coarse_run":
            stride = newton["coarse_stride"]
            guess = stepping.coarse_guess(system, start, step, count, stride)
        else:
            raise KeyError(f"unknown first guess {kind!r}")
        solved = stepping.parallel_newton(
            system,
            start,
            step,
            guess,
            tolerance=newton["tolerance"],
            most_updates=newton["most_updates"],
        )
        path, updates, converged = solved.path, solved.updates, solved.converged
    else:
        raise KeyError(f"the model-run bench has no notation of {strategy}")
    truth = end_state(system, start, run["length"])
    error = float(np.max(np.abs(path[-1] - truth)) / np.max(np.abs(truth)))
    return {
        "relative_error": error,
        "updates": float(updates),
        "converged": float(converged),
    }


def run_scenario(knowledge_base: KnowledgeBase, scenario: Entry) -> list[RivalOutcome]:
    """Run each variant with the plan's scheme, or with the one the variant names."""
    planned = planned_strategy(knowledge_base, scenario)
    outcomes = []
    for variant in scenario["variants"]:
        strategy = variant.get("strategy", planned)
        numbers = run_model(scenario, variant, strategy)
        within = numbers["relative_error"] <= scenario["expected"]["relative_error"]
        passed = within and numbers["converged"] == 1.0
        outcomes.append(
            RivalOutcome(variant["id"], variant["expect"], strategy, numbers, passed)
        )
    return outcomes
