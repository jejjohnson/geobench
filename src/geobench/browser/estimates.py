"""What the page of a bench shows when it asks for one quantity of a profile from the
others: a score for each layer of depth and each held-out stretch, and the profiles."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
from jaxtyping import Bool, Float, Int

from geobench.browser.fills import EPOCH, Entry, add_rmse, half_width, packed_scale
from geobench.core.fields import EstimatedReadings
from geobench.figures.packed import pack_field
from geobench.scores.calibration import scores_by_layer


Rows = Bool[np.ndarray, " row"]
Column = Float[np.ndarray, " row"]
ReadEstimates = Callable[[str], EstimatedReadings]


@dataclasses.dataclass(frozen=True)
class Answer:
    """What one result gave for every reading that was asked about.

    Args:
        table: The saved readings.
        errors: Its value minus the reading.
        spread: The standard deviation it states for a reading.
        rival_errors: The errors of the bench's rival on the same rows.
    """

    table: EstimatedReadings
    errors: Column
    spread: Column
    rival_errors: Column


def _columns(result: Entry, table: EstimatedReadings) -> tuple[Column, Column]:
    # the value and the spread of a result, which is the variant's method or its rival
    if result["from"] == "rival":
        return table.rival, table.rival_spread
    return table.prediction, table.spread


def answer_of(
    bench: Entry, result: Entry, part: Entry, read: ReadEstimates
) -> Answer | None:
    """A result's answer to one part of a bench, None where it did not run.

    Args:
        bench: The bench's record, whose ``rival`` names the model to beat.
        result: The result's record: ``maps`` names the saved variant for each way of
            hiding, and ``from`` the column of it.
        part: The part's record. ``hides`` names another way of hiding than ``maps``.
        read: Gives the readings a variant of the scenario saved.
    """
    hides = part.get("hides", "maps")
    if hides not in result["maps"]:
        return None
    (rival,) = (r for r in bench["results"] if r["model"] == bench["rival"])
    table, beside = read(result["maps"][hides]), read(rival["maps"][hides])
    value, spread = _columns(result, table)
    return Answer(
        table,
        value - table.reference,
        spread,
        _columns(rival, beside)[0] - beside.reference,
    )


def draws_won(answer: Answer, rows: Rows) -> float:
    """In how many of 100 pairs of a stretch and a draw the rival is farther off."""
    table = answer.table
    draws = np.column_stack([table.splits, table.draws])[rows]
    _, draw = np.unique(draws, axis=0, return_inverse=True)
    squares = np.bincount(draw, answer.errors[rows] ** 2)
    rival_squares = np.bincount(draw, answer.rival_errors[rows] ** 2)
    return 100 * float(np.mean(squares < rival_squares))


def part_rows(table: EstimatedReadings, part: Entry) -> Rows:
    """The rows that one part of a bench is scored on: those between its ``depths``."""
    top, bottom = part["depths"]
    return (table.pressure >= top) & (table.pressure < bottom)


def score_estimates(
    bench: Entry, scenario: Entry, read: ReadEstimates
) -> dict[str, float]:
    """Every score of a bench on estimated profiles, as flat metrics.

    Args:
        bench: The bench's record, with its ``parts``, its ``results`` and the edges of
            the ``layers`` of depth to score apart   [dbar].
        scenario: The scenario that ran, for the share its interval should hold, and how
            many readings were learnt from.
        read: Gives the readings a variant of the scenario saved.

    Returns:
        ``<result>.<part>.rmse``, with ``_split_<k>`` for each held-out stretch;
        ``<result>.<part>.inside``, how many of 100 readings its interval holds;
        ``<result>.<part>.draws_won``, in how many of 100 pairs of a stretch and a draw
        it beats the rival;
        ``<part>.cells``, the readings scored in one draw; and
        ``<result>.layer_<a>_to_<b>.rmse`` and ``.inside``. ``profiles``, ``readings``,
        ``draws`` and ``learnt`` count the profiles, the readings asked about, and the
        draws of the readings learnt from and how many each holds.
    """
    interval = scenario["expected"]["interval"]
    draws, learnt = scenario["draws"], scenario["readings"]
    first = read(bench["results"][0]["maps"]["maps"])
    metrics = {
        "profiles": float(np.unique(first.profiles).size),
        "readings": float(first.reference.size / draws),
        "draws": float(draws),
        "learnt": float(learnt),
    }
    for part in bench["parts"]:
        for result in bench["results"]:
            answer = answer_of(bench, result, part, read)
            if answer is None:
                continue
            table, errors = answer.table, answer.errors
            rows = part_rows(table, part)
            metrics[f"{part['id']}.cells"] = float(round(rows.sum() / draws))
            name = f"{result['id']}.{part['id']}"
            add_rmse(metrics, f"{name}.rmse", errors, rows)
            for split in np.unique(table.splits):
                held = rows & (table.splits == split)
                add_rmse(metrics, f"{name}.rmse_split_{split}", errors, held)
            whole = np.array(part["depths"], float)
            found = scores_by_layer(
                table.pressure, errors, answer.spread, whole, interval
            )
            metrics[f"{name}.inside"] = 100 * float(found.inside[0])
            if result["model"] != bench["rival"]:
                metrics[f"{name}.draws_won"] = draws_won(answer, rows)
    edges = np.array(bench["layers"], float)
    for result in bench["results"]:
        answer = answer_of(bench, result, {}, read)
        assert answer is not None
        found = scores_by_layer(
            answer.table.pressure, answer.errors, answer.spread, edges, interval
        )
        for k, (top, bottom) in enumerate(itertools.pairwise(edges)):
            name = f"{result['id']}.layer_{top:.0f}_to_{bottom:.0f}"
            metrics[f"{name}.rmse"] = float(found.rmse[k])
            metrics[f"{name}.inside"] = 100 * float(found.inside[k])
    return metrics


def _by_draw(
    table: EstimatedReadings, values: Column, draws: int
) -> Float[np.ndarray, "draw reading"]:
    # the readings asked about are the same in every draw, and in the same order
    order: Int[np.ndarray, " row"] = np.argsort(table.draws, kind="stable")
    return values[order].reshape(draws, -1)


def profile_files(
    bench: Entry, scenario: Entry, read: ReadEstimates
) -> dict[str, dict[str, Any]]:
    """The data files behind the profiles of a bench's page, by name.

    ``profiles`` holds the readings asked about, profile after profile, with the index
    of the first of each profile, its day and its held-out stretch; ``answer-<result>``
    holds what a method gave for them in every draw, and the standard deviation it
    states.

    Args:
        bench: The bench's record. ``shown`` says the step that values are rounded to.
        scenario: The scenario that ran, for the number of draws and the share
            its interval should hold.
        read: Gives the readings a variant of the scenario saved.
    """
    step, draws = bench["shown"]["step"], scenario["draws"]
    interval = scenario["expected"]["interval"]
    table = read(bench["results"][0]["maps"]["maps"])

    def first(values: np.ndarray) -> np.ndarray:
        return _by_draw(table, values, draws)[0]

    _, starts = np.unique(first(table.profiles), return_index=True)
    truth = first(table.reference)
    files: dict[str, dict[str, Any]] = {
        "profiles": {
            "starts": [*starts.tolist(), truth.size],
            "days": (first(table.days)[starts] - EPOCH).tolist(),
            "splits": first(table.splits)[starts].tolist(),
            "pressure": pack_field(first(table.pressure), 0.1, (1,)),
            "temperature": pack_field(first(table.temperature), 0.01, (1,)),
            "truth": pack_field(truth, step, (1,)),
            "draws": draws,
            "share": interval,
            "half": half_width(interval),
            "scale": packed_scale("salinity", bench["score"]["unit"], [truth])
            | {"title": bench["shown"]["axis"]},
        }
    }
    for result in bench["results"]:
        table = read(result["maps"]["maps"])
        value, spread = (_by_draw(table, c, draws) for c in _columns(result, table))
        files[f"answer-{result['id']}"] = {
            "value": pack_field(value, step, (0, 1)),
            "spread": pack_field(spread, step, (0, 1)),
        }
    return files
