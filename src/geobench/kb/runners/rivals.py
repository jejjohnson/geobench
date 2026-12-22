"""What the runners that put rival strategies to one scenario share: the strategy a
variant runs, and its outcome.
"""

from __future__ import annotations

import dataclasses

from geokb._src.entries import Entry, KnowledgeBase

from geobench.kb.runners.series_gaps import selected_plan


@dataclasses.dataclass(frozen=True)
class RivalOutcome:
    """How one strategy did on one variant.

    Args:
        variant: Name of the variant.
        expect: ``pass`` or ``fail``, as the scenario states.
        strategy: The strategy that ran: the plan's, or the one the variant names.
        numbers: What the runner scored, by name.
        passed: Whether the numbers are within the scenario's limits.
    """

    variant: str
    expect: str
    strategy: str
    numbers: dict[str, float]
    passed: bool

    @property
    def as_expected(self) -> bool:
        """Whether the outcome matches what the scenario expects."""
        return self.passed == (self.expect == "pass")

    @property
    def summary(self) -> str:
        """One line for a report."""
        numbers = ", ".join(f"{name} {v:.3g}" for name, v in self.numbers.items())
        return f"{self.strategy}: {numbers}"

    def scores(self) -> dict[str, float]:
        """The outcome's numbers, for the run's metrics file."""
        return dict(self.numbers)


def planned_strategy(knowledge_base: KnowledgeBase, scenario: Entry) -> str:
    """The strategy of the best feasible plan for a sentence of one clause.

    Raises:
        LookupError: If selection leaves no feasible plan.
    """
    (strategy,) = selected_plan(knowledge_base, scenario)
    return strategy
