"""What a map may know of the passes around its day: its task.

A map made in real time has half of the passes that a map made later has, so its score
is worse, and that is not the fault of the method. Every map and every score therefore
names its task, and two scores are compared only within one.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import numpy as np


#: The tasks, and what the map of a day may use.
TASKS = ("reanalysis", "analysis", "forecast")


@dataclasses.dataclass(frozen=True)
class Task:
    """Which observations the map of a day may use.

    ```text
    reanalysis   those before and after the day
    analysis     those up to the time of the map
    forecast     those up to `lead_days` before the time of the map
    ```

    Attributes:
        name: One of `TASKS`.
        lead_days: The days from the last observation to the map, for a forecast only.

    Raises:
        ValueError: If the name is no task, or a forecast has no positive lead, or
            another task has one.

    Examples:
        >>> forecast = Task("forecast", lead_days=5)
        >>> str(forecast.last(np.datetime64("2017-01-10")))
        '2017-01-05'
        >>> Task("reanalysis").last(np.datetime64("2017-01-10")) is None
        True
    """

    name: str = "reanalysis"
    lead_days: int | None = None

    def __post_init__(self) -> None:
        if self.name not in TASKS:
            raise ValueError(f"task must be one of {', '.join(TASKS)}, not {self.name}")
        if self.name == "forecast":
            if self.lead_days is None or not self.lead_days > 0:
                raise ValueError(
                    f"a forecast needs a positive lead_days, not {self.lead_days}"
                )
        elif self.lead_days is not None:
            raise ValueError(f"only a forecast has lead_days, not {self.name}")

    def last(self, day: np.datetime64) -> np.datetime64 | None:
        """The time of the last observation for the map of a day, `None` for no end."""
        if self.name == "reanalysis":
            return None
        return day - np.timedelta64(self.lead_days or 0, "D")

    def __str__(self) -> str:
        if self.name == "forecast":
            return f"forecast, {self.lead_days} days ahead"
        return self.name


def task_of(*settings: Mapping[str, Any]) -> Task:
    """The task that settings name, the first that has one, such as a run's.

    Args:
        *settings: Mappings that may hold `task` and `lead_days`.

    Raises:
        KeyError: If none of them names a task.

    Examples:
        >>> str(task_of({}, {"task": "forecast", "lead_days": 3}))
        'forecast, 3 days ahead'
    """
    for each in settings:
        if "task" in each:
            return Task(each["task"], each.get("lead_days"))
    raise KeyError("the settings name no task: reanalysis, analysis or forecast")
