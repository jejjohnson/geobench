"""Whether a run fits a budget of time and memory: how fast this machine is beside the
one a run was timed on, the range its cost then falls in, and what that range says."""

from __future__ import annotations

import dataclasses
import math
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import psutil
from scipy import linalg

from geobench.core import timing


class RunError(RuntimeError):
    """A timed command that failed, so its time says nothing."""


@dataclasses.dataclass(frozen=True)
class Range:
    """A quantity known to lie between two values, the upper one perhaps infinite."""

    low: float
    high: float


@dataclasses.dataclass(frozen=True)
class Verdict:
    """Whether a run fits, and why.

    Attributes:
        label: ``run`` when the worst case fits, ``skip`` when the best case does not,
            ``unsure`` in between.
        reason: One line a reader can act on.
    """

    label: str
    reason: str


def machine_speed(
    steps: int, matrix_size: int, solves: int, array_size: int, repeats: int
) -> dict[str, float]:
    """Seconds this machine takes for three small jobs, each slow for its own reason.

    A plain Python loop, a factorisation of a small matrix, and ``w ← x ⊙ y + z``
    streamed through memory. A bench is some mixture of the three.

    Args:
        steps: Turns of the Python loop.
        matrix_size: M, the side of the matrix.
        solves: How many times it is factorised.
        array_size: The numbers in each streamed array.
        repeats: How many runs the shortest is taken from.

    Returns:
        The shortest time of each job, by name   [s].

    Examples:
        >>> sorted(machine_speed(10, 4, 1, 100, 1))
        ['arrays', 'matrices', 'python']
    """
    matrix = np.eye(matrix_size) + 1.0 / matrix_size

    def loop() -> float:
        total = 0.0
        for step in range(steps):
            total = 0.5 * total + step
        return total

    def factorise() -> None:
        for _ in range(solves):
            linalg.cho_factor(matrix)

    rate = timing.arithmetic_rate(array_size, repeats)
    return {
        "python": timing.best_seconds(loop, repeats),
        "matrices": timing.best_seconds(factorise, repeats),
        # t = 2 N / r
        "arrays": 2.0 * array_size / rate,
    }


def run_cost(
    command: Sequence[str], folder: str | Path, every: float = 0.02
) -> tuple[float, float]:
    """Seconds a command takes, start-up included, and the most memory it held.

    The memory is summed over the command and every process it started. Pages that they
    share are counted once for each, so for several processes it is an upper bound.

    Args:
        command: The program and its arguments.
        folder: Where to run it.
        every: Time between two looks at the memory   [s].

    Returns:
        (seconds, bytes).

    Raises:
        RunError: If the command fails.
    """
    start = time.perf_counter()
    peak = 0
    with subprocess.Popen(
        command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ) as process:
        parent = psutil.Process(process.pid)
        while process.poll() is None:
            peak = max(peak, _held_by(parent))
            time.sleep(every)
        seconds = time.perf_counter() - start
    if process.returncode:
        raise RunError(f"{' '.join(command)} ended with code {process.returncode}")
    return seconds, float(peak)


def _held_by(parent: psutil.Process) -> int:
    held = 0
    try:
        for process in [parent, *parent.children(recursive=True)]:
            held += process.memory_info().rss
    except psutil.Error:
        # a process that ended between the list and the look: the next look is right
        return 0
    return held


def scaled_seconds(
    timed: Range,
    timed_speed: Mapping[str, float],
    speed: Mapping[str, float],
    timed_cores: float,
    cores: float,
    margin: float,
) -> Range:
    """What a run timed on one machine takes on another.

    low = t_min min_j(s_j / s′_j) / m,  high = t_max max_j(s_j / s′_j) max(1, c′ / c) m,
    s_j the seconds of speed test j here and s′_j where the run was timed.

    A run is a mixture of the jobs in the test, so it is slowed by no more than the job
    slowed most. Fewer cores can cost up to their ratio; more are not counted on.

    Args:
        timed: The shortest and the longest run   [s].
        timed_speed: s′, from ``machine_speed`` on the machine that timed it.
        speed: s, the same on this machine.
        timed_cores: c′.
        cores: c.
        margin: m, how far one run differs from the next on one machine.

    Examples:
        A machine half as fast, with half the cores:

        >>> scaled_seconds(Range(4.0, 5.0), {"a": 1.0}, {"a": 2.0}, 4, 2, 1.0)
        Range(low=8.0, high=20.0)
    """
    ratios = [speed[job] / seconds for job, seconds in timed_speed.items()]
    fewer = _core_ratio(timed_cores, cores)
    low = timed.low * min(ratios) / margin
    return Range(low, timed.high * max(ratios) * fewer * margin)


def scaled_bytes(held: float, timed_cores: float, cores: float, margin: float) -> Range:
    """The memory a run may hold here: low = b / (m max(1, c′ / c)), high = b m.

    A run on fewer cores can start fewer processes, and then holds less.

    Args:
        held: b, the most it held where it was timed   [bytes].
        timed_cores: c′, the cores it was timed on.
        cores: c, the cores here.
        margin: m, how far one run differs from the next.

    Examples:
        >>> scaled_bytes(100.0, 4, 2, 1.0)
        Range(low=50.0, high=100.0)
    """
    return Range(held / (margin * _core_ratio(timed_cores, cores)), held * margin)


def _core_ratio(timed_cores: float, cores: float) -> float:
    # how many times fewer cores there are here; more are not counted on
    return max(1.0, timed_cores / cores)


def verdict(
    seconds: Range, held: Range, budget_seconds: float, budget_bytes: float
) -> Verdict:
    """Whether a run fits its budgets: only one over at its lowest cost is skipped.

    Args:
        seconds: What the run may take   [s].
        held: The memory it may hold   [bytes].
        budget_seconds: The time there is.
        budget_bytes: The memory there is.

    Examples:
        >>> verdict(Range(3.0, 5.0), Range(1e8, 2e8), 60.0, 1e9).label
        'run'
        >>> verdict(Range(50.0, 70.0), Range(1e8, 2e8), 60.0, 1e9).label
        'unsure'
        >>> verdict(Range(3.0, 5.0), Range(2e9, 3e9), 60.0, 1e9)
        Verdict(label='skip', reason='needs at least 2 GB of 1 GB')
    """
    gigabytes, limit = held.low / 1e9, budget_bytes / 1e9
    if seconds.low > budget_seconds:
        reason = f"takes at least {seconds.low:.3g} s of {budget_seconds:.3g} s"
        return Verdict("skip", reason)
    if held.low > budget_bytes:
        return Verdict("skip", f"needs at least {gigabytes:.2g} GB of {limit:.2g} GB")
    if math.isinf(seconds.high):
        return Verdict("unsure", "never timed, or changed since it was")
    if seconds.high > budget_seconds:
        reason = f"may take {seconds.high:.3g} s of {budget_seconds:.3g} s"
        return Verdict("unsure", reason)
    if held.high > budget_bytes:
        reason = f"may need {held.high / 1e9:.2g} GB of {limit:.2g} GB"
        return Verdict("unsure", reason)
    return Verdict("run", "fits even at its slowest")
