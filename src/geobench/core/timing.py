"""What a call costs on the machine that runs it: seconds, peak bytes, and the
machine's arithmetic rate that turns a cost in operations into seconds."""

from __future__ import annotations

import dataclasses
import time
import tracemalloc
from collections.abc import Callable, Sequence
from statistics import median

import numpy as np


class TimingError(ValueError):
    """A measurement that cannot give a number."""


def best_seconds(call: Callable[[], object], repeats: int) -> float:
    """The shortest of ``repeats`` runs of a call, in seconds.

    The shortest run is the one least disturbed by the rest of the machine, so it
    is the one a cost per operation is read from.

    Args:
        call: What to run, with its inputs already made.
        repeats: How many times to run it.

    Returns:
        The shortest wall time, in seconds.

    Raises:
        TimingError: If ``repeats`` is not positive.

    Examples:
        >>> best_seconds(lambda: sum(range(10)), repeats=3) >= 0.0
        True
    """
    if repeats < 1:
        raise TimingError(f"repeats must be at least 1, got {repeats}")
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def peak_bytes(call: Callable[[], object]) -> int:
    """The most memory a call allocates at once, in bytes, its inputs not counted.

    NumPy reports its arrays to ``tracemalloc``, so the peak holds every array the
    call makes and lets go of.

    Examples:
        >>> import numpy as np
        >>> peak_bytes(lambda: np.zeros(1000)) >= 8000
        True
    """
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        call()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak


def arithmetic_rate(size: int, repeats: int) -> float:
    """Floating-point operations per second of NumPy on this machine.

    r = 2 N / t, for t the shortest time of ``w ← x ⊙ y + z`` over N numbers: one
    multiply and one add each, streamed through memory as most array steps are.

    Args:
        size: N, the length of the arrays.
        repeats: How many runs the shortest is taken from.

    Returns:
        r, in operations per second.

    Examples:
        >>> arithmetic_rate(10_000, repeats=3) > 0.0
        True
    """
    rng = np.random.default_rng(0)
    first = rng.random(size)
    second = rng.random(size)
    third = rng.random(size)
    out = np.empty(size)

    def kernel() -> None:
        # w = x ⊙ y + z, in place
        np.multiply(first, second, out=out)
        np.add(out, third, out=out)

    seconds = best_seconds(kernel, repeats)
    # r = 2 N / t
    return 2.0 * size / seconds


def constant_of(costs: Sequence[float], forms: Sequence[float]) -> tuple[float, float]:
    """The constant c of a cost c·f(n), from costs measured at several sizes.

    c = median_k (cost_k / f(n_k)); the spread max_k / min_k of the same ratios says
    how well the form fits: 1 when the cost grows exactly as f, more when it bends.

    Args:
        costs: The cost at each size, in operations or numbers.
        forms: f(n) at the same sizes.

    Returns:
        (c, spread).

    Raises:
        TimingError: If the two differ in length, are empty, or a form is not positive.

    Examples:
        >>> constant_of([20.0, 40.0, 80.0], [10.0, 20.0, 40.0])
        (2.0, 1.0)
        >>> constant_of([20.0, 60.0], [10.0, 20.0])
        (2.5, 1.5)
    """
    if len(costs) != len(forms) or not costs:
        raise TimingError("one form value per measured cost, and at least one")
    if min(forms) <= 0:
        raise TimingError("a form must be positive at every measured size")
    ratios = [cost / form for cost, form in zip(costs, forms, strict=True)]
    return median(ratios), max(ratios) / min(ratios)


@dataclasses.dataclass(frozen=True)
class Timed:
    """What one strategy cost at each size, and whether its output was right.

    Attributes:
        variant: The strategy's name in the knowledge base.
        passed: Whether its output matched the reference at the check's size.
        measurements: One dict per size: the size symbols, ``seconds``,
            ``operations`` (seconds × the machine's rate) and ``numbers`` (bytes held
            at once, inputs included, over the bytes of one number).
    """

    variant: str
    passed: bool
    measurements: tuple[dict[str, float], ...]

    @property
    def as_expected(self) -> bool:
        """A timed strategy is expected to give the right answer."""
        return self.passed

    def scores(self) -> dict[str, float]:
        """The measurements as ``size<k>.<quantity>`` keys, k from 0.

        Examples:
            >>> timed = Timed("f", True, ({"n": 10.0, "seconds": 0.5},))
            >>> timed.scores()
            {'size0.n': 10.0, 'size0.seconds': 0.5}
        """
        return {
            f"size{index}.{name}": float(value)
            for index, measurement in enumerate(self.measurements)
            for name, value in measurement.items()
        }
