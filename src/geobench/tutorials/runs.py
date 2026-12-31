"""Running the fits of a report and saying how they went: jobs side by side, how long a
call takes, how much a chain is worth, and the size of an error."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np


def rms(errors: Any) -> float:
    """√(mean e²), the root mean square of numbers of any shape.

    Examples:
        >>> rms([3.0, -3.0])
        3.0
    """
    return float(np.sqrt(np.mean(np.square(errors))))


def effective_draws(chain: Any) -> float:
    """How many independent draws a chain is worth, by Geyer's initial sequence.

    n / (2 Σ (ρ₂ₖ + ρ₂ₖ₊₁) − 1), up to the first pair of autocorrelations ρ whose sum is
    negative.

    Args:
        chain: The draws of one number, in order.

    Examples:
        >>> draws = np.random.default_rng(0).normal(size=4000)
        >>> 3000 < effective_draws(draws) < 5000
        True
    """
    centred = np.asarray(chain) - np.mean(chain)
    count = len(centred)
    padded = 2 ** int(np.ceil(np.log2(2 * count)))
    power = np.abs(np.fft.rfft(centred, padded)) ** 2
    correlation = np.fft.irfft(power)[:count]
    correlation = correlation / correlation[0]
    pairs = correlation[0:-1:2] + correlation[1::2]
    stop = np.argmax(pairs < 0) if (pairs < 0).any() else len(pairs)
    return float(count / max(2 * pairs[:stop].sum() - 1, 1e-3))


def median_seconds(
    call: Callable[[], object],
    *,
    fewest: int = 3,
    at_least: float = 1.0,
    most: int = 50,
) -> float:
    """The median time of a call [s], after a first one that compiles it.

    Args:
        call: What is timed. It returns only when it is done: a JAX function needs
            ``block_until_ready``.
        fewest: How many runs at the least.
        at_least: Runs go on until they took this long together [s].
        most: How many runs at the most, however short they are.

    Examples:
        >>> median_seconds(lambda: None, at_least=0.0) < 1.0
        True
    """
    call()
    taken: list[float] = []
    while len(taken) < fewest or (sum(taken) < at_least and len(taken) < most):
        start = time.perf_counter()
        call()
        taken.append(time.perf_counter() - start)
    return float(np.median(taken))


def run_jobs(
    job: Callable[..., dict[str, Any]],
    tasks: Sequence[tuple[Any, ...]],
    *,
    cores: int = 4,
    tasks_per_process: int | None = None,
) -> list[dict[str, Any]]:
    """``[job(*task) for task in tasks]`` in several processes, one thread each.

    The numbers of each result are printed as soon as it is there, without its lists.

    Args:
        job: A function of a module, not of the script that is run.
        tasks: The arguments of each call.
        cores: How many processes.
        tasks_per_process: After how many tasks a process is replaced, which gives back
            the memory of what JAX compiled.
    """
    os.environ["XLA_FLAGS"] = (
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    )
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    results = []
    with ProcessPoolExecutor(
        cores, mp_context=get_context("spawn"), max_tasks_per_child=tasks_per_process
    ) as pool:
        waiting = [pool.submit(job, *task) for task in tasks]
        for one in waiting:
            result = one.result()
            results.append(result)
            shown = {k: v for k, v in result.items() if not isinstance(v, list | dict)}
            print(shown, flush=True)
    return results
