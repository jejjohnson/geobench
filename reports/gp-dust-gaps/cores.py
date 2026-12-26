"""Many small jobs side by side, one core each: a job that is spread over all cores leaves them idle half of the time."""

import multiprocessing as mp
import os


def _pin(counter):
    with counter.get_lock():
        number = counter.value
        counter.value += 1
    mine = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {mine[number % len(mine)]})


def share(job, tasks):
    """`job(task)` for every task, in the order of the tasks. Call it before JAX has computed anything."""
    fresh = mp.get_context("spawn")
    count = min(len(os.sched_getaffinity(0)), len(tasks))
    with fresh.Pool(count, _pin, (fresh.Value("i", 0),)) as pool:
        return pool.map(job, tasks, chunksize=1)
