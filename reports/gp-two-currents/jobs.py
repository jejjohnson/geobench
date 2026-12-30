"""Many small fits at the same time, one on each core."""

import multiprocessing as mp
import os


def _one_core(cores):
    os.sched_setaffinity(0, {cores.get()})


def spread(work, tasks, cores=4):
    """`work(task)` for every task, in the order of the tasks. Give the longest first."""
    cores = min(cores, os.cpu_count())
    context = mp.get_context("spawn")
    queue = context.Queue()
    for core in range(cores):
        queue.put(core)
    with context.Pool(cores, _one_core, (queue,)) as pool:
        out = []
        for task, row in zip(tasks, pool.imap(work, tasks), strict=True):
            print(
                task,
                {
                    k: round(v, 2) if isinstance(v, float) else v
                    for k, v in row.items()
                    if not isinstance(v, (list, dict))
                }
                if isinstance(row, dict)
                else "",
                flush=True,
            )
            out.append(row)
    return out
