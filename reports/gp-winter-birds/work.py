"""Run independent fits on four cores, one thread each."""

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def share(job, tasks, cores=4):
    """`[job(*task) for task in tasks]` in four processes, each result printed as it comes."""
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    # a new process now and then: JAX keeps every compiled function, and each survey has its own size
    with ProcessPoolExecutor(cores, mp_context=get_context("spawn"), max_tasks_per_child=8) as pool:
        waiting = [pool.submit(job, *task) for task in tasks]
        out = []
        for one in waiting:
            out.append(one.result())
            print({k: v for k, v in out[-1].items() if not isinstance(v, list | dict)}, flush=True)
    return out
