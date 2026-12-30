"""How many functions of the storm the 60 points of the coast need."""

import json
import time

import numpy as np
from model import fit_latents, predict_latents, runs, scores, unit
from surge import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(count, same):
    r = runs()
    X, Y, new = unit(r["fine"]), r["fine_level"], unit(r["test"])
    start, middle = time.perf_counter(), Y.mean(0)
    W, s, evidence = fit_latents(X, Y - middle, count, same)
    seconds = time.perf_counter() - start
    mean, var = predict_latents(W, s, X, Y - middle, new)
    kept = float(((Y - middle) @ W).var(0).sum() / (Y - middle).var(0).sum())
    return dict(
        count=count,
        same=same,
        evidence=evidence,
        kept=kept,
        seconds=seconds,
        **scores(r["test_level"], middle + mean, var),
        lengths=np.exp(np.asarray(s["length"])).tolist(),
        sizes=np.exp(np.asarray(s["size"])).tolist(),
        noise=float(np.exp(s["noise"])),
        mixing=W.tolist(),
    )


if __name__ == "__main__":
    from latent import one as job

    rows = run_jobs(
        job, [(count, same) for count in CONFIG["counts"] for same in (False, True)]
    )
    (HERE / "fits/latent.json").write_text(json.dumps(rows))
