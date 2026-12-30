"""A gauge that has seen only a few of the storms: alone, or together with its neighbours."""

import json

import numpy as np
from model import (
    fit_alone,
    fit_shared,
    predict_alone,
    predict_shared,
    runs,
    scores,
    unit,
)
from surge import CONFIG as SURGE
from surge import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(point):
    r = runs()
    X, new, few = unit(r["fine"]), unit(r["test"]), CONFIG["read"]
    near = np.arange(
        max(0, point - CONFIG["near"]), min(SURGE["points"], point + CONFIG["near"] + 1)
    )
    target = int(np.flatnonzero(near == point)[0])
    Y, truth = r["fine_level"][:, near], r["test_level"][:, point]
    said = {}
    for name, rows in dict(alone=few, whole=len(X)).items():
        y = Y[:rows, [target]]
        middle, spread = y.mean(), y.std()
        s = fit_alone(X[:rows], (y - middle) / spread)
        mean, var = predict_alone(s, X[:rows], (y - middle) / spread, new)
        said[name] = [
            (middle + spread * mean[:, 0]).tolist(),
            (spread**2 * var[:, 0]).tolist(),
        ]
    # how the points go together, and their means, from the coarse runs
    coarse = r["coarse_level"][:, near]
    B, middle = np.cov(coarse.T), coarse.mean(0)
    seen = np.ones(Y.shape, bool)
    seen[few:, target] = False
    s = fit_shared(X, Y - middle, seen, B)
    mean, var = predict_shared(s, X, Y - middle, seen, B, new, target)
    said["shared"] = [(middle[target] + mean).tolist(), var.tolist()]
    return dict(point=int(point), truth=truth.tolist(), ways=said)


if __name__ == "__main__":
    from broken import one as job

    first, last, step = CONFIG["points"]
    rows = run_jobs(job, [(p,) for p in range(first, last + 1, step)])
    truth = np.array([r["truth"] for r in rows])
    table = {
        w: scores(truth, *(np.array([r["ways"][w][k] for r in rows]) for k in (0, 1)))
        for w in rows[0]["ways"]
    }
    print(json.dumps(table))
    (HERE / "fits/broken.json").write_text(
        json.dumps(
            dict(
                table=table,
                points=[
                    dict(
                        point=r["point"],
                        **{
                            w: scores(np.array(r["truth"]), *map(np.array, v))
                            for w, v in r["ways"].items()
                        },
                    )
                    for r in rows
                ],
            )
        )
    )
