"""One posterior per likelihood, from all bottles: the settings with the highest evidence.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:settings
"""

import json

import numpy as np
from model import HERE, LIKELIHOODS, as_read, climb, named, read

from geobench.tutorials.runs import run_jobs


def one(name):
    b = read()
    if name == "softmax":
        import softmax

        p, value, f, _ = softmax.climb(b.where, b.kind)
    else:
        p, value, f = climb(name, b.where, as_read(name, b))
    return dict(name=name, evidence=value, **named(p), p=np.asarray(p).tolist())


if __name__ == "__main__":
    rows = run_jobs(one, [(name,) for name in (*LIKELIHOODS, "softmax")])
    (HERE / "fits/settings.json").write_text(json.dumps(rows, indent=1))
