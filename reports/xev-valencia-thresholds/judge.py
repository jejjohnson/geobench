"""Does the line change the storm that comes once in 100 years? Records of 88 years are drawn from a climate that is known, where every month has a law of its own, and every line is put to them. Writes `fits/judged.json`."""

import json

import numpy as np
from made import SCALE, SHAPE, U, ask_all, truth
from thresholds import HERE

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    many = CONFIG["records"] // CONFIG["jobs"]
    parts = run_jobs(
        ask_all,
        [(j * many, many) for j in range(CONFIG["jobs"])],
        cores=CONFIG["cores"],
    )
    z = truth()
    out = dict(truth=z, shape=SHAPE, scales=SCALE.tolist(), lines=U.tolist())
    for name in parts[0]:
        middle, low, high = np.concatenate([p[name] for p in parts]).T
        out[name] = dict(
            inside=float(((low <= z) & (z <= high)).mean()),
            off=float(np.median(middle) - z),
            error=float(rms(middle - z)),
            width=float(np.median(high - low)),
        )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
