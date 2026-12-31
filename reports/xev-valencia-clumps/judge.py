"""Can θ be found? Records of 88 years are drawn whose extremal index is known, without and with a season, and every estimate is put to them. Writes `fits/judged.json`."""

import json

import numpy as np
from clumps import ENDS, HERE
from made import ask_all

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    many = -(-CONFIG["records"] // CONFIG["jobs"])
    parts = run_jobs(
        ask_all,
        [(t, j * many, many) for t in CONFIG["known"] for j in range(CONFIG["jobs"])],
        cores=CONFIG["cores"],
    )
    out = {}
    for i, theta in enumerate(CONFIG["known"]):
        here = parts[i * CONFIG["jobs"] : (i + 1) * CONFIG["jobs"]]
        out[str(theta)] = {}
        for name in here[0]:
            found, low, high = np.concatenate([p[name] for p in here]).T
            out[str(theta)][name] = dict(
                mean=float(found.mean()),
                spread=np.quantile(found, ENDS).tolist(),
                error=rms(found - theta),
                # with θ = 1 the range can only touch the truth from below
                inside=float(((low <= theta) & (theta <= high)).mean()),
            )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
