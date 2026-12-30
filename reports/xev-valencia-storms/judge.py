"""Does it matter whether days or events are counted? Records of 88 summers are drawn from a climate that is known, with nights that are independent or that remember each other, and every way to count is put to them. Writes `fits/judged.json`."""

import json

import numpy as np
from made import ask_all, truth
from storms import HERE

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    many = -(-CONFIG["records"] // CONFIG["jobs"])
    tasks = [
        (m, j * many, many) for m in CONFIG["memories"] for j in range(CONFIG["jobs"])
    ]
    parts = run_jobs(ask_all, tasks, cores=CONFIG["cores"])
    out = {}
    for i, memory in enumerate(CONFIG["memories"]):
        z = truth(memory, i)
        here = parts[i * CONFIG["jobs"] : (i + 1) * CONFIG["jobs"]]
        out[str(memory)] = dict(truth=z, records=many * CONFIG["jobs"], ways={})
        for name in here[0]:
            middle, low, high, events = np.concatenate([p[name] for p in here]).T
            out[str(memory)]["ways"][name] = dict(
                events=float(events.mean()),
                inside=float(((low <= z) & (z <= high)).mean()),
                off=float(np.median(middle) - z),
                error=rms(middle - z),
                width=float(np.median(high - low)),
            )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
