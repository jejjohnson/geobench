"""How often is the true branching ratio inside the 90 % range? Made records with a known ratio, and for each one a posterior and the most likely value with its error. Writes `fits/branching_judged.json`."""

import json

import numpy as np
from posterior import most_likely, posterior
from quakes import HERE, make, triple

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one_case(children, events):
    """The range of the draws, and the range of the most likely value ± 1.64 standard errors, on each made record."""
    rng = np.random.default_rng([CONFIG["seed"], round(1000 * children), events])
    days = events * (1 - children) / CONFIG["background"]
    p = [CONFIG["background"], children, CONFIG["delay"]]
    copy, time = make("exponential", p, 0.0, days, CONFIG["records"], rng)
    ranges = {"posterior": [], "likely": []}
    for k in range(CONFIG["records"]):
        times = time[copy == k]
        draws, *_ = posterior("exponential", "flat", times, days, rng)
        ranges["posterior"].append(triple(draws[1]))
        ranges["likely"].append(most_likely(times, days))
    out = dict(children=children, events=events, days=days)
    for name, rows in ranges.items():
        middle, low, high = np.array(rows).T
        out[name] = dict(
            inside=float(((low <= children) & (children <= high)).mean()),
            below=float((high < children).mean()),
            width=float(np.median(high - low)),
            past_one=float((high > 1).mean()),
            error=float(np.sqrt(((middle - children) ** 2).mean())),
        )
    return out


if __name__ == "__main__":
    cases = sorted(CONFIG["cases"], key=lambda case: -case[1])
    done = run_jobs(one_case, [tuple(c) for c in cases], cores=CONFIG["cores"])
    done.sort(key=lambda r: (r["children"], r["events"]))
    for row in done:
        print(row)
    (HERE / "fits/branching_judged.json").write_text(json.dumps(done, indent=1))
