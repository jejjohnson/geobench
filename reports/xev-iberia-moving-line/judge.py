"""Are the slopes and the levels right? Summers are drawn from climates whose warming is known. Writes `fits/judged.json`."""

import json

import numpy as np
from line import CONFIG as SHARED
from line import ENDS, HERE, nearest, read
from made import ask_all, climate_of, paths

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def true_level(climate, rng):
    """What the hottest day of a summer passes once in 100 years, today."""
    some, parts = 20000, []
    for _ in range(CONFIG["truth_years"] // some):
        parts.append(climate.draw(some, rng).max(1))
    # an event a century, and not a summer with one: the two differ by half a percent
    return float(np.quantile(np.concatenate(parts), np.exp(-1 / SHARED["period"])))


def said(found, truth):
    """Estimate, low and high, a row for each record."""
    v, low, high = found.T
    return dict(
        mean=float(v.mean()),
        spread=np.quantile(v, ENDS[1:]).tolist(),
        error=rms(v - truth),
        inside=float(((low <= truth) & (truth <= high)).mean()),
        wide=float((high - low).mean()),
    )


if __name__ == "__main__":
    maps = read()
    year = np.unique(maps.time.dt.year).astype(float)
    climate = climate_of(maps[:, nearest(maps, SHARED["place"])], year)
    many = CONFIG["records"] // CONFIG["jobs"]
    parts = run_jobs(
        ask_all,
        [(climate, year, j * many, many) for j in range(CONFIG["jobs"])],
        cores=CONFIG["cores"],
    )
    told = [r for part in parts for r in part["records"]]
    truth = true_level(climate, np.random.default_rng([CONFIG["seed"], 10**6]))
    slope = np.array([r["slope"] for r in told])
    out = dict(
        records=len(told),
        truth=truth,
        paths={k: v.tolist() for k, v in paths(year).items()},
        slope=dict(
            truth=CONFIG["warming"],
            summers=said(slope[:, :3], CONFIG["warming"]),
            days=said(slope[:, [0, 3, 4]], CONFIG["warming"]),
        ),
        level={
            k: said(np.array([r[k] for r in told]), truth)
            for k in told[0]
            if k != "slope"
        },
    )
    (HERE / "fits/judged.json").write_text(json.dumps(out, indent=1))
