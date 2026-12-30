"""Does a background that is missing look like triggering? Records made with children and without them, and three backgrounds fitted to each. Writes `fits/judged.json`."""

import json

import numpy as np
from rain import BACKGROUNDS, ENDS, HERE, closeness, daily_rain, design, fit, lows, make

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one_background(truth, background):
    """The children that a background finds in records whose rate follows the season and the lows."""
    rain, place = (
        daily_rain(),
        json.loads((HERE / "fits/fit.json").read_text())["place"],
    )
    days, there = rain.index, rain.notna().to_numpy()
    near = closeness(lows(), days, place["lat"], place["lon"], place["width"])
    right = design("low", days, near)
    wet = rain.fillna(0).to_numpy() >= read_settings(HERE / "rain.py")["wet"]
    source = fit("low", right, wet, there, children=truth == "both")
    # the same records for every background
    made = make(source, right, CONFIG["records"], np.random.default_rng(CONFIG["seed"]))
    x, rows, rng = (
        design(background, days, near),
        [],
        np.random.default_rng(CONFIG["seed"]),
    )
    for record in made.T:
        n = fit(background, x, record, there).draws(CONFIG["draws"], rng)[1][:, 0]
        rows.append(np.quantile(n, ENDS))
    middle, low, high = np.array(rows).T
    true = source.numbers[0]
    return dict(
        truth=truth,
        background=background,
        true=true,
        children=[float(np.median(v)) for v in (middle, low, high)],
        spread=np.quantile(middle, ENDS).tolist(),
        inside=float(((low <= true) & (true <= high)).mean()),
        middles=middle.tolist(),
        lows=low.tolist(),
    )


if __name__ == "__main__":
    tasks = [(truth, b) for truth in ("driver", "both") for b in BACKGROUNDS]
    done = run_jobs(one_background, tasks, cores=CONFIG["cores"])
    for row in done:
        print({k: v for k, v in row.items() if k not in ("middles", "lows")})
    (HERE / "fits/judged.json").write_text(json.dumps(done))
