"""Let the score move the places: 150 of them, all 455 numbers together, and what happens on the way.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:move

Both climbs start from the exact settings and the same spread places. After every step the noise and the score are
kept. `lost` is the typical spread that the places can't see at the readings, `twins` counts the places that end within a twentieth of a reach of another one, and `on_reading` those that
end that close to a reading.
"""

import json

import numpy as np
from model import (
    DAYS,
    HERE,
    MAIN,
    WINDOWS,
    climb,
    exact_score,
    named,
    patterns,
    read,
    score,
    sparse_map,
    spread,
)
from places import middle, start

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


COUNT, STEPS = CONFIG["count"], CONFIG["steps"]


def one(way):
    day, theta = read(WINDOWS[MAIN]), start()
    x, y, unit = day.where, day.y, np.exp(theta[1:4])
    f = lambda p, x, y: score(p[:5], p[5:].reshape(COUNT, 3) * unit, x, y, way)
    first = np.r_[theta, (x[spread(x, COUNT, unit)] / unit).ravel()]
    path = [first]
    p, best, steps = climb(
        f, first, x, y, steps=STEPS, watch=lambda p: path.append(np.array(p))
    )
    keep = [k for k in range(len(path)) if k < 20 or k % 10 == 0 or k == len(path) - 1]
    heights = [
        float(score(q[:5], q[5:].reshape(COUNT, 3) * unit, x, y, way))
        for q in (path[k] for k in keep)
    ]
    z = p[5:].reshape(COUNT, 3)
    between = np.sqrt(((z[:, None] - z[None]) ** 2).sum(-1)) + 1e9 * np.eye(COUNT)
    to_reading = np.sqrt(((z[:, None] - x[None] / unit) ** 2).sum(-1))
    seen = np.sqrt(np.asarray(patterns(p[:5], z * unit, x)[1]).mean())
    mean, var = sparse_map(p[:5], z * unit, x, y, way, middle())
    return dict(
        way=way, M=COUNT, steps=steps, score=best, **named(p), lost=float(seen), twins=int((between.min(1) < 0.05).sum()), on_reading=int((to_reading.min(1) < 0.05).sum()),
        at=keep, noise_path=[float(np.exp(path[k][4])) for k in keep], score_path=heights,
        before=(path[0][5:].reshape(COUNT, 3) * unit).round(1).tolist(), after=(z * unit).round(1).tolist(), mean=np.asarray(mean).round(2).tolist(), sd=np.sqrt(np.asarray(var)).round(2).tolist(),
        window_days=DAYS,
    )  # fmt: skip


if __name__ == "__main__":
    rows = run_jobs(one, [("fitc",), ("vfe",)], cores=2)
    day = read(WINDOWS[MAIN])
    (HERE / "fits/move.json").write_text(
        json.dumps(
            dict(exact=float(exact_score(start(), day.where, day.y)), rows=rows),
            indent=1,
        )
    )
