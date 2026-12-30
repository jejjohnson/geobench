"""How well a distance and a difference fill the gaps between seven buoys. Writes `fits/difference.json`.

pixi run dvc repro reports/kern-cold-waves/dvc.yaml:fit
"""

import json

import numpy as np
from waves import BUOYS, HERE, evidence, fit, guess, hidden, line, pairs, readings

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SPEEDS = np.round(np.arange(*CONFIG["speeds"]), 2)
EAST = np.arange(*CONFIG["east"])  # half degrees
LATER = np.arange(*CONFIG["later"])


def by_lag(sea):
    """The correlation of two readings that are EAST/2 degrees and LATER days apart, from the whole table."""
    z, (days, n) = sea - sea.mean(), sea.shape
    return [
        [
            float(
                np.corrcoef(
                    z[t:, max(0, k) : n + min(0, k)].ravel(),
                    z[: days - t, max(0, -k) : n + min(0, -k)].ravel(),
                )[0, 1]
            )
            for k in EAST
        ]
        for t in LATER
    ]


def straight(longitude, days, sea, seen, speed=0.0):
    """Straight lines between the buoys: first in time, and then in longitude or along the tilt."""
    rows, columns = days[1::3], np.flatnonzero(seen.any(0))
    out = np.empty(sea.shape)
    for i, t in enumerate(days):
        for j, x in enumerate(longitude):
            right = int(np.clip(np.searchsorted(columns, j), 1, len(columns) - 1))
            a, b = columns[right - 1], columns[right]
            va, vb = (
                np.interp(
                    t + ((longitude[c] - x) / speed if speed else 0.0),
                    rows,
                    sea[1::3, c],
                )
                for c in (a, b)
            )
            w = (x - longitude[a]) / (longitude[b] - longitude[a])
            out[i, j] = (1 - w) * va + w * vb
    return out


if __name__ == "__main__":
    longitude, days, sea = line()
    X, y, seen = readings()
    out, everywhere = hidden(), pairs(longitude, days)

    def error(settings):
        return rms((guess(settings, X, y, everywhere).reshape(sea.shape) - sea)[out])

    said = dict(
        N=len(y),
        buoys=longitude[BUOYS].tolist(),
        mean=rms((y.mean() - sea)[out]),
        spread=rms(sea - sea.mean()),
    )
    for name, moving in (("distance", False), ("difference", True)):
        settings, nats = fit(X, y, moving=moving)
        said[name] = dict(settings=settings, evidence=nats, error=error(settings))
    # a distance with the two lengths that are best for the hidden cells: nobody can choose them in practice
    size, noise, *_ = said["distance"]["settings"]
    tries = [
        (error([size, noise, a, b, 0.0]), a, b)
        for a in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8)
        for b in (2, 3, 4, 5, 6, 8, 12)
    ]
    said["best_distance"] = dict(zip(("error", "across", "along"), min(tries)))
    speed = said["difference"]["settings"][4]
    said["straight"] = dict(
        error=rms((straight(longitude, days, sea, seen) - sea)[out]),
        tilted=rms((straight(longitude, days, sea, seen, speed) - sea)[out]),
    )
    said["speeds"] = SPEEDS.tolist()
    scan = [fit(X, y, speed=c) for c in SPEEDS]
    said["scan"] = [
        dict(settings=settings, evidence=nats, error=error(settings))
        for settings, nats in scan
    ]
    said["lags"] = dict(
        east=(EAST / 2).tolist(), later=LATER.tolist(), corr=by_lag(sea)
    )
    assert np.isclose(
        evidence(said["difference"]["settings"], X, y), said["difference"]["evidence"]
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/difference.json").write_text(json.dumps(said))
    print({k: v for k, v in said.items() if k not in ("lags", "scan")})
    print(
        [
            (c, round(s["evidence"], 1), round(s["error"], 3))
            for c, s in zip(SPEEDS, said["scan"])
        ]
    )
