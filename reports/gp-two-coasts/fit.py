"""The settings with the highest score on ten June nights of the odd years, for every model.

    pixi run python reports/gp-two-coasts/fit.py

Writes `fits/settings.json`: per model the range (km), size and noise (°C), the score of the ten nights together and of
each one, and for the patterns how many are kept. The patterns are cut where they keep one of the `SHARES`
of the variance at the range that the neighbours like best, and the settings are then fitted again.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SHARES = CONFIG["shares"]  # % of the variance
FIRST_GUESS = CONFIG["first_guess"]  # km, °C, °C


def load():
    """The sea, the side of each node, and per night the nodes with a reading and what they read."""
    night = model.nights()
    sea = model.sea(night.land, night.x, night.y)
    side, _ = model.side_and_distance(*sea.xy.T)
    fields = [model.on_nodes(sea, field, night.x, night.y) for field in night.sst]
    readings = [
        (np.flatnonzero(np.isfinite(field)), field[np.isfinite(field)])
        for field in fields
    ]
    return night, sea, side, readings


def fitted(job):
    """The best settings of one model on some nights, searched in logarithms."""
    name, sea, side, eigen, chosen = job

    def scores(logs):
        return [
            model.predict(name, sea, side, eigen, *one, np.exp(logs)).score
            for one in chosen
        ]

    found = minimize(
        lambda logs: -sum(scores(logs)), np.log(FIRST_GUESS), method="Nelder-Mead",
        options=dict(xatol=1e-3, fatol=1e-2, maxiter=400),
    )  # fmt: skip
    assert found.success, (name, found.message)
    reach, size, noise = np.exp(found.x)
    return dict(
        reach=reach, size=size, noise=noise, score=-found.fun, nights=scores(found.x)
    )


if __name__ == "__main__":
    night, sea, side, readings = load()
    chosen = [readings[k] for k in np.flatnonzero(night.use == "fit")]
    lam, U = np.linalg.eigh(sea.L.toarray())
    with ProcessPoolExecutor(4) as pool:
        rest = {
            name: pool.submit(fitted, (name, sea, side, None, chosen))
            for name in ("water", "straight", "two", "cut")
        }
        out = {name: one.result() for name, one in rest.items()}
        kept = {
            f"patterns_{share:g}": model.enough(
                lam, sea.h, out["water"]["reach"], share / 100
            )
            for share in SHARES
        }
        some = {
            name: pool.submit(
                fitted, ("patterns", sea, side, (lam[:m], U[:, :m]), chosen)
            )
            for name, m in kept.items()
        }
        out |= {
            name: dict(count=kept[name], **one.result()) for name, one in some.items()
        }
    (model.HERE / "fits").mkdir(exist_ok=True)
    (model.HERE / "fits/settings.json").write_text(json.dumps(out, indent=1))
    for name, one in out.items():
        print(name, {k: v for k, v in one.items() if k != "nights"})
