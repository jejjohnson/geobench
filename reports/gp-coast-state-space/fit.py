"""The nine settings with the highest score on 2005 to 2018, and the controls of the speed.

pixi run python reports/gp-coast-state-space/fit.py
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NAMES = list(model.FIRST_GUESS)
UNIT = 100.0  # the speed enters the search in hundreds of km a day, everything else as a logarithm


def unpack(x, names, fixed):
    return fixed | {
        k: v * UNIT if k == "speed" else float(np.exp(v))
        for k, v in zip(names, x, strict=True)
    }


def best(y, first, gauges=model.KM, fixed=None, limits=(-6.0, 6.0)):
    """The settings with the highest score, by L-BFGS with exact slopes; what is in `fixed` stays."""
    fixed = fixed or {}
    names = [k for k in first if k not in fixed]
    x = np.array([first[k] / UNIT if k == "speed" else np.log(first[k]) for k in names])
    box = [limits if k == "speed" else (np.log(0.01), np.log(20000)) for k in names]

    def matrices(x):
        sea = model.coast(unpack(x, names, fixed), gauges)
        return sea, (block_diag(sea.A, np.diag(sea.fade)), sea.Q, sea.K)

    def loss(x):
        sea, _ = matrices(x)
        run = model.filter(sea, y)
        by, slope = model.slopes(sea, run, y), []
        for step in 1e-4 * np.eye(len(x)):
            up, down = matrices(x + step)[1], matrices(x - step)[1]
            slope.append(
                sum(((u - d) * g).sum() for u, d, g in zip(up, down, by, strict=True))
                / 2e-4
            )
        return -run.score, -np.array(slope)

    found = minimize(
        loss,
        x,
        jac=True,
        method="L-BFGS-B",
        bounds=box,
        options=dict(ftol=1e-10, gtol=0.05, maxiter=150),
    )
    return (
        {k: float(v) for k, v in unpack(found.x, names, fixed).items()},
        float(-found.fun),
        found,
    )


def error_bars(y, theta):
    """From the curvature of the score at the best settings: relative for all but the speed, which is in km a day."""
    names, noise = [k for k in NAMES if k != "noise"], dict(noise=theta["noise"])
    x = np.array([theta[k] / UNIT if k == "speed" else np.log(theta[k]) for k in names])
    h, n = 0.02, len(x)
    f = lambda e: (
        model.filter(model.coast(unpack(x + h * np.asarray(e), names, noise)), y).score
    )  # noqa: E731
    I, middle = np.eye(n), f(np.zeros(n))
    one = [(f(e), f(-e)) for e in I]
    C = np.array(
        [
            [
                (f(I[i] + I[j]) - f(I[i]) - f(I[j]) + middle) if i < j else 0
                for j in range(n)
            ]
            for i in range(n)
        ]
    )
    C = C + C.T + np.diag([a - 2 * middle + b for a, b in one])
    bars = np.sqrt(np.diag(np.linalg.inv(-C / h**2)))
    return {
        k: float(b * UNIT if k == "speed" else b * theta[k])
        for k, b in zip(names, bars, strict=True)
    }


def shuffled(y):
    """Every gauge gets another year, at the same time of the year: gauge g is moved by g years."""
    return np.stack(
        [np.roll(y[:, g], round(g * 365.25)) for g in range(y.shape[1])], axis=1
    )


# A second start: narrow waves that crawl. A speed can also stand in for a sea that changes smoothly at one place, so
# the search must have the chance to use it like that, in both directions.
NARROW = model.FIRST_GUESS | CONFIG["narrow"]


def starts(speed):
    wide = model.FIRST_GUESS
    return (
        [wide | dict(speed=speed), NARROW | dict(speed=np.sign(speed) * 16.0)]
        if speed
        else [wide | dict(speed=0.0), NARROW | dict(speed=0.0)]
    )


def case(name):
    y = model.anomalies().loc[: model.LAST_FIT_DAY].to_numpy()
    noise, start, nothing = (
        dict(noise=model.FIRST_GUESS["noise"]),
        time.perf_counter(),
        1e-3,
    )
    still = noise | dict(speed=0.0)
    if name.startswith("alone"):
        g = int(name[5:])
        nowhere = dict(
            wave_range=1000.0, still_range=1000.0, own_size=nothing, own_memory=1.0
        )
        theta, score, found = best(
            y[:, g : g + 1], model.FIRST_GUESS, model.KM[g : g + 1], still | nowhere
        )
    else:
        kind, number = name.rsplit("_", 1)
        if kind.startswith("shuffled"):
            y = shuffled(y)
        way = kind.removeprefix("shuffled_")
        # each gauge in units of its own spread, so that the north may be rougher than the south
        unit = (
            np.nanstd(y, axis=0) / np.nanstd(y, axis=0).mean()
            if way == "scaled"
            else np.ones(y.shape[1])
        )
        first = starts(dict(north=100.0, south=-100.0, stand=0.0).get(way, 100.0))[
            int(number)
        ]
        fixed, limits = (
            dict(stand=still).get(way, noise),
            dict(south=(-6.0, 0.0)).get(way, (0.0, 6.0)),
        )
        if way == "no_still":
            fixed = noise | dict(
                still_size=nothing, still_range=1000.0, still_memory=10.0
            )
        if way == "no_own":
            fixed = noise | dict(own_size=nothing, own_memory=1.0)
        theta, score, found = best(y / unit, first, fixed=fixed, limits=limits)
        score -= float((np.isfinite(y) * np.log(unit)).sum())
    out = dict(
        settings=theta, score=score, rounds=int(found.nit), why=str(found.message)
    )
    if name.startswith("scaled"):
        out["unit"] = unit.tolist()
    print(name, json.dumps(out), f"{time.perf_counter() - start:.0f} s", flush=True)
    return name, out


def drift(theta, last):
    """For the alarm: how far the gauges wander on their own until the day `last`, with the other settings kept."""
    y = model.anomalies().loc[:last].to_numpy()
    settings, score, found = best(
        y, theta | dict(drift_size=1.5, drift_memory=1000.0), fixed=theta
    )
    return dict(
        settings=settings,
        score=score,
        score_without=float(model.filter(model.coast(theta), y).score),
        rounds=int(found.nit),
        why=str(found.message),
    )


if __name__ == "__main__":
    shared = [
        "north",
        "south",
        "stand",
        "no_still",
        "no_own",
        "scaled",
        "shuffled_north",
        "shuffled_south",
        "shuffled_stand",
    ]
    names = [
        *(f"{kind}_{i}" for kind in shared for i in range(2)),
        *(f"alone{g}" for g in range(len(model.KM))),
    ]
    with ProcessPoolExecutor(4) as pool:
        found = dict(pool.map(case, names))
    pick = {
        kind: max(
            (found[f"{kind}_{i}"] for i in range(2)), key=lambda one: one["score"]
        )
        for kind in shared
    }
    pick |= {name: one for name, one in found.items() if name.startswith("alone")}
    # standing still is one of the things that "only south" allows, so its best settings are a third start
    y, noise = (
        model.anomalies().loc[: model.LAST_FIT_DAY].to_numpy(),
        dict(noise=model.FIRST_GUESS["noise"]),
    )
    theta, score, last = best(
        y, pick["stand"]["settings"], fixed=noise, limits=(-6.0, 0.0)
    )
    if score > pick["south"]["score"]:
        pick["south"] = dict(
            settings=theta, score=score, rounds=int(last.nit), why=str(last.message)
        )
    pick["north"]["bars"] = error_bars(y, pick["north"]["settings"])
    pick["drift"], pick["drift_all"] = (
        drift(pick["north"]["settings"], last) for last in (model.LAST_FIT_DAY, None)
    )
    pick["both_starts"] = {
        kind: [found[f"{kind}_{i}"]["score"] for i in range(2)] for kind in shared
    }
    (model.HERE / "fits/settings.json").write_text(json.dumps(pick, indent=1) + "\n")
