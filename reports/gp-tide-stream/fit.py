"""Fit the settings to the first ten days of March 2011 at one recorder, with and without ripples.

    pixi run dvc repro reports/gp-tide-stream/dvc.yaml:fit

Writes `fits/settings.csv` (each setting with its first guess, its best value and one error bar of its logarithm),
`fits/static.csv` (does a surprise look like the one before it?) and `fits/settle.csv` (the error bar of a forecast
against the time since the recorder was switched on). The two settings of the tsunami are fitted to the 12 hours
after the alarm of 11 March at the same recorder; the other 18 recorders are never used for a fit.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from model import (
    BIG,
    FIRST_GUESS,
    FIRST_WAVE,
    HERE,
    HOUR,
    OLDER,
    QUIET,
    STATION,
    STEP,
    alarm,
    listen,
    move,
    readings,
    score,
    sea,
    sweep,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


START = (
    CONFIG["start_days"] * 24 * HOUR
)  # the first two days are for learning the tide, not for the correlation of the surprises
LAGS = list(CONFIG["lags"])  # readings
AHEAD = list(CONFIG["ahead"])  # hours
DAYS = CONFIG["days"]  # how long to follow the error bars
WAVE_HOURS = CONFIG["wave_hours"]
RISE = CONFIG["rise"]  # stop when a step gains less than this in log evidence


def quiet(settings):
    """The score of the ten quiet days, and the surprises in error bars."""
    y = readings()[1][readings()[0].index(STATION), :QUIET]
    model = sea(**settings)
    plan = sweep(model, np.isfinite(y))
    _, surprise = listen(model, plan, y)
    return score(model, plan, surprise, np.isfinite(y))[0], surprise[0] / np.sqrt(
        plan["S"]
    )


def quiet_score(settings):
    return quiet(settings)[0]


def newton(run, guess, pool, step=0.02, turns=40):
    """Climb in the logarithms of the settings with finite differences: the best ones and their error bars."""
    names, x = list(guess), np.log(list(guess.values()))
    n, I = len(x), np.eye(len(x)) * step
    pairs = [(i, j) for i in range(n) for j in range(i)]

    def scores(points):
        return np.array(
            list(
                pool.map(
                    run,
                    [dict(zip(names, np.exp(p).tolist(), strict=True)) for p in points],
                )
            )
        )

    for _ in range(turns):
        values = scores([x, *(x + I), *(x - I), *(x + I[i] + I[j] for i, j in pairs)])
        here, up, down, both = (
            values[0],
            values[1 : n + 1],
            values[n + 1 : 2 * n + 1],
            values[2 * n + 1 :],
        )
        slope = (up - down) / (2 * step)
        bend = np.diag((up + down - 2 * here) / step**2)
        for (i, j), value in zip(pairs, both, strict=True):
            bend[i, j] = bend[j, i] = (value - up[i] - up[j] + here) / step**2
        size, axes = np.linalg.eigh(-bend)
        move_by = np.clip(
            axes @ ((axes.T @ slope) / np.maximum(np.abs(size), 1)), -0.7, 0.7
        )
        tried = scores([x + part * move_by for part in (1, 0.5, 0.25, 0.05)])
        if tried.max() < here + RISE:
            break
        x = x + (1, 0.5, 0.25, 0.05)[int(tried.argmax())] * move_by
        print(round(tried.max(), 1), np.exp(x).round(4).tolist(), flush=True)
    return (
        dict(zip(names, np.exp(x).tolist(), strict=True)),
        np.sqrt(np.diag(np.linalg.inv(-bend))),
        here,
    )


def ring_time(settings):
    """The reading that rings at the page's recorder on 11 March, more than two hours after the earthquake."""
    y = readings()[1][readings()[0].index(STATION), : 256 * HOUR]
    model = sea(**settings)
    plan = sweep(model, np.isfinite(y))
    means, surprise = listen(model, plan, y)
    rings = np.flatnonzero(alarm(surprise / np.sqrt(plan["S"]))[2][0])
    return rings[rings > (BIG + 2) * HOUR][0], means[0]


class Wave:
    """The score of the 12 hours after the alarm, if the wave gets its own two numbers."""

    def __init__(self, settings):
        self.settings = settings
        ring, means = ring_time(settings)
        self.start = ring - OLDER
        self.mean = means[self.start]
        self.y = readings()[1][
            readings()[0].index(STATION),
            self.start + 1 : self.start + 1 + WAVE_HOURS * HOUR,
        ]
        self.cov = sweep(sea(**settings), np.ones(self.start + 1, bool))["P"]

    def __call__(self, wave):
        model = sea(**self.settings, **wave)
        P, D = model["P"].copy(), len(self.mean)
        P[:D, :D] = self.cov
        use = np.isfinite(self.y)
        plan = sweep(model, use, note=P)
        _, surprise = listen(
            model, plan, self.y, np.append(self.mean, np.zeros(len(P) - D))
        )
        return score(model, plan, surprise, use)[0]


def settle(settings):
    """The error bar of the tide, some hours ahead, after each reading. No reading is needed for this."""
    model, ahead = sea(**settings), []
    ways = [move(model, hours) for hours in AHEAD]
    ks = np.unique(np.round(np.geomspace(1, DAYS * 24 * HOUR, 120)).astype(int))
    P, last = None, 0
    for k in ks:
        plan = sweep(model, np.ones(k - last, bool), note=P)
        P, last = plan["P"], k
        errors = [
            np.sqrt(model["tide"] @ (A @ P @ A.T + Q) @ model["tide"]) for A, Q in ways
        ]
        ahead.append(
            [
                k,
                k * STEP,
                *errors,
                model["tide"] @ plan["gains"][-1],
                np.sqrt(plan["S"][-1]),
            ]
        )
    return pd.DataFrame(
        ahead,
        columns=[
            "readings",
            "hours",
            "ahead_10min_cm",
            "ahead_1h_cm",
            "ahead_6h_cm",
            "gain",
            "surprise_cm",
        ],
    )


if __name__ == "__main__":
    (HERE / "fits").mkdir(exist_ok=True)
    plain = {name: value for name, value in FIRST_GUESS.items() if "ripple" not in name}
    rows, static = [], {"lag": LAGS}
    with ProcessPoolExecutor() as pool:
        for label, guess in (("without ripples", plain), ("with ripples", FIRST_GUESS)):
            best, error, top = newton(quiet_score, guess, pool)
            rows += [
                (label, name, guess[name], best[name], bar, top)
                for name, bar in zip(best, error, strict=True)
            ]
            for kind, settings in (("first guess", guess), ("best", best)):
                e = quiet(settings)[1][START:]
                static[f"{label}, {kind}"] = [
                    np.corrcoef(e[:-lag], e[lag:])[0, 1] for lag in LAGS
                ]
        wave, error, top = newton(Wave(best), FIRST_WAVE, pool)
    rows += [
        ("the wave", name, FIRST_WAVE[name], wave[name], bar, top)
        for name, bar in zip(wave, error, strict=True)
    ]
    pd.DataFrame(
        rows, columns=["model", "setting", "first_guess", "best", "log_error", "score"]
    ).to_csv(HERE / "fits/settings.csv", index=False)
    pd.DataFrame(static).to_csv(HERE / "fits/static.csv", index=False)
    settle(best).to_csv(HERE / "fits/settle.csv", index=False)
