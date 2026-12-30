"""Fit the sum to the whole record, take it apart, and see what each part is worth.

Writes `fits/settings.json`, `fits/cost.json`, `fits/parts.npz` (every part from 1 December 2014 to 30 June 2015),
`fits/bars.json` (the error bars), `fits/case.csv` (one day and place, next to the usual way), `fits/spread.csv`
(the spread at every longitude), `fits/alternatives.csv` (the score of other sums) and `fits/power.npz` (what the
model says about each wave, and what the record has).
"""

import datetime as dt
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from model import (
    CHAIN,
    FIRST,
    HERE,
    NOISE,
    PARTS,
    PRODUCT,
    START,
    WAVES,
    anomalies,
    boxes,
    fit,
    gather,
    read,
    readings,
    score,
    total,
    whole_score,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


ALL = tuple(PARTS)
MARCH = [(dt.date(2015, 3, d) - FIRST).days for d in range(1, 32)]
WINDOW = slice(*((dt.date(*day) - FIRST).days for day in CONFIG["window"]))


def start(*parts, extra=None):
    """Where the fit of another sum starts."""
    return (
        {name: v for part in parts for name, v in PARTS[part].items()}
        | (extra or {})
        | {NOISE: START[NOISE]}
    )


OTHERS = {
    "one product": start(extra=PRODUCT),
    "simple red noise and the three waves": start(*WAVES, extra=CHAIN),
    "simple red noise, the three waves and the slow part": start(
        *WAVES, "slow", extra=CHAIN
    ),
    "only the red noise": start("red"),
    **{
        f"without {part}": start(*(p for p in ALL if p != part))
        for part in ("mjo", "kelvin", "rossby", "slow")
    },
}


def one(name):
    gathered = gather(anomalies(readings()))
    settings, found = fit(gathered, OTHERS[name])
    keep = {
        k: round(settings.get(k, np.nan), 3)
        for k in ("mjo", "mjo_waves", "mjo_period", "speed")
    }
    return dict(
        model=name,
        settings=len(settings),
        score=score(settings, gathered),
        **keep,
        converged=found.success,
    )


def ratio(s, gathered):
    """The power in the record over the power in the model, for 31 numbers of waves and bands of frequency."""
    power, count, m, w = gathered
    a, edges = (
        total(s, m, w, count),
        np.r_[0, 1 / np.array([200, 96, 48, 30, 20, 12, 8, 5, 3.5, 2.5, 2.0])],
    )
    band, out = (
        np.clip(np.searchsorted(edges, w[:, 0], side="right") - 1, 0, 10),
        np.empty((11, 31)),
    )
    for b in range(11):
        for j, waves in enumerate(range(-15, 16)):
            here = (band[:, None] == b) & (m == waves)
            out[b, j] = np.sum((count * power / a)[here]) / np.sum(
                (count + 0 * m)[here]
            )
    return out


if __name__ == "__main__":
    raw = readings()
    Y = anomalies(raw)
    gathered = gather(Y)
    begin = time.perf_counter()
    settings, found = fit(gathered)
    cost = dict(fit_seconds=time.perf_counter() - begin, scores=int(found.nfev))
    for name, once in (
        ("score_all_waves", lambda: whole_score(settings, Y)),
        ("score_gathered", lambda: score(settings, gathered)),
        ("parts", lambda: read(settings, Y)),
    ):
        begin = time.perf_counter()
        [once() for _ in range(3)]
        cost[name] = (time.perf_counter() - begin) / 3
    means, bars, trade = read(settings, Y)
    usual = boxes(Y)
    left = Y - sum(means.values())

    folder = HERE / "fits"
    folder.mkdir(exist_ok=True)
    best = dict(
        score=score(settings, gathered),
        score_all_waves=whole_score(settings, Y),
        message=found.message,
        spread=float(Y.std()),
    )
    (folder / "settings.json").write_text(
        json.dumps(dict(settings=settings, **best), indent=1)
    )
    (folder / "cost.json").write_text(json.dumps(cost, indent=1))
    (folder / "bars.json").write_text(
        json.dumps(
            dict(
                bars=bars,
                trade=trade,
                spread={k: float(v.std()) for k, v in means.items()},
                spread_boxes={k: float(v.std()) for k, v in usual.items()},
                same={
                    k: float(np.corrcoef(means[k].ravel(), usual[k].ravel())[0, 1])
                    for k in WAVES
                },
            ),
            indent=1,
        )
    )
    # the place and day of March 2015 with the strongest MJO
    march = np.abs(means["mjo"][MARCH])
    day, box = np.unravel_index(march.argmax(), march.shape)
    n = MARCH[day]
    rows = [
        dict(
            part=k,
            gp=means[k][n, box],
            bar=bars[k],
            boxes=usual[k][n, box] if k in usual else np.nan,
        )
        for k in ALL
    ]
    rows += [
        dict(part=NOISE, gp=left[n, box]),
        dict(part="reading", gp=Y[n, box], boxes=Y[n, box]),
    ]
    pd.DataFrame(rows).assign(
        day=str(FIRST + dt.timedelta(n)), lon=3 * box + 1.5
    ).to_csv(folder / "case.csv", index=False, float_format="%.3f")
    spread = dict(
        lon=3 * np.arange(120) + 1.5,
        reading=Y.std(axis=0),
        model=np.sqrt(
            np.mean(
                total(settings, gathered[2], gathered[3], gathered[1]) * gathered[1]
            )
            / gathered[1].mean()
        ),
    )
    pd.DataFrame(spread).to_csv(folder / "spread.csv", index=False, float_format="%.2f")
    small = lambda x: x[WINDOW].astype(np.float32)  # noqa: E731
    np.savez_compressed(
        folder / "parts.npz",
        y=small(Y),
        **{k: small(v) for k, v in means.items()},
        **{f"box_{k}": small(v) for k, v in usual.items()},
    )
    np.savez_compressed(folder / "power.npz", ratio=ratio(settings, gathered))

    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame(
            list(pool.map(one, sorted(OTHERS, key=lambda k: -len(OTHERS[k]))))
        )
    mine = dict(
        model="all five",
        settings=len(settings),
        score=best["score"],
        **{
            k: round(settings[k], 3)
            for k in ("mjo", "mjo_waves", "mjo_period", "speed")
        },
        converged=found.success,
    )
    table = (
        pd.concat([table, pd.DataFrame([mine])])
        .assign(behind=lambda t: best["score"] - t["score"])
        .sort_values("behind")
    )
    table.to_csv(folder / "alternatives.csv", index=False, float_format="%.3f")
    print(table.to_string(), cost, bars, trade, sep="\n")
