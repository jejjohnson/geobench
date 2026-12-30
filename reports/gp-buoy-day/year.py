"""The whole year with all its readings: the slow sea, the day and the rest, and how much each day warms the water.

    pixi run dvc repro reports/gp-buoy-day/dvc.yaml:year

Writes `fits/year.npz` (two weeks of June and the mean summer day), `fits/warming.csv` and `fits/timing.json`.
"""

import json
import time

import jax
import numpy as np
import pandas as pd
from hide import smooth, spread_of_change
from model import (
    DAY,
    HERE,
    JUNE,
    LONGITUDE,
    SATELLITE,
    SUNRISE,
    both_ways,
    parts,
    read,
    solar_steps,
)


if __name__ == "__main__":
    table = read()
    water = table["water"].to_numpy()
    seen = np.isfinite(water)
    y = water - water[seen].mean()
    theta = json.loads((HERE / "fits/settings.json").read_text(encoding="utf-8"))[
        "page"
    ]["theta"]
    listen = jax.jit(lambda y, seen: both_ways(theta, "page", y, seen))
    seconds = []
    for _ in range(4):  # the first call compiles
        begin = time.perf_counter()
        m, S = jax.block_until_ready(listen(y, seen))
        seconds.append(time.perf_counter() - begin)
    m, S = np.asarray(m), np.asarray(S)
    slow, turning, rest = parts(theta)

    two = np.flatnonzero((table.index >= JUNE[0]) & (table.index < JUNE[1]))[::3]
    out = {
        name: m[two] @ h
        for name, h in (("slow", slow), ("day", turning), ("rest", rest))
    }
    out |= {
        f"{name}_bar": np.sqrt(np.einsum("d, kde, e -> k", h, S[two], h))
        for name, h in (("slow", slow), ("day", turning))
    }
    out["slow"] = out["slow"] + water[seen].mean()

    # the mean day of June, July and August, in bins of 20 minutes of solar time
    summer = np.isin(table.index.month, [6, 7, 8])
    without = (
        water
        - pd.Series(water)
        .rolling(DAY + 1, center=True, min_periods=100)
        .mean()
        .to_numpy()
    )
    solar = (np.arange(len(water)) * 24 / DAY + LONGITUDE / 15) % 24
    out["mean_day"] = np.array(
        [np.nanmean(without[summer & (np.floor(solar * 3) == k)]) for k in range(72)]
    )
    np.savez_compressed(HERE / "fits/year.npz", **out)

    late = solar_steps(SATELLITE)
    early = solar_steps(SUNRISE)[: len(late)]
    around = smooth(water)
    wind = table["wind"].to_numpy()
    days = pd.DataFrame(index=pd.Index(table.index[early].date, name="date"))
    days["wind"] = [np.nanmean(wind[a : a + 60]) for a in early]  # 06:30 to 16:30
    days["measured"] = around[late] - around[early]
    days["day"] = (m[late] - m[early]) @ turning
    days["day_bar"] = spread_of_change(theta, "page", y, seen, turning, early, late)
    days["rest"] = (m[late] - m[early]) @ rest
    days.round(4).to_csv(HERE / "fits/warming.csv")
    (HERE / "fits/timing.json").write_text(
        json.dumps(
            dict(
                first=seconds[0], again=min(seconds[1:]), steps=len(y), state=m.shape[1]
            )
        ),
        encoding="utf-8",
    )

    print("seconds", np.round(seconds, 2))
    print(
        days.groupby(pd.to_datetime(days.index).month)[
            ["measured", "day", "rest", "day_bar"]
        ]
        .mean()
        .round(3)
        .to_string()
    )
    print(
        days.groupby(pd.cut(days["wind"], [0, 3, 5, 7, 20]))[
            ["measured", "day", "rest"]
        ]
        .agg(["mean", "count"])
        .round(3)
        .to_string()
    )
    waves = np.abs(np.fft.rfft(out["mean_day"])) / 36
    print("cosines of the mean summer day", waves[1:7].round(3))
