"""Two questions asked over and over: how much to share, and what the buoys give back to the height.

    pixi run dvc repro reports/gp-many-functions/dvc.yaml:sweeps

- `fits/ratio.npz`: the temperature map for a row of fixed ratios (°C per cm of height), the rest fitted.
- `fits/one_satellite.csv`: keep one satellite, and predict the readings of the others near a buoy, with
  and without the currents. The settings come from that satellite and the buoys alone. The maps of one of
  them are in `fits/one_satellite.npz`.
"""

import numpy as np
import pandas as pd
from fit import everything
from model import (
    HERE,
    NAMES,
    NOON,
    START,
    Buoys,
    fit_sea,
    given_heights,
    readings,
    rows,
    stack,
    to_km,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


RATIOS = np.arange(*CONFIG["ratios"])
NEAR_KM, NEAR_DAYS = CONFIG["near_km"], CONFIG["near_days"]
SHOWN = CONFIG["shown"]  # the satellite whose maps are drawn


def ratio_sweep():
    model, buoys, grid, level = everything()
    n, m = len(buoys), len(grid)
    everyone, on_map = np.ones(3 * n, bool), np.arange(3 * n, 3 * n + m)
    kept, p = dict(ratio=RATIOS, score=[], own=[]), START.copy()
    for ratio in RATIOS:
        p[NAMES.index("ratio")] = np.log(max(ratio, 1e-6))
        p, score = model.fit((1, 1), everyone, p, fixed=("ratio",))
        mean, var, _ = model.predict(p, (1, 1), everyone, on_map)
        kept["score"].append(score)
        kept["own"].append(np.exp(p[NAMES.index("own")]))
        kept.setdefault("map", []).append(mean + level[1])
        kept.setdefault("sd", []).append(np.sqrt(var))
        kept.setdefault("error", []).append(
            np.sqrt(np.mean((mean + level[1] - grid["temp_c"]) ** 2))
        )
    np.savez_compressed(
        HERE / "fits/ratio.npz",
        **{key: np.array(value, np.float32) for key, value in kept.items()},
    )
    print(
        pd.DataFrame({key: kept[key] for key in ("ratio", "score", "own", "error")})
        .round(3)
        .to_string()
    )


def one_satellite():
    heights, buoys = readings()
    grid = pd.read_csv(HERE / "data/temperature.csv")
    at = to_km(heights["lon"].to_numpy(), heights["lat"].to_numpy())
    drifts = to_km(buoys["lon"].to_numpy(), buoys["lat"].to_numpy())
    gap = np.hypot(*np.moveaxis(at[:, None] - drifts[None], -1, 0))
    near = (
        (gap < NEAR_KM)
        & (
            np.abs(heights["day"].to_numpy()[:, None] - buoys["day"].to_numpy()[None])
            < NEAR_DAYS
        )
    ).any(1)
    where = [buoys["lon"], buoys["lat"], buoys["day"]]
    y = np.concatenate([buoys["east_ms"], buoys["north_ms"]])
    n, table = len(buoys), []
    for one in sorted(heights["satellite"].unique()):
        own, others = (
            heights[heights["satellite"] == one],
            heights[(heights["satellite"] != one) & near],
        )
        new = stack(
            rows(*where, "east"),
            rows(*where, "north"),
            rows(others["lon"], others["lat"], others["day"], "height"),
            rows(grid["lon"], grid["lat"], NOON, "height"),
        )
        # every setting comes from this satellite and the buoys: the other six are only there to score
        part, level = (
            rows(own["lon"], own["lat"], own["day"], "height"),
            own["height_cm"].mean(),
        )
        sea, _ = fit_sea(part, own["height_cm"].to_numpy() - level)
        mean, cov, var = given_heights(
            part, own["height_cm"].to_numpy() - level, new, sea, np.arange(2 * n)
        )
        kind = np.concatenate(
            [np.repeat(["east", "north"], n), np.repeat("height", len(var) - 2 * n)]
        )
        model, everyone = (
            Buoys(mean, cov, var, kind, new["at"], new["day"], y),
            np.ones(2 * n, bool),
        )
        better, var_better, _ = model.predict(
            model.fit((0, 1), everyone)[0], (0, 1), everyone
        )
        sd = np.sqrt(var_better)
        test = slice(2 * n, 2 * n + len(others))
        truth = others["height_cm"].to_numpy() - level
        table.append(
            dict(
                satellite=one,
                readings=len(own),
                tested=len(others),
                without=np.sqrt(np.mean((truth - mean[test]) ** 2)),
                with_buoys=np.sqrt(np.mean((truth - better[test]) ** 2)),
                cm=sea[0],
                km=sea[1],
                days=sea[2],
            )
        )
        if one == SHOWN:
            end = 2 * n + len(others)
            np.savez_compressed(
                HERE / "fits/one_satellite.npz",
                **{
                    key: value.astype(np.float32)
                    for key, value in dict(
                        without=mean[end:] + level,
                        without_sd=np.sqrt(var[end:]),
                        with_buoys=better[end:] + level,
                        with_buoys_sd=sd[end:],
                    ).items()
                },
            )
    table = pd.DataFrame(table)
    table.to_csv(HERE / "fits/one_satellite.csv", index=False, float_format="%.4g")
    print(table.round(1).to_string())


if __name__ == "__main__":
    ratio_sweep()
    one_satellite()
