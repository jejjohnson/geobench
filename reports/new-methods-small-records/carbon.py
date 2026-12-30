"""The pressure of carbon dioxide in the sea off Bermuda, from what a bottle of water holds.

pixi run dvc repro reports/new-methods-small-records/dvc.yaml:carbon
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from geobench.tutorials.benches import judge, period_of, score, write_bench
from geobench.tutorials.globe import local_map
from geobench.tutorials.runs import rms
from geobench.tutorials.sea import carbon_constants, carbonate_system
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = read_settings(__file__)
DAY = pd.Timedelta("1D")


def matched():
    """One row for each cruise whose surface water an instrument read on the same day."""
    bottles = pd.read_csv(HERE / "data/bottles.csv", parse_dates=["time"]).dropna()
    away = np.linalg.norm(
        local_map(
            bottles.lat, bottles.lon, read_settings(HERE / "fetch_data.py")["station"]
        ),
        axis=-1,
    )
    near = bottles[away < CONFIG["near"]]
    pressures = pd.read_csv(HERE / "data/pressures.csv", parse_dates=["time"])
    rows = []
    for _, water in near.groupby(near.time.dt.floor("D")):
        time = water.time.mean()
        beside = pressures[(pressures.time - time).abs() < CONFIG["apart"] * DAY]
        if len(beside):
            rows.append(
                dict(
                    time=time,
                    source=beside.source.iloc[0],
                    read=beside.pressure.mean(),
                    warmer=beside.temperature.mean() - water.temperature.mean(),
                    **water[["temperature", "salinity", "carbon", "alkalinity"]].mean(),
                )
            )
    return pd.DataFrame(rows)


def main():
    cruises = matched()
    split = period_of(cruises.time.dt.year, CONFIG["periods"])
    cruises, split = cruises[split > 0], split[split > 0]
    read = cruises.read.to_numpy()

    # no number here is fitted to a pressure
    water = carbon_constants(
        cruises.temperature.to_numpy(), cruises.salinity.to_numpy()
    )
    alone = dataclasses.replace(water, borate=0 * water.borate, water=0 * water.water)
    held = [1e-6 * cruises[name].to_numpy() for name in ("carbon", "alkalinity")]
    says = {
        name: 1e6 * carbonate_system(*held, constants)[1]
        for name, constants in dict(chemistry=water, no_borate=alone).items()
    }

    # the rival: ln p = a + b T + c t, fitted to the other periods
    years = (cruises.time - cruises.time.min()) / DAY / 365.25
    table = np.column_stack([np.ones(len(read)), cruises.temperature, years])
    says["warmth"] = np.empty_like(read)
    for k in np.unique(split):
        out = split == k
        slopes = np.linalg.lstsq(table[~out], np.log(read[~out]), rcond=None)[0]
        says["warmth"][out] = np.exp(table[out] @ slopes)

    source = cruises.source.to_numpy()
    misses = {name: value - read for name, value in says.items()}
    metrics = score(misses, dict(all=read > 0), split)
    for part in ("mooring", "ship"):
        inside = source == part
        metrics[f"{part}.cells"] = float(inside.sum())
        metrics |= {
            f"{name}.{part}.rmse": rms(miss[inside]) for name, miss in misses.items()
        }
    metrics |= {f"{name}.all.bias": float(miss.mean()) for name, miss in misses.items()}
    metrics |= judge(metrics, CONFIG, len(CONFIG["periods"]))
    metrics |= dict(
        cruises=float(len(read)),
        read_least=float(read.min()),
        read_most=float(read.max()),
        instrument_warmer=float(cruises.warmer.mean()),
    )
    curves = [
        dict(
            name=f"{time:%d %B %Y}, {place}",
            read=round(value, 2),
            says={name: round(float(said[k]), 2) for name, said in says.items()},
        )
        for k, (time, place, value) in enumerate(
            zip(cruises.time, source, read.tolist(), strict=True)
        )
    ]
    write_bench(ROOT, CONFIG["bench"], metrics, curves)


if __name__ == "__main__":
    main()
