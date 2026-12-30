"""Nine models of eight days, scored on the infrared that they never saw, and the maps of 21 March.

    pixi run dvc repro reports/gp-linear-observations/dvc.yaml:fit

- `scores.csv`: the settings and the scores of every model on every day.
- `edge.csv`: the last model with the edge known less and less well, 21 March.
- `maps.npz`: mean, error bar and strength of the front for four models, 21 March, on the infrared's grid.
- `line.npz`: the same along a line from the ice to the warm water, with the slope along it.
"""

import os

from geobench.tutorials.settings import read_settings


os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one fit a core

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from calibrate import SCORED
from model import (
    BOX,
    HERE,
    ICE_CELL,
    MODELS,
    NEAR_ICE,
    NEAR_PIXEL,
    Day,
    Sea,
    length_of_slope,
    tables,
    to_km,
)
from scipy.spatial import cKDTree


CONFIG = read_settings(__file__)


SHOWN = CONFIG["shown"]
ON_PAGE = ("points", "averages", "averages_edge", "averages_edge_measured")
LINE_NORTH = CONFIG["line_north"]  # km: the line runs east along this, from the ice
LINE_EAST = np.arange(*CONFIG["line_east"])
EDGE_SDS = CONFIG["edge_sds"]
STEEPEST = CONFIG[
    "steepest"
]  # the front: the tenth of the places where the infrared changes fastest


def groups(day):
    """Which hidden readings count for which score."""
    near = day.to_pixel < NEAR_PIXEL
    steep = np.linalg.norm(day.slope_seen(), axis=1)
    front = near & (np.nan_to_num(steep) > np.nanquantile(steep[near], STEEPEST))
    return dict(
        all=np.ones(len(day.s), bool), ice=day.to_ice < NEAR_ICE, near=near, front=front
    ), steep


def score(sea, day, parts, steep):
    mean, sd = sea.predict(day.s)
    wrong = mean - day.t
    row = {}
    for part, here in parts.items():
        if here.any():
            row |= {
                f"n_{part}": here.sum(),
                f"rms_{part}": np.sqrt(np.mean(wrong[here] ** 2)),
                f"inside_{part}": np.mean(np.abs(wrong[here]) < 2 * sd[here]),
            }
    front = parts["front"]
    row["slope_front"] = np.median(length_of_slope(*sea.slope(day.s[front])))
    row["slope_front_seen"] = np.median(steep[front])
    return row


def measured_errors(d):
    row = pd.read_csv(HERE / "fits/shared.csv").set_index("day").loc[d]
    return tuple(row[["size", "width_km", "noise", "edge_sd"]])


def one(job):
    d, name = job
    day = Day(tables(), d)
    if MODELS[name][1] and not len(day.edge):
        return None
    sea = Sea(day.x, day.y, day.edge, name, measured_errors(d)).fit()
    size, wide = sea.settings[:2]
    noise = sea.settings[2] if len(sea.settings) > 2 else np.nan
    return dict(
        day=d,
        model=name,
        pixels=len(day.x),
        edge_points=len(day.edge),
        size=size,
        width_km=wide,
        noise=noise,
        mean=sea.mean,
        log_score=sea.score,
    ) | score(sea, day, *groups(day)), sea


def one_edge(job):
    """The last model with `sd` as the error of the edge (`None`: no edge)."""
    sd, settings = job
    day = Day(tables(), SHOWN)
    sea = Sea(
        day.x,
        day.y,
        day.edge,
        "averages_shared" if sd is None else ON_PAGE[-1],
        measured_errors(SHOWN),
        edge_sd=sd,
    )
    sea.p, sea.settings = np.log(settings), settings
    sea.L, sea.white, sea.ones, sea.mean, sea.score = sea.solve(sea.p)
    mean, band = sea.predict(line())
    return (
        dict(edge_sd=np.inf if sd is None else sd) | score(sea, day, *groups(day)),
        mean,
        band,
    )


def line():
    return np.stack([LINE_EAST, np.full(len(LINE_EAST), LINE_NORTH)], -1)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        done = [
            r
            for r in pool.map(one, [(d, name) for d in SCORED for name in MODELS])
            if r
        ]
        scores = pd.DataFrame([row for row, _ in done])
        scores.round(4).to_csv(HERE / "fits/scores.csv", index=False)
        seas = {row["model"]: sea for row, sea in done if row["day"] == SHOWN}
        edges = list(
            pool.map(
                one_edge, [(sd, seas[ON_PAGE[-1]].settings) for sd in (*EDGE_SDS, None)]
            )
        )
    pd.DataFrame([row for row, _, _ in edges]).round(4).to_csv(
        HERE / "fits/edge.csv", index=False
    )

    day = Day(tables(), SHOWN)
    west, east, south, north = BOX
    lon, lat = np.meshgrid(
        np.arange(west + 0.05, east, 0.1), np.arange(south + 0.05, north, 0.1)
    )
    lon, lat = lon.ravel(), lat.ravel()
    at = to_km(lon, lat)
    wet = cKDTree(np.r_[day.ice, day.land]).query(at)[0] >= ICE_CELL
    lon, lat, at = lon[wet], lat[wet], at[wet]
    maps = dict(lon=lon, lat=lat)
    along = dict(
        east=LINE_EAST,
        edge_sd=[row["edge_sd"] for row, _, _ in edges],
        edge_mean=[m for _, m, _ in edges],
        edge_band=[s for _, _, s in edges],
    )
    for name in ON_PAGE:
        sea = seas[name]
        mean, sd = sea.predict(at)
        maps |= {
            f"{name}_mean": mean,
            f"{name}_sd": sd,
            f"{name}_front": length_of_slope(*sea.slope(at), draws=100).mean(0),
        }
        mean, sd = sea.predict(line())
        slope, cov = sea.slope(line())
        along |= {
            f"{name}_mean": mean,
            f"{name}_sd": sd,
            f"{name}_slope": slope[:, 0],
            f"{name}_slope_sd": np.sqrt(cov[:, 0, 0]),
        }
    maps["settings"] = [[*seas[name].settings[:2], seas[name].mean] for name in ON_PAGE]
    np.savez_compressed(
        HERE / "fits/maps.npz",
        **{key: np.asarray(v, np.float32) for key, v in maps.items()},
    )
    np.savez_compressed(
        HERE / "fits/line.npz",
        **{key: np.asarray(v, float) for key, v in along.items()},
    )
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(
            scores.drop(columns=[c for c in scores if c.startswith("n_")])
            .round(3)
            .to_string()
        )
        print(pd.read_csv(HERE / "fits/edge.csv").to_string())
