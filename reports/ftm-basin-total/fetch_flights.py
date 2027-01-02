"""Writes `data/flights.json`: where a plane flew over the New Mexico part of the Permian
in six campaigns, and every plume it saw. Not a stage: the catalogue grows. It is called
with the folder of zenodo.org/records/17862304 (Cusworth and others, 2026), which has the
true outlines and the whole list of plumes of spring 2024."""

import json
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.optimize import brentq
from wide import DEGREE, HERE

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SOUTH, NORTH, WEST, EAST = CONFIG["box"]
AROUND = DEGREE * np.cos(np.radians((SOUTH + NORTH) / 2))  # km in a degree of longitude


def ask(path, **words):
    time.sleep(CONFIG["wait"])
    return download(f"{CONFIG['api']}/{path}?{urllib.parse.urlencode(words, True)}")


def catalogue():
    """Every strip and every plume of the box that the catalogue has."""
    box, size = [WEST, SOUTH, EAST, NORTH], CONFIG["page"]
    strips, lines = [], []
    while True:
        words = dict(limit=size, offset=len(strips), bbox=box)
        part = json.loads(ask("catalog/scenes/annotated", **words))["items"]
        strips += part
        if len(part) < size:
            break
    while True:
        words = dict(limit=size, offset=max(len(lines) - 1, 0), bbox=box)
        part = ask("catalog/plume-csv", plume_gas="CH4", **words).decode().splitlines()
        lines += part[bool(lines) :]
        if len(part) <= size:
            break
    (HERE / "raw/strips.json").write_text(json.dumps(strips))
    (HERE / "raw/plumes.csv").write_text("\n".join(lines) + "\n")


def outline(bounds):
    """The strip inside its bounds: a straight one of a known width, which ran from the
    south-west to the north-east if it ran aslant. The catalogue has only the bounds."""
    west, south, east, north = bounds
    wide, tall, side = (east - west) * AROUND, (north - south) * DEGREE, CONFIG["swath"]

    def miss(t):
        s, c = np.sin(t), np.cos(t)
        return (wide - side * c) * c - (tall - side * s) * s

    grid = np.linspace(0, np.pi / 2, 181)
    found = []
    for a, b in zip(grid[:-1], grid[1:], strict=True):
        if np.sign(miss(a)) != np.sign(miss(b)):
            t = brentq(miss, a, b)
            s, c = np.sin(t), np.cos(t)
            long = (wide - side * c) / s if s > 0.5 else (tall - side * s) / c
            found.append((long, t))
    long, t = max(found, default=(max(wide, tall), 0.0 if tall > wide else np.pi / 2))
    along = np.array([np.sin(t), np.cos(t)]) * long / 2
    across = np.array([np.cos(t), -np.sin(t)]) * side / 2
    middle = np.array([(west + east) / 2, (south + north) / 2])
    corners = (along + across, along - across, -along - across, -along + across)
    return [(middle + c / [AROUND, DEGREE]).round(4).tolist() for c in corners]


def true_outlines(folder):
    """The published strips of spring 2024 by their id, with outlines to about 50 m."""
    (path,) = folder.glob("scenes_*.geojson")
    out = {}
    for f in json.loads(path.read_text())["features"]:
        shape = shapely.geometry.shape(f["geometry"]).buffer(0)
        if shape.geom_type == "MultiPolygon":
            shape = max(shape.geoms, key=lambda g: g.area)
        shape = shapely.simplify(shape, 0.0005)
        shape = np.round(shape.exterior.coords[:-1], 4).tolist()
        name, time = (f["properties"][k] for k in ("scene_id", "timestamp"))
        out[f["properties"]["id"]] = dict(name=name, time=time, true=shape)
    return out


def table(plumes):
    """The columns of a list of plumes that we use; a missing rate is null."""
    names = dict(
        id="plume_id",
        time="datetime",
        lat="plume_latitude",
        lon="plume_longitude",
        rate="emission_auto",
        doubt="emission_uncertainty_auto",
        wind="wind_speed_avg_auto",
        mass="ime",
        kind="ipcc_sector",
    )
    out = {}
    for k, name in names.items():
        if name in plumes:
            held = plumes[name]
            if held.dtype == float:
                held = held.round(5)
            out[k] = held.astype(object).where(held.notna(), None).tolist()
    return out


def main(folder):
    (HERE / "raw").mkdir(exist_ok=True)
    if not (HERE / "raw/strips.json").exists():
        catalogue()
    strips = json.loads((HERE / "raw/strips.json").read_text())
    strips = [s for s in strips if s["instrument"] == CONFIG["instrument"]]
    plumes = pd.read_csv(HERE / "raw/plumes.csv")
    plumes = plumes[plumes.instrument == CONFIG["instrument"]]
    known = true_outlines(folder)
    out = dict(campaigns={})
    for name, months in CONFIG["campaigns"].items():
        mine = [s for s in strips if s["timestamp"][:7] in months]
        out["campaigns"][name] = dict(
            strips=[
                dict(
                    name=s["name"],
                    time=s["timestamp"],
                    drawn=outline(s["bounds"]),
                    true=known.get(s["id"], {}).get("true"),
                )
                for s in mine
            ],
            plumes=table(plumes[plumes.datetime.str[:7].isin(months)]),
        )
    # the published survey of spring 2024: every strip, and plumes that passed a person
    lists = [pd.read_csv(folder / f"plume_download_{k}.csv") for k in (1, 2)]
    kept = pd.concat(lists).drop_duplicates("plume_id")
    kept = kept[kept.status.isin(["publish_ready", "valid"])]
    out["survey"] = dict(strips=list(known.values()), plumes=table(kept))
    (HERE / "data/flights.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
