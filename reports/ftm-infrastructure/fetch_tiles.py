"""Small Sentinel-2 pictures of places that could leak methane, and of places that
couldn't, in `tiles.npz`."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import shapely
from archives import again, outlines, squares
from pyproj import Transformer

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG, FIELDS = read_settings(__file__), read_settings(HERE / "fetch_fields.py")
WIDE = 109_800  # m, the side of a Sentinel-2 scene


def places(address):
    """METER-ML's places with one kind each: longitude and latitude, and kind."""
    rows = [f["properties"] for f in json.loads(download(address))["features"]]
    rows = [r for r in rows if r["Type"] in CONFIG["names"]]
    where = np.array([[r["Longitude"], r["Latitude"]] for r in rows])
    return where, np.array([CONFIG["names"][r["Type"]] for r in rows])


def scene_over(point):
    """The clearest whole scene over a point, or None."""
    c = CONFIG
    start, end = (str(day) for day in c["when"])
    asked = {
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [*map(float, point)]},
        "datetime": f"{start}T00:00:00Z/{end}T00:00:00Z",
        "limit": 5,
        "query": {
            "eo:cloud_cover": {"lt": c["clouds"]},
            "s2:nodata_pixel_percentage": {"lt": c["empty"]},
        },
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    }

    def ask():
        answer = requests.post(c["search"], json=asked, timeout=60)
        answer.raise_for_status()
        return answer.json()

    found = again(ask)["features"]
    if not found:
        return None
    red = found[0]["assets"]["red"]
    return dict(
        name=found[0]["id"],
        folder=red["href"].rsplit("/", 1)[0],
        epsg=int(found[0]["properties"]["proj:epsg"]),
        corner=[red["proj:transform"][2], red["proj:transform"][5]],
    )


def inside(scene, where, room):
    """Places in a scene's own metres, and which are at least `room` from its edge."""
    there = Transformer.from_crs(4326, scene["epsg"], always_xy=True)
    xy = np.stack(there.transform(where[:, 0], where[:, 1]), 1)
    from_edge = (xy - scene["corner"]) * [1, -1]
    return xy, np.all((from_edge > room) & (from_edge < WIDE - room), 1)


def pads(scene):
    """Centres of well pads on the open map, longitude and latitude."""
    back = Transformer.from_crs(scene["epsg"], 4326, always_xy=True)
    x, y = scene["corner"]
    lon, lat = back.transform([x, x + WIDE, x, x + WIDE], [y, y, y - WIDE, y - WIDE])
    box = min(lon), min(lat), max(lon), max(lat)
    table = outlines(FIELDS["overture"], FIELDS["release"], "land_use", box).to_pylist()
    shapes = [
        shapely.from_wkb(r["geometry"])
        for r in table
        if dict(r["source_tags"] or []).get("industrial") in CONFIG["pads"]
    ]
    if not shapes:
        return np.zeros((0, 2))
    middle = shapely.get_coordinates(shapely.centroid(shapes))
    hectare = 1e4 / (111_320**2 * np.cos(np.radians(middle[:, 1])))
    area = shapely.area(shapes) / hectare
    low, high = CONFIG["hectares"]
    return middle[(area > low) & (area < high)]


def choose(where, kinds):
    """Scenes, one by one: each time the one-degree cell that has most of what is still
    missing."""
    c, missing, scenes, used = CONFIG, Counter(CONFIG["wanted"]), [], set()
    cells = np.floor(where).astype(int)
    count = {}
    for cell, kind in zip(map(tuple, cells), kinds, strict=True):
        count.setdefault(cell, Counter())[kind] += 1
    while len(scenes) < c["scenes"] and len(used) < len(count):
        worth = lambda cell: sum(
            min(count[cell][k], c["each"][k], max(missing[k], 0)) / c["wanted"][k]
            for k in c["names"].values()
        )
        cell = max((q for q in count if q not in used), key=worth)
        used.add(cell)
        scene = scene_over(np.median(where[np.all(cells == cell, 1)], 0))
        if scene is None or scene["name"] in {s["name"] for s in scenes}:
            continue
        scenes.append(scene)
        for k in c["names"].values():
            missing[k] -= min(count[cell][k], c["each"][k])
    return scenes


def cut(scene, where, kinds, rng):
    """The tiles of one scene."""
    c, half = CONFIG, 5 * CONFIG["pixels"]
    more = pads(scene)
    where, kinds = np.r_[where, more], np.r_[kinds, ["pad"] * len(more)]
    xy, ok = inside(scene, where, half + c["shift"])
    picked = []
    for kind, most in c["each"].items():
        at = np.flatnonzero(ok & (kinds == kind))
        picked.extend(rng.permutation(at)[:most])
    picked = np.array(picked)
    middle = xy[picked] + rng.uniform(-c["shift"], c["shift"], (len(picked), 2))
    corners = 10 * np.round(np.add(middle, [-half, half]) / 10)
    light = squares(scene["folder"], FIELDS["bands"], corners, c["pixels"])
    return light, kinds[picked], where[picked]


if __name__ == "__main__":
    where, kinds = places(CONFIG["places"])
    scenes = choose(where, kinds)
    print(len(scenes), "scenes", flush=True)
    rngs = np.random.default_rng(CONFIG["seed"]).spawn(len(scenes))
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda s, r: cut(s, where, kinds, r), scenes, rngs))
    light, kind, place = (np.concatenate(part) for part in zip(*got, strict=True))
    scene = np.repeat(np.arange(len(got)), [len(g[0]) for g in got])
    good = (light > 0).all((1, 2, 3))
    np.savez_compressed(
        HERE / "tiles.npz",
        light=light[good],
        kind=kind[good].astype("U8"),
        place=place[good],
        scene=scene[good],
        names=np.array([s["name"] for s in scenes]),
    )
    print(light.shape, good.mean(), Counter(kind[good]))
