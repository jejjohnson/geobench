"""Tutorial 18.6, does it follow the wind: the direction of published plumes against the
wind that a weather model gives, and what a cone keeps of plumes and of false finds."""

import json

import numpy as np
from affine import Affine
from candidates import HERE, save
from geoarray import GeoArray
from masks import Map, sources
from plumax.geo import WindAdvectionCone

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
EARTH = 111195.0  # m, one degree of latitude


def ground_axes(plumes, winds):
    """Metres east and north for one row and one column, from the places of the
    published sources on the map and in the picture."""
    east = np.array([winds[p["name"]]["east"] for p in plumes])
    north = np.array([winds[p["name"]]["north"] for p in plumes])
    metres = np.c_[
        (east - east.mean()) * EARTH * np.cos(np.deg2rad(north.mean())),
        (north - north.mean()) * EARTH,
    ]
    spots = np.array([[p["row"], p["column"], 1.0] for p in plumes])
    axes, *_ = np.linalg.lstsq(spots, metres, rcond=None)
    return axes[:2], float(np.abs(spots @ axes - metres).max())


def turn(angle):
    """An angle between -180 and 180 degrees."""
    return float((angle + 180) % 360 - 180)


def bearing(vector):
    """Where a vector (east, north) points, degrees clockwise from north."""
    return float(np.rad2deg(np.arctan2(vector[0], vector[1])) % 360)


def long_axis(mask, weight, axes):
    """The long axis of a mask on the ground, 0 to 180 degrees clockwise from north."""
    spots = np.argwhere(mask) @ axes
    spots = spots - np.average(spots, axis=0, weights=weight)
    _, vectors = np.linalg.eigh(np.cov(spots.T, aweights=weight))
    return bearing(vectors[:, 1]) % 180


def off_axis(axis, to):
    """The angle between a long axis and the wind, 0 to 90 degrees."""
    return float(abs((axis - to + 90) % 180 - 90))


def cone(shape, axes, source, to, half, reach):
    """`WindAdvectionCone` on the picture's own pixels. Its rows don't run to the south,
    so the map it gets is turned: one of the picture's axes points up, and so does the
    wind turn."""
    (re, rn), (ce, cn) = axes
    place = Affine(ce, re, 0.0, cn, rn, 0.0)
    carrier = GeoArray(np.zeros(shape, "float32"), place, crs="EPSG:32637")
    there = np.deg2rad(to)
    op = WindAdvectionCone(
        source=place * (source[1] + 0.5, source[0] + 0.5),
        wind_u=float(np.sin(there)),
        wind_v=float(np.cos(there)),
        half_angle_deg=half,
        max_distance=reach,
    )
    return np.asarray(op(carrier)).squeeze() > 0


def one_scene(name, winds):
    """Every published plume of a scene against its wind, and the other finds."""
    map_ = Map(name)
    axes, error = ground_axes(map_.plumes, winds)
    found = map_.finds(map_.empty)
    plumes = []
    for p in map_.plumes:
        # the part of the published outline that this source reaches first
        piece = [m for m in map_.outlines() if sources(m, [p])]
        if not piece:
            continue
        mask, wind = piece[0], winds[p["name"]]
        others = [q["name"] for q in sources(mask, map_.plumes) if q is not p]
        spots = np.argwhere(mask) - [p["row"], p["column"]]
        away = np.hypot(*(spots @ axes).T)
        near = away < CONFIG["reach"]
        weight = np.maximum(map_.empty[mask], 0) * near
        middle = (spots * weight[:, None]).sum(0) / weight.sum() @ axes
        to = (wind["wind_direction_avg"] + 180) % 360
        angle = np.array([turn(bearing(v) - to) for v in spots @ axes])
        far = near & (away > CONFIG["close"])
        plumes.append(
            dict(
                name=p["name"],
                scene=name,
                others=others,
                to=to,
                std=wind["wind_direction_std"],
                speed=wind["wind_speed_avg"],
                points=bearing(middle),
                off=turn(bearing(middle) - to),
                pixels=int(mask.sum()),
                long=float(away.max()),
                inside={
                    h: float((np.abs(angle[far]) <= h).mean()) if far.any() else None
                    for h in CONFIG["halves"]
                },
            )
        )
    to = float(np.mean([p["to"] for p in plumes]))
    # The false finds, and what the filter itself sees of the published plumes
    rest, pieces = [], []
    some = [(m, rest) for m in map_.false(found)]
    some += [(m, pieces) for m in found if map_.mask[m].any()]
    for mask, rows in some:
        axis = long_axis(mask, np.maximum(map_.empty[mask], 0.01), axes)
        rows.append(
            dict(
                at=np.argwhere(mask).mean(0).round(1).tolist(),
                pixels=int(mask.sum()),
                off=off_axis(axis, to),
            )
        )
    for p in plumes:
        own = [
            m
            for m in map_.outlines()
            if sources(m, [q for q in map_.plumes if q["name"] == p["name"]])
        ][0]
        axis = long_axis(own, np.maximum(map_.empty[own], 0.01), axes)
        p["axis_off"] = off_axis(axis, p["to"])
    return map_, axes, dict(error=error, to=to, plumes=plumes, rest=rest, pieces=pieces)


def clouds(map_, axes, to):
    """Is there a source upwind of a cloud that nobody published? For each of two clouds
    and each published source: how far off the wind the cloud lies, and how far away."""
    out = []
    for spot in CONFIG["clouds"]:
        rows = []
        for p in map_.plumes:
            v = (np.array(spot) - [p["row"], p["column"]]) @ axes
            rows.append(
                dict(
                    name=p["name"],
                    off=turn(bearing(v) - to),
                    km=float(np.hypot(*v)) / 1000,
                )
            )
        out.append(dict(at=spot, sources=sorted(rows, key=lambda r: abs(r["off"]))))
    return out


if __name__ == "__main__":
    winds = json.loads((HERE / "wind.json").read_text())
    out = {}
    for name in CONFIG["scenes"]:
        map_, axes, out[name] = one_scene(name, winds[name])
        if name == "desert":
            out["clouds"] = clouds(map_, axes, out[name]["to"])
            shown = {}
            high, wide = CONFIG["piece"]
            for letter in CONFIG["shown"]:
                p = next(q for q in map_.plumes if q["name"] == letter)
                wind = (winds[name][letter]["wind_direction_avg"] + 180) % 360
                r = int(np.clip(p["row"] - high // 2, 0, map_.empty.shape[0] - high))
                c = int(np.clip(p["column"] - wide // 2, 0, map_.empty.shape[1] - wide))
                box = slice(r, r + high), slice(c, c + wide)
                shown[letter] = dict(
                    map=map_.empty[box].round(2).tolist(),
                    outline=map_.mask[box].astype(int).tolist(),
                    source=[p["row"] - r, p["column"] - c],
                    cones={
                        h: cone(
                            map_.empty.shape,
                            axes,
                            (p["row"], p["column"]),
                            wind,
                            h,
                            CONFIG["reach"],
                        )[box]
                        .astype(int)
                        .tolist()
                        for h in CONFIG["halves"]
                    },
                )
            out["shown"], out["axes"] = shown, axes.tolist()
    save("wind", out)
    for n in CONFIG["scenes"]:
        print(
            n,
            out[n]["error"],
            [
                (
                    p["name"],
                    round(p["off"]),
                    round(p["axis_off"]),
                    p["others"],
                    p["inside"],
                )
                for p in out[n]["plumes"]
            ],
        )
        print(
            np.round(np.sort([r["off"] for r in out[n]["rest"]])),
            np.mean([r["off"] < 30 for r in out[n]["rest"]]),
        )
    print(out["clouds"])
