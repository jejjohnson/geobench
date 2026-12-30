"""The soundings as arrays: places on a conformal map in units of 1000 km, heights, and winds along the axes of the map."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
EARTH, GRAVITY, SPIN = (
    6.371,
    9.80665,
    7.2921e-5,
)  # radius [1000 km], gravity [m/s²], rotation of the Earth [1/s]


def cone():
    """Of Lambert's map: a latitude φ lies on a circle with the radius top / tan(π/4 + φ/2)ⁿ [1000 km]. Returns n, top, and r0 for the middle."""
    one, two = np.radians(CONFIG["map"]["parallels"])
    t = lambda p: np.tan(np.pi / 4 + p / 2)
    n = np.log(np.cos(one) / np.cos(two)) / np.log(t(two) / t(one))
    top = EARTH * np.cos(one) * t(one) ** n / n
    return n, top, top / t(np.radians(CONFIG["map"]["middle"][0])) ** n


def lambert(lat, lon):
    """Lambert's conformal map of the sphere: east and north [1000 km], its scale, and by how much north is turned [rad]."""
    phi, (n, top, r0) = np.radians(lat), cone()
    r, turn = (
        top / np.tan(np.pi / 4 + phi / 2) ** n,
        n * np.radians(lon - CONFIG["map"]["middle"][1]),
    )
    return (
        np.stack([r * np.sin(turn), r0 - r * np.cos(turn)], -1),
        n * r / (EARTH * np.cos(phi)),
        turn,
    )


def coriolis(lat):
    return 2 * SPIN * np.sin(np.radians(lat))


def maps():
    """Stations and the chosen times. Heights are (times, stations) [m], winds (times, stations, 2) [m/s], nan where there is no sounding."""
    with np.load(HERE / "data/balloons.npz") as file:
        raw = {k: file[k] for k in file.files}
    box = CONFIG["box"]
    inside = (
        (raw["lat"] > box["lat"][0])
        & (raw["lat"] < box["lat"][1])
        & (raw["lon"] > box["lon"][0])
        & (raw["lon"] < box["lon"][1])
    )
    lat, lon = raw["lat"][inside], raw["lon"][inside]
    height, direction, speed = raw["sounding"][inside][
        :, :, list(raw["level"]).index(CONFIG["level"])
    ].T.astype(float)
    x, scale, turn = lambert(lat, lon)
    angle = np.radians(direction)
    east, north = -speed * np.sin(angle), -speed * np.cos(angle)
    wind = np.stack(
        [
            east * np.cos(turn) - north * np.sin(turn),
            east * np.sin(turn) + north * np.cos(turn),
        ],
        -1,
    )
    days = np.concatenate(
        [np.arange(a, b, CONFIG["every"]) for a, b in CONFIG["seasons"]]
    )
    chosen = [
        i
        for i in np.searchsorted(raw["day"], days)
        if np.isfinite(speed[i]).sum() >= CONFIG["least"]
    ]
    return dict(
        name=raw["name"][inside],
        lat=lat,
        lon=lon,
        x=x,
        scale=scale,
        turn=turn,
        f=coriolis(lat),
        day=raw["day"][chosen],
        height=height[chosen],
        wind=wind[chosen],
    )


if __name__ == "__main__":
    got = maps()
    print(
        {k: v.shape for k, v in got.items()},
        got["scale"].min(),
        got["scale"].max(),
        np.isfinite(got["height"]).sum(1),
    )
    print("extent", got["x"].min(0), got["x"].max(0))
