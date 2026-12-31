"""Tutorial 8.3: the way down and up, the air that is there, a round Earth, and the two shadows of a plume."""

import numpy as np
from gas import CONFIG as GAS
from gas import HERE, PPM_M, PRESENT, Band, absorption, save, slant_axis, table
from plume import column, pixels
from radiomax.geometry import solar_zenith, utc_day_seconds
from radtrax.atmosphere import ViewingGeometry, afgl_us_standard

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def air_mass(sun, view):
    return float(ViewingGeometry.from_angles(sun, view).air_mass())


def suns_of_the_year(latitude):
    """How far the Sun is from straight up on each day at the hour of the overpass, degrees."""
    lon = CONFIG["place"]["longitude"]
    days = np.arange(f"{CONFIG['year']}-01-01", f"{CONFIG['year'] + 1}-01-01", dtype="datetime64[D]")
    minutes = round((CONFIG["hour"] - lon / 15) * 60)
    day, seconds = utc_day_seconds(days + np.timedelta64(minutes, "m"))
    return np.asarray(solar_zenith(lon, latitude, day, seconds))


def round_earth(sun):
    """The air mass of the whole atmosphere above a sphere, the Sun at an angle and the satellite above: a mean over the layers by their methane."""
    air = afgl_us_standard()
    weights = np.asarray(air.air_column())
    each = ViewingGeometry.from_angles(sun, 0.0).layer_air_mass(air.z_m, air.dz_m)
    return float(np.average(np.asarray(each), weights=weights)), float(each[0])


if __name__ == "__main__":
    nu, k = absorption(table())
    band = Band(nu, k, GAS["band"])
    axis = slant_axis()
    light = band.light(axis)
    dark = lambda a, extra, there=PRESENT: 1 - float(band.light(a * (there + extra)) / band.light(a * there))
    extra = CONFIG["plume"] * PPM_M

    here = CONFIG["place"]["latitude"]
    year = {"here": suns_of_the_year(here)} | {n: suns_of_the_year(v) for n, v in CONFIG["others"].items()}
    masses = {v: [air_mass(s, v) for s in year["here"]] for v in CONFIG["views"]}
    seasons = {}
    for view, a in masses.items():
        a = np.array(a)
        seasons[view] = dict(
            low=a.min(), high=a.max(), low_day=int(a.argmin()), high_day=int(a.argmax()),
            mean=a.mean(), dark=[dark(a.min(), extra), dark(a.max(), extra)],
        )

    # what forgetting the air that is there does to the signal and to the gas read from it
    there = []
    for sun in CONFIG["there"]:
        a = air_mass(sun, 0.0)
        there.append([sun, a, dark(a, extra), dark(a, extra, 0.0), band.mean(a * PRESENT), band.mean()])
    air = afgl_us_standard()
    above = np.asarray(air.air_column())[::-1].cumsum()[::-1] / float(np.sum(air.air_column()))
    ground = np.asarray(air.z_m) - np.asarray(air.dz_m) / 2  # of each layer
    left = [float(np.interp(z, ground, above)) for z in CONFIG["altitudes"]]  # of the air
    a = air_mass(CONFIG["sun"], 0.0)
    high = [[z, w, dark(a, extra, PRESENT * w)] for z, w in zip(CONFIG["altitudes"], left, strict=True)]

    low = [[s, air_mass(s, 0.0), *round_earth(s)] for s in CONFIG["low_suns"]]

    # the shadows: the light crosses the plume once on the way down and once on the way up, at two places
    shadows, maps = [], {}
    for height in CONFIG["heights"]:
        up = column(CONFIG["rate"], height, size=CONFIG["size"])
        for sun in CONFIG["suns"]:
            lean = np.tan(np.deg2rad(sun))
            down = column(CONFIG["rate"], height, lean, CONFIG["size"]) / np.cos(np.deg2rad(sun))
            a = air_mass(sun, 0.0)
            before = float(band.light(a * PRESENT))
            seen = pixels(band.light(a * PRESENT + down + up) / before)
            ratio = band.light(a * PRESENT + axis) / before
            read = np.interp(-seen, -ratio, axis) / a
            truth = pixels(up)
            shadows.append(
                dict(height=height, sun=sun, air_mass=a, mass=float(read.sum() / truth.sum() - 1),
                     kept=float(down.sum() * np.cos(np.deg2rad(sun)) / up.sum()),
                     top=float(read.max() / truth.max() - 1), area=int((read > CONFIG["seen"] * PPM_M).sum()), true_area=int((truth > CONFIG["seen"] * PPM_M).sum()))
            )
            maps[f"h{height:g}_s{sun:g}"] = read
        maps[f"h{height:g}_true"] = truth
    save(
        "path",
        dict(present=PRESENT, ppm_m=PPM_M, year={n: np.round(v, 2).tolist() for n, v in year.items()},
             masses={str(v): np.round(a, 4).tolist() for v, a in masses.items()}, seasons=seasons, there=there, high=high,
             low=low, shadows=shadows, slant=axis.tolist(), curve=light.tolist()),
    )
    np.savez_compressed(HERE / "fits/path.npz", **maps)
