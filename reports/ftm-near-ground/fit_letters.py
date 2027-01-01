"""The numbers of tutorial 2.2: six letters for the air, and the height where it stops
mixing."""

import numpy as np
from diagnostix.columns import boundary_layer_height, bulk_richardson
from geophysix.thermo import (
    potential_temperature,
    saturation_vapour_pressure,
    virtual_temperature,
)
from geophysix.wind import wind_components
from plumax.gauss_plume import (
    BRIGGS_DISPERSION_PARAMS,
    STABILITY_CLASSES,
    golder_stability_class,
    plume_concentration,
)
from plumax.gauss_plume.dispersion import calculate_briggs_dispersion
from scipy.stats import spearmanr
from weather import (
    CONFIG as WEATHER,
    airport,
    clock,
    days,
    hours,
    mast,
    model,
    ranged,
    read,
    save,
    scales,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LETTERS = "".join(STABILITY_CLASSES)


def from_the_sun(wind, sun, cloudy):
    """The letter of each hour from the wind at 10 m, the sunlight and the clouds, as a
    number from 0 (A) to 5 (F)."""
    rule = CONFIG["sun"]
    row = np.searchsorted(rule["winds"], wind, side="right")
    column = np.searchsorted(-np.array(rule["edges"]), -sun, side="left")
    number = lambda table: np.array([[LETTERS.index(c) for c in r] for r in table])
    by_day = number(rule["day"])[row, column]
    by_night = number(rule["night"])[row, np.where(cloudy > 0, 0, 1)]
    return np.where(sun >= rule["dark"], by_day, by_night)


def year():
    air, field = model("era5", "stillwater"), airport("stillwater")
    when = hours().astype("datetime64[m]")
    d = dict(
        wind=field["wind"],
        cloudy=np.where(field["cloudy"] < 0, np.nan, field["cloudy"]),
        sun=mast("stillwater_mast", when)["sun"],
        era=np.hypot(air["u10"], air["v10"]),
        flux=-air["flux"],
        temperature=air["temperature"],
        pressure=air["pressure"],
        depth=air["depth"],
        low=mast("stillwater_mast", when)["wind"],
        day=days("oklahoma"),
        clock=clock("oklahoma"),
    )
    good = np.all([np.isfinite(v) for v in d.values()], axis=0)
    return {k: v[good] for k, v in d.items()}


def nose(letter, distance):
    """What a nose smells downwind of a leak on the ground, in kg/m3, and how wide and
    tall the plume is there, in m."""
    rule, widths = CONFIG["plume"], BRIGGS_DISPERSION_PARAMS[letter]
    wide, tall = (float(v) for v in calculate_briggs_dispersion(distance, widths))
    rate = rule["rate"] / 3600
    smell = plume_concentration(
        distance, 0.0, rule["height"], 0.0, 0.0, 0.0, rule["wind"], 0.0, rate, widths
    )
    return float(smell), wide, tall


def two_ways(d):
    """The letter from the Sun against the letter from the heat flux."""
    sun = from_the_sun(d["wind"], d["sun"], d["cloudy"])
    out, far = dict(), CONFIG["plume"]["distance"]
    smell = np.array([nose(k, far)[0] for k in LETTERS])
    for name, z0 in CONFIG["roughness"].items():
        _, inverse = scales(d["era"], d["flux"], d["temperature"], d["pressure"], z0)
        flux = np.asarray(golder_stability_class(inverse, z0))
        table = np.zeros((6, 6), int)
        np.add.at(table, (sun, flux), 1)
        factor = np.abs(np.log(smell[sun] / smell[flux]))
        out[name] = dict(
            roughness=z0,
            table=table,
            same=float(np.mean(sun == flux)),
            near=float(np.mean(np.abs(sun - flux) <= 1)),
            factor=float(np.exp(np.mean(factor))),
            threefold=float(np.mean(factor > np.log(CONFIG["far_off"]))),
        )
    share = lambda v: [
        [float(np.mean(v[d["clock"] == h] == k)) for h in range(24)] for k in range(6)
    ]
    _, inverse = scales(
        d["era"],
        d["flux"],
        d["temperature"],
        d["pressure"],
        CONFIG["roughness"]["usual"],
    )
    flux = np.asarray(golder_stability_class(inverse, CONFIG["roughness"]["usual"]))
    return out, dict(sun=share(sun), flux=share(flux)), flux


def felt(d, flux):
    """The wind at 10 m over the one at 1.5 m, as measured, in the hours of each letter.
    The Sun's letter is taken with ERA5's wind here, so that no letter has seen the
    winds that it's judged by. A letter that is given out less often is purer, so there are
    two checks of F: as many hours of the heat flux, its coldest ones for their wind, and
    the nights with as little wind in ERA5 but with clouds."""
    sun = from_the_sun(d["era"], d["sun"], d["cloudy"])

    def over(here):
        value = lambda w: (w @ (d["wind"] * here)) / (w @ (d["low"] * here))
        return dict(count=int(here.sum()), **ranged(value, d["day"]))

    out = {
        name: [over(letter == k) for k in range(6)]
        for name, letter in dict(sun=sun, flux=flux).items()
    }
    many = out["sun"][5]["count"]
    still = -d["flux"] / d["era"] ** 3
    dark = d["sun"] < CONFIG["sun"]["dark"]
    calm = dark & (d["era"] < CONFIG["sun"]["winds"][1])
    return out | dict(
        strict=over(still >= np.sort(still)[-many]),
        clouds=over(calm & (d["cloudy"] > 0)),
    )


def columns():
    """Each balloon as columns on its own levels: height above the ground, the virtual
    potential temperature and the wind."""
    held = read("balloons")
    for k, when in enumerate(held["let_go"]):
        rows = held["levels"][held["levels"][:, 0] == k]
        z, p, t, rh, turn, speed = rows[:, 1:].T
        z = z - z[0]
        good = np.isfinite(z) & np.isfinite(t) & np.isfinite(rh)
        windy = np.isfinite(speed) & np.isfinite(z) & np.isfinite(turn)
        # no wind is made up above the highest one that the balloon sent
        good &= z <= z[windy].max(initial=-1.0)
        few = min(good.sum(), windy.sum()) < CONFIG["fewest_levels"]
        if few or not (good[0] and windy[0]):
            continue
        # the water in the air makes it lighter
        vapour = rh / 100 * saturation_vapour_pressure(t + 273.15)  # Pa
        humid = 0.622 * vapour / (p * 100.0 - 0.378 * vapour)  # kg of water per kg
        theta = virtual_temperature(potential_temperature(t + 273.15, p * 100.0), humid)
        u, v = (
            np.interp(z[good], z[windy], part)
            for part in wind_components(speed[windy], turn[windy])
        )
        yield when, z[good], np.asarray(theta)[good], u, v


def lids():
    """The height where the mixing stops, from each balloon and from ERA5."""
    depth, names = model("era5", "norman")["depth"], CONFIG["critical"]
    first = hours()[0].astype("datetime64[m]")
    rows, shown = [], {}
    for when, z, theta, u, v in columns():
        k = int(np.rint((when - first) / np.timedelta64(1, "h")))
        if k >= len(depth):
            continue
        h = [float(boundary_layer_height(theta, u, v, z, critical=c)) for c in names]
        evening = bool(clock("oklahoma")[min(max(k, 0), len(depth) - 1)] > 12)
        month = int(when.astype("datetime64[M]").astype(int) % 12 + 1)
        rows.append((evening, month, float(depth[max(k, 0)]), *h))
        if month in CONFIG["shown"] and int(str(when)[8:10]) == CONFIG["shown_day"]:
            low = z < CONFIG["ceiling"]
            shown.setdefault(str(when)[:10], {})[
                "evening" if evening else "morning"
            ] = dict(
                z=z[low],
                theta=theta[low] - 273.15,
                wind=np.hypot(u, v)[low],
                number=np.clip(bulk_richardson(theta, u, v, z), -99, 99)[low],
                lid=h[names.index(CONFIG["usual"])],
                era=float(depth[max(k, 0)]),
            )
    rows = np.array(rows)
    rows = rows[np.isfinite(rows).all(1)]
    out = dict(critical=names, shown=shown)
    usual = 3 + names.index(CONFIG["usual"])
    for name, here in dict(evening=rows[:, 0] == 1, morning=rows[:, 0] == 0).items():
        r = rows[here]
        off = np.abs(np.log(r[:, usual] / r[:, 2]))
        out[name] = dict(
            count=len(r),
            era=r[:, 2],
            balloon=r[:, usual],
            month=r[:, 1].astype(int),
            half=np.median(r[:, 3:], 0),
            era_half=float(np.median(r[:, 2])),
            over=float(np.median(r[:, usual] / r[:, 2])),
            twofold=float(np.mean(off < np.log(CONFIG["close"]))),
            rank=float(spearmanr(r[:, 2], r[:, usual]).statistic),
        )
    return out


def distances(rule):
    return np.geomspace(rule["from"], rule["to"], rule["count"])


def reach(letter, top):
    """How far from the leak the plume is `top` metres tall."""
    far = distances(CONFIG["search"])
    tall = np.asarray(
        calculate_briggs_dispersion(far, BRIGGS_DISPERSION_PARAMS[letter])[1]
    )
    return float(far[np.argmax(tall >= top)]) if tall.max() >= top else far[-1]


def lid_at_work(d, letter):
    """How far from a leak the lid begins to matter, for each hour when satellites pass."""
    rule = CONFIG["lid"]
    a, b = rule["hours"]
    here = (d["clock"] >= a) & (d["clock"] <= b)
    far = np.array(
        [
            reach(LETTERS[k], rule["share"] * h)
            for k, h in zip(letter[here], d["depth"][here], strict=True)
        ]
    )
    depth = d["depth"][here]
    return dict(
        count=int(here.sum()),
        half=float(np.median(far)),
        near=float(np.mean(far < rule["far"])),
        depth=np.quantile(depth, WEATHER["range"]),
        sorted=np.quantile(far, np.linspace(0, 1, CONFIG["shares"])),
    )


if __name__ == "__main__":
    d = year()
    both, share, letter = two_ways(d)
    far = distances(CONFIG["shown_at"])
    plumes = {
        k: dict(
            zip(
                ("smell", "wide", "tall"),
                np.transpose([nose(k, x) for x in far]).tolist(),
                strict=True,
            )
        )
        for k in LETTERS
    }
    at = {k: nose(k, CONFIG["plume"]["distance"]) for k in LETTERS}
    save(
        "letters",
        dict(
            count=len(d["wind"]),
            both=both,
            share=share,
            felt=felt(d, letter),
            far=far,
            plumes=plumes,
            at=at,
            lids=lids(),
            lid=lid_at_work(d, letter),
        ),
    )
