"""The numbers of tutorial 2.1: the wind with height, by day and by night."""

import numpy as np
from weather import (
    CONFIG as WEATHER,
    LOW,
    TOP,
    airport,
    clock,
    days,
    hours,
    mast,
    model,
    ranged,
    read,
    reports,
    save,
    scales,
    shape,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def year():
    """The hours that have a wind at 10 m and at 1.5 m, with ERA5 above them."""
    air = model("era5", "stillwater")
    held, which = reports("stillwater")
    when = held["when"][which]
    out = dict(
        ten=airport("stillwater")["wind"],
        low=mast("stillwater_mast", when)["wind"],
        other=mast("stillwater_other", when)["wind"],
        era=np.hypot(air["u10"], air["v10"]),
        high=np.hypot(air["u100"], air["v100"]),
        flux=-air["flux"],
        temperature=air["temperature"],
        pressure=air["pressure"],
        clock=clock("oklahoma"),
        day=days("oklahoma"),
    )
    good = np.all([np.isfinite(v) for v in out.values()], axis=0)
    return {k: v[good] for k, v in out.items()}


def find_roughness(d):
    """The roughness that makes the log law right when the ground is neither warm nor
    cold, and the inverse Obukhov length that goes with it."""
    rule, z0 = CONFIG["neutral"], CONFIG["first_roughness"]
    for _ in range(CONFIG["passes"]):
        _, inverse = scales(d["era"], d["flux"], d["temperature"], d["pressure"], z0)
        calm = (np.abs(inverse) < rule["inverse"]) & (d["era"] > rule["wind"])
        solve = lambda r: float(np.exp((r * np.log(LOW) - np.log(TOP)) / (r - 1)))
        r, other = (d["ten"][calm].mean() / d[k][calm].mean() for k in ("low", "other"))
        z0 = solve(r)
    return z0, solve(other), inverse, dict(count=int(calm.sum()), ratio=float(r))


def groups(d, inverse, z0, other):
    rows = []
    for a, b in zip(CONFIG["edges"], CONFIG["edges"][1:], strict=False):
        here = (inverse >= a) & (inverse < b)
        g = {k: v[here] for k, v in d.items()}
        over = lambda low: lambda w, low=low: (w @ g["ten"]) / (w @ g[low])
        law = lambda z: shape(TOP, inverse[here], z) / shape(LOW, inverse[here], z)
        mean = lambda r: float(g["ten"].sum() / (g["ten"] / r).sum())
        high = shape(CONFIG["high"], inverse[here], z0) / shape(TOP, inverse[here], z0)
        rows.append(
            dict(
                inverse=float(np.median(inverse[here])),
                count=int(here.sum()),
                wind=float(g["ten"].mean()),
                seen=ranged(over("low"), g["day"]),
                other=ranged(over("other"), g["day"]),
                says=mean(law(z0)),
                other_says=mean(law(other)),
                high=float(g["high"].sum() / g["era"].sum()),
                high_says=float((g["era"] * high).sum() / g["era"].sum()),
            )
        )
    return rows


def balloon_winds():
    """The speed of each balloon's wind at each height: one row a balloon, NaN where it
    has no wind."""
    held, heights = read("balloons"), np.array(CONFIG["heights"], float)
    rows = []
    for k in range(len(held["let_go"])):
        levels = held["levels"][held["levels"][:, 0] == k]
        up, speed = levels[:, 1] - levels[0, 1], levels[:, 6]
        good = np.isfinite(speed) & np.isfinite(up)
        if not good[0] or good.sum() < CONFIG["fewest_levels"]:
            rows.append(np.full(len(heights), np.nan))
            continue
        # the wind on the ground is the airport's, at 10 m
        up = np.maximum(up[good], TOP)
        # its parts, so that a wind that turns is right between two levels
        turn = np.radians(levels[good, 5])
        parts = [
            np.interp(heights, up, f(turn) * speed[good], right=np.nan)
            for f in (np.sin, np.cos)
        ]
        rows.append(np.hypot(*parts))
    return held["let_go"], np.array(rows)


def balloons():
    let_go, speed = balloon_winds()
    good = np.isfinite(speed).all(1)
    let_go, speed = let_go[good], speed[good]
    at = np.clip(
        np.rint((let_go - hours()[0].astype("datetime64[m]")) / np.timedelta64(1, "h")),
        0,
        len(hours()) - 1,
    ).astype(int)
    air = {k: v[at] for k, v in model("era5", "norman").items()}
    z0 = CONFIG["first_roughness"]
    era = np.hypot(air["u10"], air["v10"])
    _, inverse = scales(era, -air["flux"], air["temperature"], air["pressure"], z0)
    evening = clock("oklahoma")[at] > 12
    heights = np.array(CONFIG["heights"], float)
    out = dict(heights=heights)
    for name, here in dict(evening=evening, morning=~evening).items():
        law = np.stack(
            [
                speed[here, 0]
                * shape(z, inverse[here], z0)
                / shape(TOP, inverse[here], z0)
                for z in heights
            ],
            1,
        )
        out[name] = dict(
            count=int(here.sum()),
            half=np.median(speed[here], 0),
            likely=np.quantile(speed[here], WEATHER["range"], 0),
            law=np.median(law, 0),
        )
    month = let_go.astype("datetime64[M]").astype(int) % 12 + 1
    day = let_go.astype("datetime64[D]")
    shown = []
    for m in CONFIG["months"]:
        both = [d for d in np.unique(day[month == m]) if (day == d).sum() == 2]
        pick = both[len(both) // 2]
        rows = speed[day == pick]
        shown.append(dict(day=str(pick), morning=rows[0], evening=rows[1]))
    jet = CONFIG["jet"]
    low, high = (CONFIG["heights"].index(z) for z in (TOP, jet["height"]))
    strong = speed[:, high] > jet["times"] * np.maximum(speed[:, low], jet["least"])
    out["jet"] = float(np.mean(strong[~evening]))
    out["jet_evening"] = float(np.mean(strong[evening]))
    return out | dict(shown=shown)


def plumes():
    """The wind that a plume feels, over the wind at 10 m, as it grows upwards."""
    rule = CONFIG["plume"]
    steps = rule["steps"]
    z0, out = rule["roughness"], dict(spreads=rule["spreads"])
    for name, flux in rule["airs"].items():
        star, inverse = scales(
            rule["wind"], flux, rule["temperature"], rule["pressure"], z0
        )
        rows = []
        for s in rule["spreads"]:
            if name == "night" and s > rule["stable_top"]:
                rows.append(None)
                continue
            z = np.linspace(z0, steps["up_to"] * s, steps["count"])
            gas = np.exp(-0.5 * (z / s) ** 2)
            wind = shape(z, float(inverse), z0)
            rows.append(
                float((gas @ wind) / gas.sum() / shape(TOP, float(inverse), z0))
            )
        out[name] = dict(
            star=float(star), length=float(1 / inverse) if inverse else None, over=rows
        )
    return out


if __name__ == "__main__":
    d = year()
    z0, other, inverse, neutral = find_roughness(d)
    mean = lambda v: np.array([v[d["clock"] == h].mean() for h in range(24)])
    r = CONFIG["rough"]
    save(
        "profile",
        dict(
            count=len(d["day"]),
            day={k: mean(d[k]) for k in ("low", "other", "ten", "era", "high", "flux")},
            roughness=z0,
            other_roughness=other,
            neutral=neutral,
            groups=groups(d, inverse, z0, other),
            hardly=CONFIG["neutral"]["inverse"],
            balloons=balloons(),
            plume=plumes(),
            rough=float(
                r["wind"]
                * np.log(r["heights"][1] / r["roughness"])
                / np.log(r["heights"][0] / r["roughness"])
            ),
        ),
    )
