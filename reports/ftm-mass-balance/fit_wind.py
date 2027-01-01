"""The numbers of 19.4: the wind that belongs to each length, and every error in one
budget."""

import json

import numpy as np
from balance import (
    HERE,
    MADE,
    Ground,
    Plumes,
    calibrate,
    distance,
    draw_mask,
    leaks,
    mass_and_length,
    save,
    spread,
    winds_that_fit,
)
from fit_mass import HOUR
from scipy.special import ndtri

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.eddy_plume import wind_with_height


CONFIG = read_settings(__file__)
NAMES = ("square", "longest", "circle")
LEARN = np.arange(MADE["count"]) % 2 == 0  # half of the plumes fit the wind


def heights(plumes):
    """The wind of an ordinary world at each height, over the wind at 10 m."""
    rule = MADE["rule"]
    z = np.geomspace(1, 1000, 40)
    wind = wind_with_height(
        z, 1.0, rule["roughness"], float(np.median(plumes.depth)), rule["surface_share"]
    )
    era = json.loads((HERE / "data/wind.json").read_text())
    return dict(height=z.tolist(), wind=wind.tolist(), era5=era)


def line(k, wind, form="linear"):
    return k[0] * (np.log(wind) if form == "log" else wind) + k[1]


def budget(found, plumes, rates, seed):
    """Rates of the plumes that did not fit the wind, with a wind at 10 m that is
    wrong by so much: how far they are off, and how often an error bar holds."""
    rng = np.random.default_rng(seed)
    kicks = rng.normal(size=len(rates))
    out = {}
    for n in NAMES:
        effective = found[n][:, 0]
        k = calibrate(plumes.wind[LEARN], effective[LEARN])
        test = ~LEARN
        away = np.log(line(k, plumes.wind) / effective)
        own = float(away[LEARN].std())
        rows = []
        for error in CONFIG["errors"]:
            told = plumes.wind * np.exp(error * kicks)
            off = np.log(line(k, told) / effective)
            # the share of the wind's error that reaches the rate
            slope = k[0] * told / line(k, told)
            rows.append(
                dict(
                    error=error,
                    off=float(off[test].std()),
                    sum=float(np.sqrt(own**2 + (error * slope[test].mean()) ** 2)),
                    full=float(np.sqrt(own**2 + error**2)),
                    wind=float(error * slope[test].mean()),
                )
            )
        error = CONFIG["error"]
        told = plumes.wind * np.exp(error * kicks)
        off = np.log(line(k, told) / effective)[test]
        slope = (k[0] * told / line(k, told))[test]
        bars = {
            "fit alone": np.full(test.sum(), own),
            "wind alone": error * slope,
            "both": np.hypot(own, error * slope),
        }
        out[n] = dict(
            own=own,
            rows=rows,
            hold={
                b: [
                    float((np.abs(off) < ndtri(0.5 + level / 2) * s).mean())
                    for level in CONFIG["levels"]
                ]
                for b, s in bars.items()
            },
            ratio=spread(np.exp(off)),
        )
    return out


def noise_of_mass(ground, pixels):
    """How far the ground alone puts the sum over a round mask of so many pixels from
    zero, kg, and what pixels that don't know each other would give."""
    rng = np.random.default_rng(CONFIG["seed"])
    side = int(np.ceil(np.sqrt(pixels / np.pi))) + 1
    shape = 2 * side + 1, 2 * side + 1
    way = distance(shape, (side, side), 1.0)[0]
    disc = way <= np.sqrt(pixels / np.pi)
    sums = [
        ground.piece(rng, shape)[disc].sum() for _ in range(CONFIG["floor"]["pieces"])
    ]
    return dict(
        pixels=int(disc.sum()),
        off=float(np.std(sums) * ground.kg),
        alone=float(ground.noise * np.sqrt(disc.sum()) * ground.kg),
    )


def weigh(ground, p, mask, fits, owns):
    """The leak of a published plume with one mask, for each length, and its errors."""
    pairs = mass_and_length(ground.reading, mask, ground, (p["row"], p["column"]))
    floor = noise_of_mass(ground, mask.sum())
    out = {}
    for n, (mass, long) in pairs.items():
        k, wind = fits[n]["linear"], p["wind"]
        best = line(k, wind) * mass / long * HOUR
        parts = dict(
            wind=k[0] * wind / line(k, wind) * p["wind_spread"] / wind,
            fit=owns[n],
            ground=floor["off"] / mass,
        )
        bar = ndtri(0.9) * np.sqrt(sum(v**2 for v in parts.values()))
        out[n] = dict(
            half=float(best),
            likely=[float(best * np.exp(s * bar)) for s in (-1, 1)],
            parts={k: float(v) for k, v in parts.items()},
            mass=mass,
            long=long,
        )
    return dict(of=out, floor=floor)


def published(ground, fits, owns):
    """The published plumes that lie alone, with their wind and our lengths: in the
    mask that our winds were fitted with, and in the published outline."""
    out = []
    for p in json.loads((HERE / "fits/published.json").read_text()):
        if p["name"] not in read_settings(HERE / "fit_lines.py")["real"]["names"]:
            continue
        at = p["row"], p["column"]
        way = distance(ground.clean.shape, at, ground.size)[0]
        masks = dict(
            mine=draw_mask(ground.reading, ground, near=at),
            theirs=ground.outline & (way <= p["fetch"]),
        )
        out.append(
            {k: p[k] for k in ("name", "rate", "spread")}
            | {m: weigh(ground, p, mask, fits, owns) for m, mask in masks.items()}
        )
    return out


if __name__ == "__main__":
    ground = Ground()
    plumes = Plumes(ground.unit)
    rates, wind = leaks(), plumes.wind
    found = winds_that_fit(plumes, ground, rates)
    fits, swap = {}, {}
    for n in NAMES:
        effective = found[n][:, 0]
        fits[n] = {
            f: calibrate(wind[LEARN], effective[LEARN], f).tolist()
            for f in ("linear", "log")
        }
        fits[n] |= {
            f"{f} off": spread(line(fits[n][f], wind[~LEARN], f) / effective[~LEARN])
            for f in ("linear", "log")
        }
        fits[n]["plain"] = spread(wind[~LEARN] / effective[~LEARN])
        fits[n]["points"] = effective.tolist()
    for n in NAMES:  # the length of one with the wind of another
        swap[n] = {
            m: spread(line(fits[m]["linear"], wind[~LEARN]) / found[n][~LEARN, 0])
            for m in NAMES
        }
    others = {}
    for r, rule in CONFIG["rules"].items():
        new = winds_that_fit(plumes, ground, rates, **rule)
        others[r] = {}
        for n in NAMES:
            effective = new[n][:, 0]
            ok = ~LEARN & np.isfinite(effective)
            others[r][n] = spread(line(fits[n]["linear"], wind[ok]) / effective[ok])
    low, high = CONFIG["sizes"]
    groups = [rates < low, (rates >= low) & (rates < high), rates >= high]
    by_size = {
        n: [
            spread(line(fits[n]["linear"], wind[g]) / found[n][g, 0])
            for g in (group & ~LEARN for group in groups)
        ]
        for n in NAMES
    }
    money = budget(found, plumes, rates, CONFIG["seed"])
    save(
        "wind",
        dict(
            heights=heights(plumes),
            winds=wind.tolist(),
            rates=rates.tolist(),
            learn=LEARN.astype(int).tolist(),
            fits=fits,
            swap=swap,
            others=others,
            sizes=by_size,
            budget=money,
            levels=list(CONFIG["levels"]),
            known={k: CONFIG[k] for k in ("varon", "guanter")},
            published=published(ground, fits, {n: money[n]["own"] for n in NAMES}),
        ),
    )
