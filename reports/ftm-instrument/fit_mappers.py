"""10.3: which leaks each satellite sees, by one rule that GHGSat's controlled releases set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from satellites import COLUMN, HOUR, SATELLITES, in_pixel, smallest, width
from satellites import CONFIG as SKY
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
RAW = HERE.parents[1] / "data/raw/permian_looks"
RELEASE = CONFIG["release"]
SPREAD = np.log(RELEASE["q90"] / RELEASE["q50"]) / norm.ppf(0.9)  # of the log of the rate, from half seen to nine in ten


def limits(name, wind):
    """The leaks that are seen half of the time with the best and the worst precision, kg/h."""
    return [float(smallest(p, wind, width(name), RELEASE["z50"])) for p in SATELLITES[name]["precision"]]


def middle(pair):
    return float(np.exp(np.mean(np.log(pair))))


def seen(rate, half):
    """The chance that a clear look sees a leak."""
    return norm.cdf(np.log(np.asarray(rate) / half) / SPREAD)


def caught(days, back, chance):
    """The chance that at least one look sees a leak that lasts `days`, when looks come every `back` days."""
    looks, more = np.divmod(days / back, 1)  # so many looks for sure, and the chance of one more
    return float(1 - (1 - chance) ** looks * (1 - more * chance))


def permian_rates():
    """The rates of the plumes that an aircraft saw over the Permian in spring 2024, kg/h."""
    table = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("plume_download_*.csv"))]).drop_duplicates("plume_id")
    rate = table.loc[table.status.isin(CONFIG["kept"]), "emission_auto"]
    return np.sort(rate.dropna().to_numpy())


if __name__ == "__main__":
    wind = CONFIG["wind"]
    # the rule gives back the release it was set on
    noise = RELEASE["noise"] * 1e-3 * SKY["molar_mass"]
    print("the rule on its own release:", RELEASE["z50"] * noise * RELEASE["wind"] * RELEASE["width"] * HOUR)
    out = {}
    for name, s in SATELLITES.items():
        q = limits(name, wind)
        out[name] = dict(half=q, middle=middle(q), width=width(name), ppb=[float(in_pixel(r, wind, width(name)) / COLUMN * SKY["ppb"]) for r in CONFIG["leaks"]])
        if s["limit"]:
            out[name]["there"] = limits(name, s.get("wind", wind))  # in the wind of the published limit
            out[name]["ratio"] = middle(out[name]["there"]) / middle(s["limit"])
        print(f"{name:12s} {q[0]:9.0f} {q[1]:9.0f}  published {s['limit']}  ratio {out[name].get('ratio', np.nan):.2f}  ppb {np.round(out[name]['ppb'], 1)}")
    tested = np.sort([v["ratio"] for k, v in out.items() if "ratio" in v and k != CONFIG["calibrated"]])
    factor = float(np.exp(np.sqrt(np.mean(np.log(tested) ** 2))))
    print("ratios", tested.round(2), "typical factor", round(factor, 2))

    # the leaks of one basin, as an aircraft saw them
    rates = permian_rates()
    grid = np.geomspace(*CONFIG["curve"])
    basin = {}
    for name in SATELLITES:
        chance = seen(rates, out[name]["middle"])
        basin[name] = dict(plumes=float(chance.mean()), gas=float((chance * rates).sum() / rates.sum()))
    print(len(rates), "plumes, middle", np.median(rates), "sum", rates.sum(), {k: [round(v["plumes"], 3), round(v["gas"], 3)] for k, v in basin.items()})

    # the clock: a leak is seen by a clear look while it lasts
    days = np.geomspace(*CONFIG["days"])
    clock = {k: [caught(d, SATELLITES[k]["back"], CONFIG["clear"]) for d in days] for k in CONFIG["shown"]}
    print({k: np.interp([0.125, 1, 7, 30], days, v).round(2).tolist() for k, v in clock.items()})

    # a field without one large leak: the column at its far edge, and what an average over it can tell
    field = CONFIG["field"]
    edge = field["emission"] / 1e6 / HOUR * field["size"] * 1e3 / wind  # kg/m2
    spread = {}
    for name, s in SATELLITES.items():
        side = min(field["size"], s["swath"] or field["size"]) * 1e3  # the part of the field in one picture
        pixels = max(side**2 / width(name) ** 2, 1.0)
        noise = middle(s["precision"])
        across = edge / COLUMN * 100 * side / (field["size"] * 1e3)  # how much the column changes inside the picture, %
        average = np.hypot(noise / np.sqrt(pixels), CONFIG["stubborn"] * noise)
        spread[name] = {k: float(v / 100 * SKY["ppb"]) for k, v in dict(noise=noise, random=noise / np.sqrt(pixels), average=average, across=across).items()} | dict(pixels=pixels, side=side)
    print(f"the field: {field['emission'] * field['size'] ** 2 / 1e3:.0f} t/h, edge {edge / COLUMN * SKY['ppb']:.1f} ppb")
    print({k: {a: float(f"{b:.3g}") for a, b in v.items()} for k, v in spread.items()})

    (HERE / "fits").mkdir(exist_ok=True)
    save = dict(
        satellites={k: {**v, **out[k], "basin": basin[k], "field": spread[k]} for k, v in SATELLITES.items()},
        spread=float(SPREAD), factor=factor, column=COLUMN, ppb=SKY["ppb"], release=dict(RELEASE), wind=wind, leaks=CONFIG["leaks"],
        curve=grid.tolist(), days=days.tolist(), clock=clock, clear=CONFIG["clear"], calibrated=CONFIG["calibrated"],
        permian=dict(plumes=len(rates), middle=float(np.median(rates)), total=float(rates.sum()), rates=np.quantile(rates, np.linspace(0, 1, 101)).tolist()),
        gas=[float(rates[rates >= g].sum() / rates.sum()) for g in grid],
        edge=float(edge / COLUMN * SKY["ppb"]), made=dict(field), stubborn=CONFIG["stubborn"],
    )
    (HERE / "fits/mappers.json").write_text(json.dumps(save))
