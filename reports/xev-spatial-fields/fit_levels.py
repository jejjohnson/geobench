"""The numbers of tutorial 13.4: maps of return levels of the wettest day in Iberia, from three fields that know the land."""

import json

import numpy as np
import pandas as pd
from fields import HERE, ball, draw, learn, sheet
from fit_covariates import design, features
from fit_location import told
from network import level
from rain import gauges, judged, stations, votes_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SETS = {
    "none": [],
    "height": ["height"],
    "trees": ["trees"],
    "land": ["height", "valley", "sea", "trees"],
}


def model(names):
    """Three fields, and slopes in the features for the location and the relative spread."""
    n = len(names)
    reach = [[CONFIG["reach"][0]] * n, [CONFIG["reach"][1]] * n, [0.0] * n]
    return sheet("rain", [1, 1, 1], reach)


def expected(draws, period):
    """The height that a year passes with a chance of 1 / period if we don't know the law, only its draws, for each place: found by halving."""
    low, high = np.full(draws.shape[1], 1.0), np.full(draws.shape[1], 5000.0)
    for _ in range(40):
        mid = np.sqrt(low * high)
        chance = judged(draws, mid[:, None])[1][:, 0]
        low, high = np.where(chance > 1 / period, mid, low), np.where(chance > 1 / period, high, mid)
    return np.sqrt(low * high)


if __name__ == "__main__":
    where, _, y = stations()
    new, tops = gauges()
    land = pd.read_csv(HERE / "data/iberia_land.csv", index_col="station_id")
    cells = np.genfromtxt(HERE / "data/iberia_cells.csv", delimiter=",", names=True)
    X, Z, C = (ball(w.lat, w.lon) for w in (where, new, pd.DataFrame(cells)))
    here, there = (features(land.loc[w.index], w.altitude) for w in (where, new))
    everywhere = features(cells, cells["height"])
    votes, high = votes_of(y, seed=CONFIG["seed"]), there["height"] > CONFIG["high"]
    parts = dict(all=high | True, low=~high, high=high)
    out = {}
    for name, names in SETS.items():
        fit = learn(votes, X, model(names), design(here, names), seed=CONFIG["seed"])
        G = design(there, names)
        nats, chance = judged(draw(fit, Z, G, seed=CONFIG["seed"]), tops)
        seen = np.isfinite(nats)
        only = draw(fit, None, np.eye(len(names) + 1), own=False, field=False, seed=CONFIG["seed"])
        slopes = told(only[:, 1:] - np.asarray(fit.sheet.centre))
        out[name] = dict(
            evidence=fit.evidence,
            worth=fit.worth(),
            told=fit.told(),
            slopes={k: s[:2].tolist() for k, s in zip(names, slopes, strict=True)},
            tests={
                k: dict(
                    years=int(seen[p].sum()),
                    nats=float(nats[p][seen[p]].mean()),
                    # how many years pass a height, against how many should
                    passed={str(r): int((chance[p][seen[p]] < r).sum()) for r in CONFIG["rare"]},
                )
                for k, p in parts.items()
            },
        )
        print(name, round(fit.evidence, 1), round(fit.worth()), out[name]["slopes"], out[name]["tests"], flush=True)

    # `fit` is now the model that knows the land: its maps, all places in one draw
    G = design(everywhere, SETS["land"])
    v = draw(fit, C, G, own=False, many=CONFIG["draws"], seed=CONFIG["seed"])
    rng = np.random.default_rng(CONFIG["seed"])
    bits = np.asarray([fit.told()["own"][i][0] for i in range(3)])
    spots = v + bits * rng.standard_normal(v.shape)
    at = level(v, CONFIG["period"])  # (draw, cell)
    maps = dict(
        # one spot in each cell, with the bit that it shares with nobody
        curves=np.stack([told(level(spots, T)) for T in CONFIG["periods"]], 1),
        steps=np.quantile(level(spots, CONFIG["period"]), np.linspace(0, 1, CONFIG["steps"]), axis=0).T,
        # whole maps of the smooth part
        smooth=told(at),
        some=at[:: len(at) // CONFIG["shown"]][: CONFIG["shown"]],
    )
    middle = np.median(at, 0)
    ladder = np.array(CONFIG["ladder"])
    share = (at[..., None] > ladder).mean(1)  # (draw, height)
    # one town, a gauge that the fit hasn't seen
    town = new.name.str.contains(CONFIG["town"]).to_numpy()
    d = draw(fit, Z[town], design(there, SETS["land"])[town], seed=CONFIG["seed"])
    storm = float(np.nanmax(tops[town]))
    rare = judged(d, np.array([[storm]]))[1][0, 0]
    out = dict(
        models=out,
        ladder=CONFIG["ladder"],
        share=dict(middle=(middle[:, None] > ladder).mean(0).tolist(), draws=told(share).tolist()),
        top=dict(middle=float(middle.max()), draws=told(at.max(1)).tolist()),
        town=dict(
            name=new.name[town].iloc[0],
            storm=storm,
            years=int(np.isfinite(tops[town]).sum()),
            second=float(np.sort(tops[town][np.isfinite(tops[town])])[-2]),
            chance=float(rare),
            levels={str(T): told(level(d[:, 0], T)).tolist() for T in CONFIG["periods"]},
            expected={str(T): float(expected(d, T)[0]) for T in CONFIG["periods"]},
        ),
    )
    (HERE / "fits/levels.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/levels.npz", **{k: v.astype("f4") for k, v in maps.items()})
    print(json.dumps({k: out[k] for k in ("share", "top", "town")}))
