"""The numbers of tutorial 13.3: the hottest day of the summer in the Alps, on maps that know the height, the sea, the valleys, the woods and the towns, or none of them."""

import json

import numpy as np
from fields import CONFIG as FIELDS, HERE, again, ball, draw, learn, said, sheet
from fit_location import told
from heat import alps, judged, votes_of
from rain import CONFIG as RAIN

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
# the features of each model beside the constant; "line" has the height and no field for the location
SETS = {
    "none": [],
    "line": ["height"],
    "height": ["height"],
    "sea": ["height", "sea"],
    "valley": ["height", "valley"],
    "three": ["height", "sea", "valley"],
    "trees": ["height", "sea", "trees"],
    "towns": ["height", "sea", "towns"],
}
MAPS = ("none", "height", "sea")


def features(land, height):
    """What the land is like at some places, each in a unit in which a step of 1 is large."""
    high = np.asarray(height, float) / 1000
    return dict(
        height=high,  # km
        # how far the place lies above the land around it, km: below zero in a valley
        valley=high - np.asarray(land["hills"], float) / 1000,
        # 1 at the shore, and fading away inland
        sea=np.exp(-np.asarray(land["sea"], float) / CONFIG["fade"]),
        trees=np.asarray(land["trees"], float),  # share of the land around
        towns=np.asarray(land["towns"], float),
    )


def design(every, names):
    n = len(every["height"])
    return np.stack([np.ones(n), *(every[k] for k in names)], 1)


def model(name):
    """The priors of a set of features: a field and an own bit for all three numbers, and coefficients for the location alone."""
    names = SETS[name]
    reach = [[CONFIG["reach"]] * len(names), *[[0.0] * len(names)] * 2]
    return sheet("heat", [0 if name == "line" else 1, 1, 1], reach, [1, 1, 1])


def rows(nats, chance, off, parts):
    """The score, the share of years above their heights, and the typical error of the location, for each part of the stations."""
    out = {}
    for k, p in parts.items():
        n, c = nats[p], chance[p]
        seen = np.isfinite(n)
        out[k] = dict(
            stations=int(p.sum()),
            nats=float(n[seen].mean()),
            passed=[float(100 * (c[seen] < r).mean()) for r in RAIN["rare"]],
            off=float(np.sqrt((off[p] ** 2).mean())),
        )
    return out


if __name__ == "__main__":
    where, y = alps()
    X, votes = ball(where.lat, where.lon), votes_of(y, seed=CONFIG["seed"])
    middle, sure = said(votes)
    here = features(where, where.altitude)
    high = here["height"] > CONFIG["high"]
    parts = dict(all=high | True, low=~high, high=high)
    cells = np.genfromtxt(HERE / "data/alps_cells.csv", delimiter=",", names=True)
    C, there = ball(cells["lat"], cells["lon"]), features(cells, cells["height"])
    blocks = np.array_split(np.arange(len(C)), CONFIG["blocks"])
    folds = np.random.default_rng(CONFIG["seed"]).permutation(len(y)) % CONFIG["folds"]
    out, maps = {}, {}
    for name, names in SETS.items():
        F, G, s = design(here, names), design(there, names), model(name)
        fit = learn(votes, X, s, F, seed=CONFIG["seed"])
        nats, chance = (np.full(y.shape, np.nan) for _ in range(2))
        off, guess = np.empty(len(y)), np.empty((len(y), 3))
        worst = np.inf  # what the draws of the dials are worth without a tenth of the stations, in the worst tenth
        for k in range(CONFIG["folds"]):
            left = folds == k
            fold = again(fit, votes.without(left), seed=CONFIG["seed"])
            worst = min(worst, fold.worth())
            d = draw(fold, X[left], F[left], seed=CONFIG["seed"])
            nats[left], chance[left] = judged(d, y[left])
            guess[left] = told(d[..., 0])
            off[left] = guess[left, 0] - middle[left, 0]
        # what each feature is worth, °C per unit
        only = draw(fit, None, np.eye(F.shape[1]), own=False, field=False, seed=CONFIG["seed"])
        slopes = told(only[:, 1:, 0] - FIELDS["kinds"]["heat"]["centre"][0])
        out[name] = dict(
            evidence=fit.evidence,
            worth=fit.worth(),
            worth_left=worst,
            told=fit.told(),
            slopes=dict(zip(names, slopes.tolist(), strict=True)),
            tests=rows(nats, chance, off, parts),
            guess=guess.tolist(),
        )
        print(name, round(fit.evidence, 1), round(fit.worth()), np.round(slopes, 2).tolist(), {k: (r["off"], r["nats"], r["passed"]) for k, r in out[name]["tests"].items()}, flush=True)
        if name in MAPS:
            see = lambda G, **how: np.concatenate(
                [told(draw(fit, C[b], G[b], own=False, **how, seed=CONFIG["seed"])[..., 0]) for b in blocks]
            )
            maps[name] = see(G)
            if names:
                maps[f"{name}_field"] = see(np.zeros_like(G)) - FIELDS["kinds"]["heat"]["centre"][0]
        if name in ("none", "height"):
            # a network that never climbs a mountain, asked about the high stations
            valley = learn(votes.without(high), X, s, F, seed=CONFIG["seed"])
            d = draw(valley, X[high], F[high], seed=CONFIG["seed"])
            nats, chance = judged(d, y[high])
            g = told(d[..., 0])
            out[name]["climbed"] = rows(nats, chance, g[:, 0] - middle[high, 0], dict(all=np.full(high.sum(), True)))["all"] | dict(guess=g.tolist())
            print("  climbed", {k: v for k, v in out[name]["climbed"].items() if k != "guess"}, flush=True)
    out = dict(
        models=out,
        stations=dict(middle=middle[:, 0].tolist(), sure=sure[:, 0].tolist(), high=high.tolist()),
        # a line through all stations, without any map
        line=np.polyfit(here["height"], middle[:, 0], 1).tolist(),
        years=int(np.isfinite(y).sum()),
    )
    (HERE / "fits/covariates.json").write_text(json.dumps(out))
    np.savez_compressed(HERE / "fits/covariates.npz", **{k: v.astype("f4") for k, v in maps.items()})
