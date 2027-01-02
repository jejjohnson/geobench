"""The numbers of tutorial 34.2: real plumes against artefacts. What tells them apart,
which model does it best at places that it has never seen, and what it says about the
finds of 2021."""

import warnings
from itertools import product
from math import factorial

import numpy as np
from clues import GROUPS, NAMES, table
from eye import ask, eyes, look
from orbits import HERE, save
from scores import blocks, caught
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIELDS = (
    "gas",
    "latitude",
    "longitude",
    "albedo",
    "aerosol",
    "pressure",
    "misfit",
    "east",
    "north",
    "land",
)
COLUMN = {k: j for j, k in enumerate(NAMES)}


def line():
    """A weighted sum of the clues."""
    model = LogisticRegression(C=CONFIG["line"], max_iter=5000, class_weight="balanced")
    return make_pipeline(StandardScaler(), model)


def forest():
    """Many small trees of questions, each on a part of the tiles and the clues."""
    return RandomForestClassifier(
        CONFIG["trees"],
        min_samples_leaf=CONFIG["leaf"],
        max_features=CONFIG["clues"],
        class_weight="balanced",
        random_state=CONFIG["seed"],
        n_jobs=4,
    )


def dealt(groups, rng):
    """A fold for each tile; tiles of one group are never apart."""
    _, of = np.unique(groups, return_inverse=True)
    return (rng.permutation(of.max() + 1) % CONFIG["folds"])[of.ravel()]


def unseen(model, x, y, fold):
    """What a model says about each fold, learned from the others."""
    deal = PredefinedSplit(fold)
    return cross_val_predict(model(), x, y, cv=deal, method="predict_proba")[:, 1]


def reasons(model, x, ground):
    """How much each group of clues moves the answer for each row of `x`, from the mean
    answer on `ground`: Shapley values over the groups."""
    names, n = list(GROUPS), len(GROUPS)
    columns = [[COLUMN[k] for k in GROUPS[g]] for g in names]
    worth = {}
    for on in product((0, 1), repeat=n):
        mixed = np.repeat(ground[None], len(x), 0)
        for take, c in zip(on, columns, strict=True):
            if take:
                mixed[:, :, c] = x[:, None, c]
        flat = model.predict_proba(mixed.reshape(-1, x.shape[1]))[:, 1]
        worth[on] = flat.reshape(len(x), len(ground)).mean(1)
    out = np.zeros((len(x), n))
    for j in range(n):
        for on in worth:
            if on[j]:
                continue
            with_it = (*on[:j], 1, *on[j + 1 :])
            s = sum(on)
            share = factorial(s) * factorial(n - s - 1) / factorial(n)
            out[:, j] += share * (worth[with_it] - worth[on])
    return worth[(0,) * n], out


if __name__ == "__main__":
    warnings.simplefilter("ignore")  # tiles with an empty field
    c, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    d = np.load(HERE / "data/labels_second.npz")
    tiles = {k: d[k] for k in FIELDS}
    kind, y = d["label"], (d["label"] == "plume").astype(int)
    x = table(tiles)
    middle = tiles["latitude"].shape[-1] // 2
    place = np.stack(
        [tiles[k][:, middle, middle] for k in ("latitude", "longitude")], 1
    )
    first = np.mean([ask(n, look(tiles["gas"])) for n in eyes()], 0)
    where = blocks(tiles["latitude"], tiles["longitude"], c["block"])
    every = np.arange(len(NAMES))
    without = lambda g: np.array([j for j in every if NAMES[j] not in GROUPS[g]])
    only = lambda g: np.array([j for j in every if NAMES[j] in GROUPS[g]])
    ways = {
        "line": (line, x),
        "forest": (forest, x),
        "place": (forest, place),
        "both": (forest, np.hstack([x, place])),
        **{f"only {g}": (forest, x[:, only(g)]) for g in GROUPS},
        **{f"without {g}": (forest, x[:, without(g)]) for g in GROUPS},
    }
    scores = {k: dict(shuffled=[], apart=[]) for k in ways}
    told = []
    for _ in range(c["repeats"]):
        for how, fold in dict(
            shuffled=dealt(np.arange(len(y)), rng), apart=dealt(where, rng)
        ).items():
            for name, (model, z) in ways.items():
                said = unseen(model, z, y, fold)
                scores[name][how].append(
                    [roc_auc_score(y, said), *caught(said, y, c["wrong"])]
                )
                if name == "forest" and how == "apart":
                    told.append(said)
    out = dict(
        count={k: int((kind == k).sum()) for k in np.unique(kind)},
        scores={k: {h: np.mean(s, 0) for h, s in v.items()} for k, v in scores.items()},
        spread={k: {h: np.std(s, 0) for h, s in v.items()} for k, v in scores.items()},
        eye=[roc_auc_score(y, first), *caught(first, y, c["wrong"])],
        alone={k: roc_auc_score(y, x[:, j]) for j, k in enumerate(NAMES)},
    )
    said = np.mean(told, 0)
    bins = np.digitize(said, c["bins"])
    out["honest"] = [
        dict(
            said=said[bins == b].mean(),
            true=y[bins == b].mean(),
            count=(bins == b).sum(),
        )
        for b in np.unique(bins)
    ]
    out["pass"] = c["pass"]
    out["passes"] = {
        k: float((said[kind == k] > c["pass"]).mean()) for k in out["count"]
    }
    for k, v in out["scores"].items():
        print(f"{k:28}", v["shuffled"].round(3), v["apart"].round(3))
    print("eye", np.round(out["eye"], 3), out["passes"])
    print(out["honest"])
    save("artefact", out)
    np.savez_compressed(
        HERE / "fits/second.npz",
        clues=x.astype("f4"),
        said=said.astype("f4"),
        first=first.astype("f4"),
    )
