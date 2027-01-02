"""The numbers of tutorial 34.1, first half: a network learns from hand-labelled tiles,
and is tested on tiles of places and orbits that it has never seen."""

import equinox as eqx
import numpy as np
from eye import CONFIG as EYE, ask, look, loudness, train
from orbits import HERE, save
from scores import blocks, caught
from sklearn.metrics import roc_auc_score

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def labelled():
    """Tiles with and without the shape of a plume, and the group that each is in: a
    square of the globe for the plumes, and an orbit for the empty ones."""
    plumes, empty = (
        np.load(HERE / f"data/labels_{k}.npz") for k in ("plumes", "empty")
    )
    gas = np.concatenate([plumes["gas"], empty["gas"]])
    y = np.repeat([1, 0], [len(plumes["gas"]), len(empty["gas"])])
    where = blocks(plumes["latitude"], plumes["longitude"], CONFIG["block"])
    return gas, y, np.concatenate([where, -empty["orbit"]])


def folds(groups, rng):
    """A fold for each tile; tiles of one group are never apart."""
    names = np.unique(groups)
    of = dict(zip(names, rng.permutation(len(names)) % CONFIG["folds"], strict=True))
    return np.array([of[g] for g in groups])


if __name__ == "__main__":
    gas, y, groups = labelled()
    x, loud = look(gas), loudness(gas)
    rng = np.random.default_rng(CONFIG["seed"])
    ways = dict(
        shuffled=rng.integers(CONFIG["folds"], size=len(y)),
        # plumes by place and empty tiles by orbit, each dealt over the folds
        apart=np.concatenate([folds(groups[y == k], rng) for k in (1, 0)]),
    )
    out = dict(count=dict(plumes=int(y.sum()), empty=int((1 - y).sum())))
    out["loud"] = dict(
        area=roc_auc_score(y, loud), caught=caught(loud, y, CONFIG["wrong"])
    )
    for name, fold in ways.items():
        said = np.zeros(len(y))
        for k in range(CONFIG["folds"]):
            test = fold == k
            said[test] = ask(train(x[~test], y[~test], k), x[test])
        out[name] = dict(
            area=roc_auc_score(y, said), caught=caught(said, y, CONFIG["wrong"])
        )
        out[name]["at_half"] = [float((said[y == k] > 0).mean()) for k in (1, 0)]
        print(name, out[name], flush=True)
    second = np.load(HERE / "data/labels_second.npz")
    theirs, kind = look(second["gas"]), second["label"]
    total = np.zeros(len(kind))
    (HERE / "nets").mkdir(exist_ok=True)
    for k in range(EYE["nets"]):
        eye = train(x, y, CONFIG["seed"] + k)
        eqx.tree_serialise_leaves(HERE / f"nets/eye_{k}.eqx", eye)
        total += ask(eye, theirs) / EYE["nets"]
    sure = kind != "empty"
    out["second"] = dict(
        count={k: int((kind == k).sum()) for k in np.unique(kind)},
        called={k: float((total[kind == k] > 0).mean()) for k in np.unique(kind)},
        area=roc_auc_score(kind[sure] == "plume", total[sure]),
    )
    print(out)
    save("eye", out)
