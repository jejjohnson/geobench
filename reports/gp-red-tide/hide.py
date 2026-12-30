"""Hide pieces of the coast for a week, fit again without them, and predict their bottles.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:hide

A piece is 40 km of coast in one of five weeks, with all its bottles. The pieces are dealt to ten folds, and in each fold the
settings are fitted again on what is left. Every method then says how likely each of the five categories is for a new
bottle, and these are scored: `nats` is the mean log of the chance that it gave to the category that came, `fish` and
`seen` are Brier scores for "at least 100,000 cells per litre" and "at least one cell in 3 mL".
"""

import json

import jax.numpy as jnp
import numpy as np
from model import (
    HERE,
    LIKELIHOODS,
    SEED,
    answers,
    as_read,
    chance,
    climb,
    predict,
    read,
)

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FOLDS, PIECE, WEEK = CONFIG["folds"], CONFIG["piece"], CONFIG["week"]
REACH = np.array(CONFIG["reach"])  # for the neighbours


def pieces(where):
    """The number of the piece of each bottle."""
    key = np.floor(where[:, 0] / PIECE).astype(int) * 10 + (
        (where[:, 2] - 1) // WEEK
    ).astype(int)
    return np.unique(key, return_inverse=True)[1]


def folds(where):
    number = pieces(where)
    return np.random.default_rng(SEED).permutation(number.max() + 1)[number] % FOLDS


def neighbours(x, kind, new, most):
    """The mix of categories among the `most` nearest bottles, with half a bottle of each on top."""
    far = (((x[None] - new[:, None]) / REACH) ** 2).sum(2)
    near = np.argsort(far, 1)[:, :most]
    mix = np.stack([(kind[near] == c).sum(1) for c in range(5)], 1) + 0.5
    return mix / mix.sum(1, keepdims=True)


def one(name, fold):
    b = read()
    out = folds(b.where) == fold
    x, new = b.where[~out], b.where[out]
    y = as_read(name, b)
    start = next(
        row["p"]
        for row in json.loads((HERE / "fits/settings.json").read_text())
        if row["name"] == name
    )
    if name == "softmax":
        import softmax

        p, _, f, onehot = softmax.climb(
            x, b.kind[~out], start=start[1:5], steps=CONFIG["steps_softmax"]
        )
        said = softmax.answers(
            *softmax.predict(
                jnp.asarray(p), jnp.asarray(x), onehot, f, jnp.asarray(new)
            )
        )
    else:
        p, _, f = climb(name, x, y[~out], start=start, steps=CONFIG["steps"])
        mean, var = predict(
            LIKELIHOODS[name],
            jnp.asarray(p),
            jnp.asarray(x),
            jnp.asarray(y[~out]),
            f,
            jnp.asarray(new),
        )
        said = (
            chance(mean, var)[:, None]
            if name in ("seen", "fish")
            else answers(name, p, mean, var)
        )
    return dict(
        name=name,
        fold=fold,
        p=np.asarray(p).tolist(),
        rows=np.flatnonzero(out).tolist(),
        said=np.asarray(said).round(6).tolist(),
    )


if __name__ == "__main__":
    b, number = read(), folds(read().where)
    rows = run_jobs(
        one, [(name, k) for name in (*LIKELIHOODS, "softmax") for k in range(FOLDS)]
    )
    tables = {}
    for row in rows:
        table = tables.setdefault(
            row["name"], np.zeros((len(b.kind), len(row["said"][0])))
        )
        table[row["rows"]] = row["said"]
    tables["all"] = np.zeros((len(b.kind), 5))
    for most in (1, 5, 10, 20):
        tables[f"near_{most}"] = np.zeros((len(b.kind), 5))
        for k in range(FOLDS):
            out = number == k
            tables[f"near_{most}"][out] = neighbours(
                b.where[~out], b.kind[~out], b.where[out], most
            )
            tables["all"][out] = (np.bincount(b.kind[~out], minlength=5) + 0.5) / (
                (~out).sum() + 2.5
            )
    fish, seen = (b.kind >= 3).astype(float), (b.kind >= 1).astype(float)
    piece = pieces(b.where)
    scores = {}
    for name, t in tables.items():
        if t.shape[1] == 5:
            nats = np.log(np.maximum(t[np.arange(len(t)), b.kind], 1e-12))
            scores[name] = dict(
                nats=nats,
                fish=(t[:, 3:].sum(1) - fish) ** 2,
                seen=(1 - t[:, 0] - seen) ** 2,
            )
        else:
            scores[name] = {name: (t[:, 0] - (fish if name == "fish" else seen)) ** 2}
    said = {}
    for name, line in scores.items():
        # against the censored likelihood; the error comes from whole pieces, whose bottles share their luck
        said[name] = {k: float(v.mean()) for k, v in line.items()}
        said[name] |= {
            f"{k}_error": float(
                np.sqrt((np.bincount(piece, v - scores["censored"][k]) ** 2).sum())
                / len(v)
            )
            for k, v in line.items()
        }
        print(name, {k: round(v, 3) for k, v in said[name].items()})
    chances = {
        name: (t[:, 3:].sum(1) if t.shape[1] == 5 else t[:, 0])
        for name, t in tables.items()
        if name != "seen"
    }
    bins = {}
    for name, t in chances.items():
        which = np.minimum((t * 5).astype(int), 4)
        bins[name] = [
            dict(
                said=float(t[which == k].mean()),
                came=float(fish[which == k].mean()),
                n=int((which == k).sum()),
            )
            for k in range(5)
            if (which == k).any()
        ]
    (HERE / "fits/hidden.json").write_text(
        json.dumps(
            dict(pieces=int(piece.max() + 1), bottles=len(t), methods=said, bins=bins),
            indent=1,
        )
    )
    np.savez_compressed(HERE / "fits/hidden.npz", **tables)
