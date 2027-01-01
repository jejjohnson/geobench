"""The scores of 22.3: each network of `fit_tiles.py` on the scenes it didn't see and on
the places that experts checked, and a straight rule from a few numbers of a tile."""

import json

import numpy as np
from fields import HERE
from fit_tiles import CONFIG as TILES, checked
from judge_tile import KINDS, averaged, tiles
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NONE = KINDS.index("none")


def numbers(seen):
    """The mean and the scatter of each band of a tile, and a few of its percentiles."""
    flat = seen.reshape(*seen.shape[:2], -1)
    ends = np.percentile(flat, CONFIG["percentiles"], axis=2)
    return np.concatenate([flat.mean(2), flat.std(2), *ends], 1)


def straight(x, kind, weight, ridge):
    """Weights of a softmax of straight scores, (number + 1, kind), that minimise the
    weighted loss of the page."""
    x, n = np.c_[x, np.ones(len(x))], len(KINDS)
    one, w = np.eye(n)[kind], weight[kind] / weight[kind].sum()

    def loss(flat):
        a = flat.reshape(-1, n)
        score = x @ a
        miss = logsumexp(score, axis=1) - score[np.arange(len(kind)), kind]
        slope = x.T @ (w[:, None] * (softmax(score, 1) - one))
        a0 = np.r_[a[:-1], np.zeros((1, n))]
        return w @ miss + ridge * (a0**2).sum() / 2, (slope + ridge * a0).ravel()

    start = np.zeros(x.shape[1] * n)
    return minimize(
        loss, start, jac=True, method="L-BFGS-B", options={"maxiter": CONFIG["steps"]}
    ).x.reshape(-1, n)


def rival(seen, kind, fold, other):
    """The straight rule on the same splits as the networks."""
    x, y = numbers(seen), numbers(other)
    mine, theirs = np.zeros((len(kind), len(KINDS))), []
    for k in range(TILES["folds"]):
        out = fold == k
        mid, wide = x[~out].mean(0), x[~out].std(0)
        count = np.bincount(kind[~out], minlength=len(KINDS))
        weight = (count.mean() / count) ** TILES["variants"]["all"]["rare"]
        a = straight((x[~out] - mid) / wide, kind[~out], weight, CONFIG["ridge"])
        read = lambda v, a=a, mid=mid, wide=wide: softmax(
            np.c_[(v - mid) / wide, np.ones(len(v))] @ a, 1
        )
        mine[out] = read(x[out])
        theirs.append(read(y))
    return mine, np.array(theirs)


def scored(chance, truth):
    """Right answers, and for each kind the share found, the share right among the
    answers, and the average precision."""
    said, n = chance.argmax(1), len(KINDS)
    table = np.zeros((n, n), int)
    np.add.at(table, (truth, said), 1)
    return dict(
        right=float((said == truth).mean()),
        found=(np.diag(table) / table.sum(1)).tolist(),
        sure=(np.diag(table) / np.maximum(table.sum(0), 1)).tolist(),
        average=averaged(chance, truth),
        table=table.tolist(),
    )


def at_share(chance, truth, k):
    """Lines on the chance of a kind: how many of its tiles pass, and how many of the
    tiles without a site."""
    mine, empty = (
        np.sort(chance[truth == k, k])[::-1],
        np.sort(chance[truth == NONE, k]),
    )
    lines = mine[(np.array(CONFIG["found"]) * len(mine)).astype(int) - 1]
    return (1 - np.searchsorted(empty, lines) / len(empty)).tolist()


if __name__ == "__main__":
    seen, kind, _, place = tiles()
    other, truth = checked(place)
    got = {}
    for name in TILES["variants"]:
        with np.load(HERE / f"fits/tiles/{name}.npz") as file:
            got[name] = [file[k].astype(float) for k in ("mine", "theirs")] + [
                file["fold"]
            ]
    got["numbers"] = [*rival(seen, kind, got["all"][2], other), got["all"][2]]
    out = {}
    for name, (mine, theirs, _) in got.items():
        each = [scored(one, truth) for one in theirs]
        # a kind that isn't among the places, as the pads aren't among the experts', has
        # no average precision
        mean = lambda k, each=each: [
            None if None in row else float(np.mean(row))
            for row in zip(*(np.atleast_1d(e[k]).tolist() for e in each), strict=True)
        ]
        out[name] = dict(
            mine=scored(mine, kind),
            theirs=dict(
                right=mean("right")[0], found=mean("found"), average=mean("average")
            ),
        )
        print(
            name,
            "{:.3f} {:.3f}".format(
                out[name]["mine"]["right"], out[name]["theirs"]["right"]
            ),
            np.round(out[name]["mine"]["average"], 2),
            np.round(np.array(out[name]["theirs"]["average"], float), 2),
        )
    out["alarms"] = {
        q: at_share(got["all"][0], kind, k) for k, q in enumerate(KINDS) if k != NONE
    }
    # a few places lie in two scenes that overlap, and then perhaps in two folds
    fold, mine = got["all"][2], got["all"][0].argmax(1)
    wide = np.cos(np.radians(place[:, 1]))[:, None]
    east = (place[:, None, 0] - place[None, :, 0]) * wide * 111.32  # km
    far = np.hypot(east, (place[:, None, 1] - place[None, :, 1]) * 111.32)
    twice = ((far < CONFIG["same"]) & (fold[:, None] != fold[None])).any(1)
    out["twice"] = dict(
        tiles=int(twice.sum()),
        right=float((mine == kind).mean()),
        without=float((mine == kind)[~twice].mean()),
    )
    print(out["twice"])
    out["counts"] = dict(
        mine=np.bincount(kind).tolist(), theirs=np.bincount(truth).tolist()
    )
    (HERE / "fits/kinds.json").write_text(json.dumps(out))
