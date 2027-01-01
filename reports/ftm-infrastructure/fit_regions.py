"""The split of 22.7: a network says whether a tile holds a pad. It is judged once on
random tiles of the fields it knows, and once on a field that it has never seen."""

import json

import numpy as np
from fields import FETCH, HERE, Field
from judge_tile import chances, teach

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SIDE = read_settings(HERE / "fetch_tiles.py")["pixels"]


def cut(field, rng):
    """Random tiles of a field that don't overlap, and whether the middle of a pad lies
    in each."""
    n = field.side // SIDE
    at = np.stack(
        np.unravel_index(rng.permutation(n * n)[: CONFIG["tiles"]], (n, n)), 1
    )
    holds = np.zeros((n, n), bool)
    middle = (field.middles // SIDE).astype(int)
    middle = middle[((middle >= 0) & (middle < n)).all(1)]
    holds[tuple(middle.T)] = True
    light = [
        field.seen[:, r * SIDE : (r + 1) * SIDE, c * SIDE : (c + 1) * SIDE]
        for r, c in at
    ]
    return np.stack(light), holds[tuple(at.T)].astype(int)


if __name__ == "__main__":
    c, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    got = [cut(Field(name), rng) for name in FETCH["fields"]]
    seen, holds = (np.concatenate(part) for part in zip(*got, strict=True))
    where = np.repeat(np.arange(len(got)), [len(g[1]) for g in got])
    splits = dict(
        tiles=rng.permutation(np.arange(len(where)) % c["folds"]), fields=where
    )
    right = {}
    for name, fold in splits.items():
        right[name] = np.zeros(len(where), bool)
        for k in np.unique(fold):
            out = fold == k
            judge = teach(
                seen[~out], holds[~out], c["seed"] + int(k), kinds=2, passes=c["passes"]
            )
            right[name][out] = chances(judge, seen[out]).argmax(1) == holds[out]
            print(name, k, right[name][out].mean().round(3), flush=True)
    of = lambda v: {
        "all": float(v.mean()),
        **{n: float(v[where == k].mean()) for k, n in enumerate(FETCH["fields"])},
    }
    share = of(holds)
    guess = {k: max(v, 1 - v) for k, v in share.items()}
    result = dict(
        share=share,
        guess=guess,
        many=len(where),
        **{k: of(v) for k, v in right.items()},
    )
    print(result)
    (HERE / "fits/regions.json").write_text(json.dumps(result))
