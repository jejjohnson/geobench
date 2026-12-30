"""The numbers of tutorial 14.1: χ(q) and χ̄(q) of every pair of stations, for the heat of summer and the rain of autumn, with ranges from years drawn again.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_tail_dependence
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import tail_dependence
from together import (
    CONFIG as TOGETHER,
    HERE,
    by_year,
    classes,
    days,
    measures,
    pairs,
    range_of,
    ranks,
    redraw,
    season,
    stations,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEVELS = np.array(CONFIG["levels"])
jax.config.update("jax_enable_x64", True)


NAMES = ("too", "chi", "bar")


def pooled(n, over, near):
    """The measures of each class of distances, from the days of all its pairs together."""
    found = [
        measures(n[c].sum(0).astype(float), over[c].sum(0).astype(float)) for c in near
    ]
    return {k: np.array([f[m] for f in found]) for m, k in enumerate(NAMES)}


def told(year, x, i, j, near, weights):
    """The measures of each pair and the means over each class of distances, with their ranges."""
    n, over = by_year(year, ranks(x), LEVELS, i, j)
    middle = measures(n.sum(0), over.sum(0))
    draws = [[], [], []]
    within = []
    for w in weights:
        found = measures(
            np.tensordot(w, n, 1).astype(float),
            np.tensordot(w, over, 1).astype(float),
        )
        for k, m in enumerate(found):
            draws[k].append(m)
        within.append(pooled(np.tensordot(w, n, 1), np.tensordot(w, over, 1), near))
    joint = np.array([over.sum(0)[c, :, 2].sum(0) for c in near])
    return middle, dict(
        pairs={
            k: dict(
                value=np.round(m, 3).tolist(),
                range=np.round(range_of(np.array(d)), 3).tolist(),
            )
            for k, m, d in zip(NAMES[1:], middle[1:], draws[1:], strict=True)
        },
        classes={
            k: dict(
                value=np.round(pooled(n.sum(0), over.sum(0), near)[k], 3).tolist(),
                range=np.round(range_of(np.array([w[k] for w in within])), 3).tolist(),
            )
            for k in NAMES
        },
        joint=joint.tolist(),
    )


if __name__ == "__main__":
    where = stations()
    i, j, away = pairs(where)
    near = classes(away)
    weights = redraw(CONFIG["seed"])
    out = dict(
        levels=LEVELS.tolist(),
        away=np.round(away, 1).tolist(),
        many=near.sum(1).tolist(),
    )
    for kind in ("heat", "rain"):
        year, x = season(kind)
        middle, out[kind] = told(year, x, i, j, near, weights)
        # the library ranks each pair on the days that both have
        ours = tail_dependence(jnp.asarray(x), jnp.asarray(LEVELS))
        gaps = [
            np.abs(np.asarray(a)[:, i, j].T - b)[:, LEVELS <= 0.95].max()
            for a, b in zip(ours, middle[1:], strict=True)
        ]
        print(kind, len(x), "days; ranks by pair or by station differ by", gaps)
        for name, (a, _) in zip(
            ("chi", "bar"), zip(ours, middle[1:], strict=True), strict=True
        ):
            out[kind]["pairs"][name]["value"] = np.round(
                np.asarray(a)[:, i, j].T, 3
            ).tolist()
    # the trap: the season and the trend make any two stations alike
    when, x = days("heat")
    summer = when.month.isin(TOGETHER["summer"])
    year = when.year.to_numpy()
    out["trap"] = {
        name: told(y, r, i, j, near, weights[:2])[1]["classes"]["too"]["value"]
        for name, y, r in (("year", year, x), ("summer", year[summer], x[summer]))
    }
    (HERE / "fits/tail_dependence.json").write_text(json.dumps(out))
    at = [CONFIG["levels"].index(q) for q in CONFIG["told"]]
    for kind in ("heat", "rain"):
        for k in ("too", "chi", "bar"):
            c = out[kind]["classes"][k]
            print(
                kind,
                k,
                [
                    [(v[a], c["range"][m][a]) for a in at]
                    for m, v in enumerate(c["value"])
                ],
            )
    print({k: [[v[a] for a in at] for v in w] for k, w in out["trap"].items()})
