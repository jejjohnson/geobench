"""The figures of tutorial 22.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, settings, shot, thin
from judge_tile import KINDS

from geobench.tutorials.settings import read_settings


FIGURES = {
    "softmax": "From scores to chances",
    "guess": "Your guess against the network's",
    "weights": "What the weights do for rare kinds",
    "table": "What is taken for what",
    "bands": "Colours, six bands, or a few numbers",
    "rare": "How many alarms are true",
}
CONFIG = read_settings(__file__)
TILES = settings("fit_tiles")


def examples(light, kind, chance):
    """Tiles of each kind, from easy to hard: those at a few ranks of the chance that
    the network gave to the truth."""
    out = []
    for share in CONFIG["ranks"]:
        for k in range(len(KINDS)):
            at = np.flatnonzero(kind == k)
            at = at[np.argsort(chance[at, k], kind="stable")]
            i = at[int(share * (len(at) - 1))]
            out.append(
                dict(
                    kind=k,
                    chance=thin(chance[i], 3),
                    seen=shot(light[i]),
                    warm=shot(light[i], bands=(5, 3, 2)),
                )
            )
    return out


if __name__ == "__main__":
    f = fit("kinds")
    with np.load(HERE / "tiles.npz") as file:
        light, kind = file["light"], np.array([KINDS.index(k) for k in file["kind"]])
    with np.load(HERE / "fits/tiles/all.npz") as file:
        chance = file["mine"]
    count = np.array(f["counts"]["mine"])
    sets = {k: f[k] for k in (*TILES["variants"], "numbers")}
    few = lambda v: {
        k: thin(v[k], 3) for k in ("right", "found", "sure", "average") if k in v
    }
    draw(
        "tile",
        "methane-tile",
        FIGURES,
        dict(
            kinds=KINDS,
            counts=f["counts"],
            weights=thin((count.mean() / count) ** TILES["variants"]["all"]["rare"], 3),
            tiles=examples(light, kind, chance),
            scores={
                k: {q: few(v[q]) for q in ("mine", "theirs")} for k, v in sets.items()
            },
            table=f["all"]["mine"]["table"],
            twice={k: thin(v, 3) for k, v in f["twice"].items()},
            alarms={k: thin(v, 4) for k, v in f["alarms"].items()},
            found=settings("fit_kinds")["found"],
        ),
    )
