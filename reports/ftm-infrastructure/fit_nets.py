"""Train the networks of 22.2, 22.4, 22.5 and 22.7: `python fit_nets.py field_0 ...`."""

import sys

import numpy as np
import shapely
from fields import CONFIG as FIELDS, HERE, Field
from finder import (
    BANDS,
    CONFIG as FINDER,
    Finder,
    Ground,
    answers,
    every_block,
    restore,
    store,
    train,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def worse(pads, rng, moved=0.0, lost=0.0):
    """A worse list of outlines: each moved by `moved` m in a direction of its own, and
    a share `lost` of them left out."""
    pads = pads[rng.random(len(pads)) >= lost]
    turn = rng.uniform(0, 2 * np.pi, len(pads))
    steps = moved / FIELDS["unit"] * np.stack([np.cos(turn), np.sin(turn)], 1)
    return np.array(
        [
            shapely.transform(p, lambda q, s=s: q + s)
            for p, s in zip(pads, steps, strict=True)
        ]
    )


def grounds(recipe):
    """The ground that a recipe names."""
    out, rng = [], np.random.default_rng(recipe["seed"])
    for name in recipe["fields"]:
        field = Field(name)
        pads = field.pads
        if recipe.get("moved") or recipe.get("lost"):
            pads = worse(pads, rng, recipe.get("moved", 0), recipe.get("lost", 0))
        hidden = FINDER["test"] + FINDER["practice"] if name == "delaware" else ()
        blocks = recipe.get("blocks", {}).get(name) or every_block(field, hidden)
        ground = Ground(field, answers(field, pads), blocks)
        if recipe.get("radar"):
            ground.seen = np.concatenate([field.seen, field.radar])
        out.append(ground)
    return out


if __name__ == "__main__":
    (HERE / "nets").mkdir(exist_ok=True)
    for name in sys.argv[1:] or CONFIG["nets"]:
        recipe = CONFIG["nets"][name]
        seed, uses = recipe["seed"], BANDS[: 8 if recipe.get("radar") else 6]
        net = (
            restore(recipe["start"]) if "start" in recipe else Finder.begin(seed, uses)
        )
        net, path = train(net, grounds(recipe), seed, recipe.get("steps"))
        store(name, net)
        np.save(HERE / f"nets/{name}_path.npy", path.astype("float32"))
        print(name, path[-50:].mean(0).round(3), flush=True)
