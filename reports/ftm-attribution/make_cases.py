"""Writes `fits/cases.npz`: pictures of leaks that we know, and how well a leak at each
place of the square explains them."""

import numpy as np
from air import HERE
from field import LEAKS, SIDE, Field, Pictures
from fit_trust import LEARN
from who import Who, places

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
JUDGE = range(len(LEARN), LEAKS["count"])  # worlds that `fit_trust.py` didn't see
SETS = ("sites", "kinds", "nobody", "again")
KEPT = ("seen", "place", "rate", "turn", "wind", "told_turn", "told_wind")


def off_the_map(rng, field):
    """A place away from every site."""
    while True:
        place = rng.uniform(0.05 * SIDE, 0.95 * SIDE, 2)
        if np.hypot(*(field.sites - place).T).min() > CONFIG["apart"]:
            return place


def cases(name, part):
    """The pictures of one part of a set, their truth and ln p(y | place)."""
    field = Field()
    pictures = Pictures([CONFIG["seed"], SETS.index(name), part], JUDGE)
    rng, who = pictures.rng, Who()
    weight = field.chance if name == "kinds" else np.ones(len(field.sites))
    spots, each = (None, 1) if name != "again" else CONFIG["again"]
    made, number = [], 0
    for _ in range(spots or CONFIG["part"]):
        site, got = -1, 0
        if name in ("sites", "kinds"):
            site = rng.choice(len(weight), p=weight / weight.sum())
            place = field.sites[site]
        else:
            place = off_the_map(rng, field)
        while got < each:
            case = pictures.draw(place, number)
            number += 1
            if case is None:
                continue
            got += 1
            told = case["seen"], case["told_turn"], case["told_wind"]
            one = {k: np.float32(case[k]) for k in KEPT}
            one |= dict(site=site, places=np.float32(places(who(*told)[1])))
            if name == "sites":
                sure = who(*told, CONFIG["sure"])[1]
                one |= dict(sure=np.float32(places(sure)))
            made.append(one)
    return dict(
        name=name,
        part=part,
        tried=number,
        of={k: np.stack([m[k] for m in made]) for k in made[0]},
    )


if __name__ == "__main__":
    for name in SETS[:-1]:
        if not CONFIG[name] or CONFIG[name] % CONFIG["part"]:
            raise ValueError(f"make_cases.{name} must be a multiple of make_cases.part")
    parts = {name: CONFIG[name] // CONFIG["part"] for name in SETS[:-1]} | {SETS[-1]: 1}
    made = run_jobs(cases, [(name, k) for name in SETS for k in range(parts[name])])
    out = {}
    for name in SETS:
        mine = [m for m in made if m["name"] == name]  # in the order of their parts
        out |= {
            f"{name}_{k}": np.concatenate([m["of"][k] for m in mine])
            for k in mine[0]["of"]
        }
        out[f"{name}_tried"] = sum(m["tried"] for m in mine)
    np.savez_compressed(HERE / "fits/cases.npz", **out)
