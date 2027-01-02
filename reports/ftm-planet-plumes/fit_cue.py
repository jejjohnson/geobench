"""The numbers of tutorial 34.4: how often a sharp satellite finds a plume where the wide
one did, a hunt for plumes with a limited number of looks, and a count of the total."""

import numpy as np
from cue import CONFIG as CUE, kind, looks, targets
from orbits import save

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KINDS = len(CUE["classes"]) + 1


def odds(d):
    """The share of looks with a plume and their mean methane, by TROPOMI's plumes near
    the look and by how far the nearest one is."""
    out = {}
    for k, name in enumerate(CONFIG["names"]):
        own = d["of"] == k
        hit, found = d["plumes"][own] > 0, d["found"][own]
        classes = kind(d["near"][own])
        ring = np.digitize(d["far"][own], CONFIG["rings"])
        by = lambda of, n: dict(
            looks=np.bincount(of, minlength=n),
            hit=[hit[of == j].mean() for j in range(n)],
            found=[found[of == j].mean() for j in range(n)],
        )
        out[name] = dict(
            near=by(classes, KINDS), ring=by(ring, len(CONFIG["rings"]) + 1)
        )
    return out


def beliefs(t, use, classes, kinds):
    """What the places of `use` teach about each class: the chance of a plume as a beta
    law (a, b), the methane of a look with one, and the mean and the spread of a look."""
    out = []
    for c in range(kinds):
        parts = [t["looks"][k] for k in np.flatnonzero(use & (classes == c))]
        every = np.concatenate(parts)
        share = np.array([(p > 0).mean() for p in parts])
        mean = share.mean()
        # the spread of the places' own chances, without the luck of few looks
        luck = np.mean([mean * (1 - mean) / len(p) for p in parts])
        own = max(share.var() - luck, CONFIG["floor"] * mean * (1 - mean))
        size = mean * (1 - mean) / own - 1
        means = np.array([p.mean() for p in parts])
        out.append(
            (
                mean * size,
                (1 - mean) * size,
                every[every > 0].mean(),
                means.mean(),
                every.std(),
            )
        )
    return np.array(out)


def halves(t, rng):
    """Two halves of the world, made of blocks. What one half says about the classes is
    used for the places of the other."""
    size = CONFIG["block"]
    block = np.stack([np.floor(t[k] / size) for k in ("latitude", "longitude")], 1)
    _, of = np.unique(block, axis=0, return_inverse=True)
    return rng.integers(2, size=of.max() + 1)[of.ravel()] == 1


def learned(t, half, classes, kinds):
    """The beliefs for each place, from the half of the world that it is not in."""
    sides = [beliefs(t, half, classes, kinds), beliefs(t, ~half, classes, kinds)]
    return np.where(half[:, None], sides[1][classes], sides[0][classes])


def hunt(t, rule, rng):
    """The share of the methane at all places that has been found after each round. Every
    look takes the next of the real looks at its place, shuffled."""
    places = len(t["looks"])
    mean = np.array([p.mean() for p in t["looks"]])
    left = np.array([len(p) for p in t["looks"]])
    order = [rng.permutation(p) for p in t["looks"]]
    half, classes = halves(t, rng), kind(t["near"])
    if rule == "blind":  # hunts as the clever one does, without TROPOMI
        classes = np.zeros(places, int)
    a, b, size, *_ = learned(t, half, classes, classes.max() + 1).T
    tried, seen = np.zeros(places, int), np.zeros(places, bool)
    found, luck = [0.0], rng.random(places) * 1e-6
    for _ in range(CONFIG["rounds"]):
        if rule == "random":
            value = rng.random(places)
        elif (
            rule == "list"
        ):  # down the list of TROPOMI's busiest places, again and again
            value = t["near"] - tried * 1000.0 + luck
        elif rule == "known":  # back to where there was gas before, else down the list
            value = np.where(seen, 1e4, t["near"] - tried * 1000.0) + luck
        else:  # the methane that the next look is expected to add
            value = np.where(seen, 0, a / (a + b + tried) * size) + luck
        value[tried >= left] = -np.inf
        for k in np.argpartition(-value, CONFIG["round"])[: CONFIG["round"]]:
            seen[k] |= order[k][tried[k]] > 0
            tried[k] += 1
        found.append(mean[seen].sum() / mean.sum())
    return found


def split(part, in_class, budget):
    """How many of `budget` looks each class gets: a few each, and then always one more
    where it takes most from the error of the total, as long as the class has places."""
    few = CONFIG["few"]
    of = np.repeat(np.arange(len(part)), in_class - few)
    n = np.concatenate([np.arange(few, top) for top in in_class])
    best = np.argsort(-part[of] / np.sqrt(n * (n + 1.0)))[: budget - few * len(part)]
    return few + np.bincount(of[best], minlength=len(part))


def census(t, rng):
    """The total of all places from one look at some of them, over the true total, for
    three ways to choose the places."""
    places, classes = len(t["looks"]), kind(t["near"])
    truth = sum(p.mean() for p in t["looks"])
    half = halves(t, rng)
    spread = learned(t, half, classes, KINDS)[:, 4]
    one = np.array([rng.choice(p) for p in t["looks"]])
    in_class = np.bincount(classes, minlength=KINDS)
    out = {}
    for name in ("random", "busy", "shared", "doubt"):
        row = []
        for budget in CONFIG["budgets"]:
            if name == "random":
                row.append(one[rng.permutation(places)[:budget]].mean() * places)
                continue
            if name == "busy":  # the busiest places, as if they were the world
                first = np.argsort(-t["near"] - rng.random(places))[:budget]
                row.append(one[first].mean() * places)
                continue
            weight = spread if name == "doubt" else np.ones(places)
            part = np.bincount(classes, weight, KINDS)
            total = 0.0
            for c, n in enumerate(split(part, in_class, budget)):
                pick = rng.permutation(np.flatnonzero(classes == c))[:n]
                total += one[pick].mean() * in_class[c]
            row.append(total)
        out[name] = np.array(row) / truth
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    d = looks()
    t = targets(d)
    classes = kind(t["near"])
    mean = np.array([p.mean() for p in t["looks"]])
    out = dict(odds=odds(d))
    out["places"] = dict(
        count=len(mean),
        looks=sum(len(p) for p in t["looks"]),
        total=mean.sum(),
        classes=np.bincount(classes),
        share=np.bincount(classes, mean) / mean.sum(),
        top=np.sort(mean)[::-1][: len(mean) // 100].sum() / mean.sum(),
    )
    out["hunt"] = {
        rule: np.quantile(
            [hunt(t, rule, rng) for _ in range(CONFIG["repeats"])], [0.5, 0.05, 0.95], 0
        )
        for rule in ("random", "blind", "known", "list", "clever")
    }
    tries = [census(t, rng) for _ in range(CONFIG["draws"])]
    out["census"] = {
        name: dict(
            middle=np.median([c[name] for c in tries], 0),
            range=np.quantile([c[name] for c in tries], [0.05, 0.95], 0),
            off=np.sqrt(np.mean([(c[name] - 1) ** 2 for c in tries], 0)),
        )
        for name in tries[0]
    }
    spread = beliefs(t, np.ones(len(mean), bool), classes, KINDS)[:, 4]
    part = np.bincount(classes) * spread
    out["split"] = dict(spread=spread, share=part / part.sum())
    save("cue", out)
    print(out["split"])
    for k, v in out["odds"].items():
        print(k, {a: {c: np.round(e, 3) for c, e in b.items()} for a, b in v.items()})
    print(out["places"])
    for k, v in out["hunt"].items():
        print(
            k,
            np.round(v[0][[2, 4, 8, 16, 32, -1]], 2),
            v[1][8].round(2),
            v[2][8].round(2),
        )
    for k, v in out["census"].items():
        print(k, v["middle"].round(2), v["off"].round(3))
