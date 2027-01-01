"""Writes `fits/trust.json`: how wrong the smooth plume is, and what each cell counts
for, so that the chances of the places are right on average in worlds where we know the
leak."""

import json

import numpy as np
from field import LEAKS, SIDE, Field, Pictures
from scipy.special import logsumexp
from who import LEARNED, Who, chances, places, read_at

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
LEARN = range(LEAKS["learn"])  # the worlds that nothing is judged on


def score(torn):
    """The mean logarithm of the chance that goes to the square of 100 m with the leak,
    for each trust."""
    who = Who(torn, 1.0)
    pictures = Pictures(CONFIG["seed"], LEARN)
    got, number = [], 0
    while len(got) < CONFIG["pictures"]:
        # anywhere, and not at a site, so that the sites can't help
        place = pictures.rng.uniform(0.1 * SIDE, 0.9 * SIDE, 2)
        case = pictures.draw(place, number)
        number += 1
        if case is None:
            continue
        _, raw, prior = who.parts(case["seen"], case["told_turn"], case["told_wind"])
        row = []
        for trust in CONFIG["trust"]:
            chance = places(trust * raw + prior)
            row.append(read_at(chance, [place])[0] - logsumexp(chance))
        got.append(row)
    return dict(torn=torn, of=dict(score=np.mean(got, 0).tolist()))


def score_slack(part, torn, trust):
    """The logarithm of the chance that goes to the right site, or to nobody, for each
    slack; for leaks at our sites and, now and then, on no map."""
    who, field = Who(torn, trust), Field()
    pictures = Pictures([CONFIG["seed"], 1 + part], LEARN)
    rng, got, number = pictures.rng, [], 50 * part
    flat = np.ones(len(field.sites))
    while len(got) < CONFIG["pictures"]:
        nobody = rng.uniform() < CONFIG["nobody"]
        site = -1 if nobody else rng.integers(len(flat))
        place = rng.uniform(0, SIDE, 2) if nobody else field.sites[site]
        case = pictures.draw(place, number)
        number += 1
        if case is None:
            continue
        found = places(who(case["seen"], case["told_turn"], case["told_wind"])[1])
        rule = flat, CONFIG["nobody"]
        got.append(
            [
                np.log(chances(found, field.sites, *rule, slack)[site + 1])
                for slack in CONFIG["slack"]
            ]
        )
    return dict(part=part, of=dict(score=np.mean(got, 0).tolist()))


if __name__ == "__main__":
    made = run_jobs(score, [(t,) for t in CONFIG["torn"]])
    table = np.array([m["of"]["score"] for m in made])
    i, j = np.unravel_index(table.argmax(), table.shape)
    best = dict(torn=CONFIG["torn"][i], trust=CONFIG["trust"][j])
    made = run_jobs(score_slack, [(k, *best.values()) for k in range(4)])
    row = np.mean([m["of"]["score"] for m in made], 0)
    best["slack"] = CONFIG["slack"][int(row.argmax())]
    print(table.round(2), row.round(2), best)
    LEARNED.write_text(json.dumps(best | dict(table=table.tolist(), row=row.tolist())))
