"""Three ways, 1 to 6 hidden numbers, 30 to 300 profiles: how well do they fill in the deep part of 300 new profiles?

pixi run dvc repro reports/gp-one-number/dvc.yaml:sweep
"""

import json
import time

import numpy as np
from model import HERE, Bayes, Linear, Point, Profiles, score, weight, widening

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = {w.name: w for w in (Linear, Point, Bayes)}


def one(name, many, numbers, draw):
    p = Profiles()
    mine = (
        np.random.default_rng([CONFIG["seed"], draw]).permutation(
            len(p.celsius["fit"])
        )[:many]
        if draw
        else np.arange(many)
    )
    deep, begin = ~p.seen, time.perf_counter()
    way = WAYS[name](p.celsius["fit"][mine], numbers, CONFIG["steps"].get(name, 0))
    row = dict(
        way=name,
        many=many,
        draw=draw,
        numbers=numbers,
        seconds=time.perf_counter() - begin,
        steps=way.steps,
        bound=way.bound,
    )
    wider = widening(
        p.celsius["spare"], *way.fill(p.celsius["spare"], p.seen, CONFIG["infer"]), deep
    )
    mean, var = way.fill(p.celsius["test"], p.seen, CONFIG["infer"])
    row |= score(p.celsius["test"], mean, var, deep) | dict(
        wider=wider,
        levels=np.sqrt(((mean - p.celsius["test"]) ** 2).mean(0)).round(4).tolist(),
    )
    row |= {
        f"{k}_wider": v
        for k, v in score(p.celsius["test"], mean, var, deep, wider).items()
    }
    if name != "linear":
        row["noise"] = (np.exp(way.p["noise"] / 2) * way.scale).round(4).tolist()
    if name == "bayes":
        row["weight"] = weight(way).round(4).tolist()
    return row


if __name__ == "__main__":
    p = Profiles()
    draws = lambda n: range(CONFIG["draws"] if n < len(p.celsius["fit"]) else 1)
    jobs = [
        (w, n, q, d)
        for w in ("point", "bayes")
        for n in reversed(CONFIG["many"])
        for q in reversed(CONFIG["numbers"])
        for d in draws(n)
    ]
    jobs += [
        ("linear", n, q, d)
        for n in CONFIG["many"]
        for q in CONFIG["linear"]
        for d in draws(n)
    ]
    from sweep import (
        one as job,
    )  # the processes need it from a module, not from the script that runs

    rows = run_jobs(job, jobs, cores=CONFIG["jobs"])
    still = score(
        p.celsius["test"],
        p.celsius["fit"].mean(0),
        np.broadcast_to(p.celsius["fit"].var(0), p.celsius["test"].shape),
        ~p.seen,
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/sweep.json").write_text(
        json.dumps(dict(rows=rows, mean=still), indent=1)
    )
