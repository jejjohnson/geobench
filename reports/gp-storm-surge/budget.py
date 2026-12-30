"""The same computing time in two ways: all of it on fine runs, or a part of it on coarse ones."""

import json
import time

import numpy as np
from model import fit_alone, fit_two, predict_alone, predict_two, runs, scores, unit
from surge import HERE

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(budget, repeat):
    r = runs()
    start, new, truth = time.perf_counter(), unit(r["test"]), r["test_level"]
    mine = slice(repeat * budget, (repeat + 1) * budget)
    X, Y = unit(r["fine"][mine]), r["fine_level"][mine]
    middle, spread = Y.mean(0), Y.std(0)
    s = fit_alone(X, (Y - middle) / spread)
    mean, var = predict_alone(s, X, (Y - middle) / spread, new)
    said = dict(fine=scores(truth, middle + spread * mean, spread**2 * var))
    keep, many = budget - CONFIG["given"], CONFIG["given"] * CONFIG["exchange"]
    part = slice(repeat * many, (repeat + 1) * many)
    coarse = r["coarse_level"][part]
    middle, spread = coarse.mean(0), coarse.std(0)
    X = np.concatenate([unit(r["coarse"][part]), X[:keep]])
    Y = (np.concatenate([coarse, Y[:keep]]) - middle) / spread
    fine = np.r_[np.zeros(many), np.ones(keep)]
    s = fit_two(X, Y, fine)
    for name, there in dict(
        both=None, there=(r["coarse_at_test"] - middle) / spread
    ).items():
        mean, var = predict_two(s, X, Y, fine, new, there)
        said[name] = scores(truth, middle + spread * mean, spread**2 * var)
    settings = {k: np.asarray(v).tolist() for k, v in s.items()}
    return dict(
        budget=budget,
        repeat=repeat,
        rmse=[round(v["rmse"], 3) for v in said.values()].__str__(),
        seconds=time.perf_counter() - start,
        ways=said,
        settings=settings,
    )


if __name__ == "__main__":
    from budget import one as job

    r = runs()
    tasks = [
        (b, k)
        for b in CONFIG["budgets"][::-1]
        for k in range(min(CONFIG["repeats"], len(r["fine"]) // b))
    ]
    rows = run_jobs(job, tasks)
    table = []
    for b in CONFIG["budgets"]:
        mine = [row["ways"] for row in rows if row["budget"] == b]
        table.append(
            dict(
                budget=b,
                ways={
                    w: {
                        k: float(
                            np.sqrt(np.mean([m[w][k] ** 2 for m in mine]))
                            if k == "rmse"
                            else np.mean([m[w][k] for m in mine])
                        )
                        for k in mine[0][w]
                    }
                    for w in mine[0]
                },
            )
        )
        print(json.dumps(table[-1]))
    raw = float(np.sqrt(((r["coarse_at_test"] - r["test_level"]) ** 2).mean()))
    guess = float(np.sqrt(((r["fine_level"].mean(0) - r["test_level"]) ** 2).mean()))
    print("coarse run itself", raw, "the mean of the fine runs", guess)
    (HERE / "fits/budget.json").write_text(
        json.dumps(dict(rows=rows, table=table, raw=raw, guess=guess))
    )
