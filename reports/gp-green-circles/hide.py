"""Hide spells of clear dates, choose the settings in three ways, and predict what was hidden."""

import json

import jax
import numpy as np
from model import CONFIG as MODEL
from model import GRID, HERE, NOISE, evidence_table, group, looks, pack, predict
from scipy.special import logsumexp, ndtr

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one(fold, count):
    day, index = looks()
    side = int(np.sqrt(len(index)))
    index = index.reshape(side, side, -1)[
        :: CONFIG["every"], :: CONFIG["every"]
    ].reshape(-1, len(day))
    dates = np.flatnonzero(np.isfinite(index).mean(0) > CONFIG["share"])
    hidden = dates[(np.arange(len(dates)) // CONFIG["spell"]) % CONFIG["folds"] == fold]
    keep = np.setdiff1d(np.arange(len(day)), hidden)
    if count:  # only so many dates, spread at random
        keep = np.sort(
            np.random.default_rng((CONFIG["seed"], fold)).choice(
                np.setdiff1d(dates, hidden), count, replace=False
            )
        )
    seen = pack(day[keep], index[:, keep])
    table = evidence_table(seen, MODEL["batch"])
    share, weight = group(table)
    pixels = np.arange(len(table))
    best, own = np.zeros_like(table), np.zeros_like(table)
    best[:, table.sum(0).argmax()] = own[pixels, table.argmax(1)] = 1.0
    truth, said = index[:, hidden], {}
    there = np.isfinite(truth)
    every = jax.jit(
        jax.vmap(jax.vmap(predict, (0, None, None, None, None)), (None, 0, 0, 0, None))
    )
    parts = [
        every(GRID, *(a[i : i + MODEL["batch"]] for a in seen), day[hidden])
        for i in range(0, len(table), MODEL["batch"])
    ]
    mean, var = (
        np.concatenate([np.asarray(p[k]) for p in parts]) for k in (0, 1)
    )  # (P, G, hidden)
    sd = np.sqrt(var + NOISE**2)
    z = (np.nan_to_num(truth)[:, None] - mean) / sd
    for way, w in dict(
        shared=best, own=own, group=np.where(weight > CONFIG["least_weight"], weight, 0)
    ).items():
        w = w / w.sum(1, keepdims=True)
        off = truth - np.einsum("pg,pgh->ph", w, mean)
        with np.errstate(divide="ignore"):
            nats = logsumexp(
                np.log(w)[..., None]
                - 0.5 * z**2
                - np.log(sd)
                - 0.5 * np.log(2 * np.pi),
                1,
            )
        below = np.einsum("pg,pgh->ph", w, ndtr(z))
        said[way] = dict(
            square=float((off[there] ** 2).sum()),
            nats=float(nats[there].sum()),
            inside=int((np.abs(below[there] - 0.5) < 0.45).sum()),
        )
    return dict(
        fold=fold,
        looks=count,
        readings=int(there.sum()),
        fitted=float(seen[2].sum(1).mean()),
        ways=said,
        shared=np.exp(GRID[table.sum(0).argmax()]).tolist(),
        edge=float((share.reshape(MODEL["sizes"][2], -1)[:, [0, -1]]).sum()),
    )


if __name__ == "__main__":
    from hide import (
        one as job,
    )  # the processes need it from a module, not from the script that runs

    rows = run_jobs(
        job,
        [(fold, count) for count in CONFIG["looks"] for fold in range(CONFIG["folds"])],
    )
    table = []
    for count in CONFIG["looks"]:
        mine = [r for r in rows if r["looks"] == count]
        n = sum(r["readings"] for r in mine)
        total = {
            way: {
                k: sum(r["ways"][way][k] for r in mine) / n
                for k in ("square", "nats", "inside")
            }
            for way in mine[0]["ways"]
        }
        table.append(
            dict(
                looks=float(np.mean([r["fitted"] for r in mine])),
                readings=n,
                ways={
                    w: dict(rmse=v["square"] ** 0.5, nats=v["nats"], inside=v["inside"])
                    for w, v in total.items()
                },
            )
        )
        print(json.dumps(table[-1]))
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/hide.json").write_text(json.dumps(dict(rows=rows, table=table)))
