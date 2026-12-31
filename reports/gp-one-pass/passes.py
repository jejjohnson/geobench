"""Every pass on its own: the best settings, the average over all settings, and what they say about the next 240 to 290 km.

Writes `fits/passes.json` and `fits/passes.npz`. Exact on a grid, so there is nothing random except the draws of the average.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import (
    HERE,
    NOISE,
    PRIORS,
    SIZE,
    WIDTH,
    belief,
    passes,
    predict,
    quantiles,
    scores,
    share,
)

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


DRAWS = CONFIG["draws"]
PARTS = CONFIG["parts"]  # km after the last reading that we fit
AXES = dict(size=SIZE, width=WIDTH, noise=NOISE)


def settings(index):
    return tuple(
        float(at[i]) for at, i in zip((SIZE, WIDTH, NOISE), index, strict=True)
    )


def at_best(log):
    return settings(np.unravel_index(log.argmax(), log.shape))


def one(job):
    cycle, x, y, n = job
    return scores(x[:n], y[:n])


def judge(job, log, others, seed):
    """The hidden readings, from each way to treat the settings. An average is scored as one Gaussian with its mean and variance."""
    cycle, x, y, n = job
    x0, y0, new, truth = x[:n], y[:n], x[n:], y[n:]
    ours = log + belief(PRIORS["ours"])
    natural = (
        ours - np.log(SIZE)[:, None, None] - np.log(WIDTH)[:, None] - np.log(NOISE)
    )
    ways = dict(
        evidence=[at_best(log)],
        best=[at_best(ours)],
        natural=[at_best(natural)],
        others=[others],
    )
    rng = np.random.default_rng(seed)
    for name, prior in PRIORS.items():
        p = share(log + belief(prior))
        ways[name] = [
            settings(np.unravel_index(i, p.shape))
            for i in rng.choice(p.size, DRAWS, p=p.ravel())
        ]
    out = {}
    for name, many in ways.items():
        m, v = np.stack([np.stack(predict(x0, y0, new, *s)) for s in many], 1)
        out[name] = np.stack([m.mean(0), v.mean(0) + m.var(0)])
    return new - x0[-1], truth, out, {k: v[0] for k, v in ways.items() if len(v) == 1}


if __name__ == "__main__":
    jobs = passes()
    with ProcessPoolExecutor(4) as pool:
        logs = np.stack(list(pool.map(one, jobs)))
    total = logs.sum(0)
    together = at_best(total)
    p = share(total + belief(PRIORS["ours"]))
    pooled = {
        k: quantiles(p.sum(tuple(i for i in range(3) if i != a)), at).tolist()
        for a, (k, at) in enumerate(AXES.items())
    }
    print(len(jobs), "passes; all together:", together, pooled)
    said = dict(
        together=dict(zip(AXES, together, strict=True)),
        pooled=pooled,
        passes=[],
        ways={},
    )
    ratio = np.log(SIZE)[:, None] * 2 - 3 * np.log(WIDTH)
    kept, collected = {}, {}
    for i, (job, log) in enumerate(zip(jobs, logs, strict=True)):
        far, truth, out, best = judge(job, log, at_best(total - log), i)
        row = dict(
            cycle=job[0],
            n=job[3],
            best={k: v for k, v in best.items() if k != "others"},
        )
        for name, prior in PRIORS.items():
            p = share(log + belief(prior))
            row[name] = {
                k: quantiles(p.sum(tuple(j for j in range(3) if j != a)), at).tolist()
                for a, (k, at) in enumerate(AXES.items())
            }
            flat, order = p.sum(2).ravel(), np.argsort(ratio.ravel())
            row[name]["ratio"] = np.interp(
                (0.05, 0.5, 0.95), np.cumsum(flat[order]), ratio.ravel()[order]
            ).tolist()
        said["passes"].append(row)
        for name, (m, v) in out.items():
            collected.setdefault(name, []).append((far, truth - m, v))
            kept[f"{job[0]}_{name}"] = np.stack([m, np.sqrt(v)]).astype("float32")
        kept[f"{job[0]}_score"] = np.logaddexp.reduce(
            log - 0.5 * (np.log(NOISE / 2) / 0.5) ** 2, axis=2
        ).astype("float32")
    for name, rows in collected.items():
        far, off, v = (np.concatenate(q) for q in zip(*rows, strict=True))
        said["ways"][name] = {}
        for label, (low, high) in PARTS.items():
            k = (far > low) & (far <= high)
            nats = -0.5 * (off[k] ** 2 / v[k] + np.log(2 * np.pi * v[k]))
            said["ways"][name][label] = dict(
                readings=int(k.sum()),
                error=rms(off[k]),
                sd=float(np.sqrt(v[k].mean())),
                inside=float((off[k] ** 2 < 1.96**2 * v[k]).mean()),
                nats=float(nats.mean()),
            )
        worst = np.array(
            [(-0.5 * (o**2 / s + np.log(2 * np.pi * s))).mean() for _, o, s in rows]
        )
        said["ways"][name]["worst_pass"] = float(worst.min())
        print(
            name,
            {
                k: {a: round(b, 2) for a, b in q.items()}
                for k, q in said["ways"][name].items()
                if isinstance(q, dict)
            },
            "worst",
            round(worst.min(), 1),
        )
    covers = {
        name: {
            k: float(
                np.mean(
                    [
                        r[name][k][0] <= said["together"][k] <= r[name][k][2]
                        for r in said["passes"]
                    ]
                )
            )
            for k in AXES
        }
        for name in PRIORS
    }
    r0 = 2 * np.log(together[0]) - 3 * np.log(together[1])
    for name in PRIORS:
        covers[name]["ratio"] = float(
            np.mean(
                [
                    r[name]["ratio"][0] <= r0 <= r[name]["ratio"][2]
                    for r in said["passes"]
                ]
            )
        )
    said["covers"] = covers
    print(covers)
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/passes.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/passes.npz", **kept)
    if "-v" in sys.argv:
        for r in said["passes"]:
            print(
                r["cycle"],
                r["n"],
                [np.round(v, 1).tolist() for v in r["best"].values()],
                np.round(r["ours"]["width"]),
                np.round(r["wide"]["width"]),
            )
