"""The numbers of the page on unusual changes: changes that we plant, and the lava. About three minutes on four cores."""

import json
import time

import numpy as np
from change import (
    HERE,
    KERNEL,
    LENGTHS,
    RIDGES,
    choose,
    island,
    ranked,
    shuffled,
    simple,
)
from scipy.ndimage import binary_dilation

from geobench.tutorials.runs import median_seconds, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
N, PLANTED, TEST, ALARMS = (
    CONFIG["samples"],
    CONFIG["planted"],
    CONFIG["test"],
    CONFIG["alarms"],
)


def judged(scores, bad):
    """For each score: the area under the curve, and the share of bad pairs found when this share of the good ones is flagged."""
    return {
        k: [
            ranked(v, bad),
            *(float((v[bad] > np.quantile(v[~bad], 1 - a)).mean()) for a in ALARMS),
        ]
        for k, v in scores.items()
    }


def everything(x, y, X, Y, held):
    """All scores of pairs X, Y, learned from x, y, and the settings of the kernels, chosen with other real pairs."""
    chosen = {k: choose(f, x, y, *held) for k, f in KERNEL.items()}
    return simple(x, y, X, Y) | {
        k: f(x, y, X, Y, *chosen[k]) for k, f in KERNEL.items()
    }, chosen


def parts(rng, rows, *sizes):
    """Rows of pixels, none of them twice."""
    return np.split(rng.choice(rows, sum(sizes), replace=False), np.cumsum(sizes)[:-1])


def planted(seed):
    """Changes that we plant, far from the lava: some pixels get the after of each other."""
    before, after, land, lava = island()
    away = land & ~binary_dilation(lava, iterations=CONFIG["near"])
    x, y = before[away], after[away].copy()
    changed, learn, held, rest = parts(
        np.random.default_rng(seed), len(x), PLANTED, N, N, TEST
    )
    y[changed] = y[shuffled(changed)]
    test = np.r_[changed, rest]
    scores, chosen = everything(
        x[learn], y[learn], x[test], y[test], (x[held], y[held])
    )
    return dict(found=judged(scores, np.arange(len(test)) < PLANTED), chosen=chosen)


def lava(seed, clean):
    """The lava. We learn from all pixels, or only from those without lava (`clean`)."""
    before, after, land, new = island()
    x, y, bad = before[land], after[land], new[land]
    learn, held = parts(
        np.random.default_rng(seed), np.flatnonzero(~bad) if clean else len(x), N, N
    )
    rest = np.random.default_rng(seed + 100).choice(
        np.setdiff1d(np.flatnonzero(~bad), np.r_[learn, held]), TEST, replace=False
    )
    test = np.r_[np.setdiff1d(np.flatnonzero(bad), np.r_[learn, held]), rest]
    scores, chosen = everything(
        x[learn], y[learn], x[test], y[test], (x[held], y[held])
    )
    return dict(
        found=judged(scores, bad[test]), chosen=chosen, inside=float(bad[learn].mean())
    )


def more(seed, many):
    """Planted changes again, learned from another number of pixels."""
    before, after, land, new = island()
    away = land & ~binary_dilation(new, iterations=CONFIG["near"])
    x, y = before[away], after[away].copy()
    changed, held, rest, learn = parts(
        np.random.default_rng(seed), len(x), PLANTED, N, TEST, many
    )
    y[changed] = y[shuffled(changed)]
    test, name = np.r_[changed, rest], "real or shuffled"
    chosen = choose(KERNEL[name], x[learn], y[learn], x[held], y[held])
    scores = {
        "normal pair": simple(x[learn], y[learn], x[test], y[test])["normal pair"],
        name: KERNEL[name](x[learn], y[learn], x[test], y[test], *chosen),
    }
    return judged(scores, np.arange(len(test)) < PLANTED)


def figures(chosen):
    """One draw for the figures: every score on the whole island, and pairs for the page's code."""
    before, after, land, new = island()
    x, y = before[land], after[land]
    learn, _ = parts(np.random.default_rng(0), len(x), N, N)
    pieces = [
        simple(x[learn], y[learn], x[q], y[q])
        | {k: f(x[learn], y[learn], x[q], y[q], *chosen[k]) for k, f in KERNEL.items()}
        for q in np.array_split(np.arange(len(x)), 10)
    ]
    scores = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    bad = new[land]
    limits = {
        k: [float(np.quantile(v[~bad], q)) for q in CONFIG["levels"]]
        for k, v in scores.items()
    }
    away = land & ~binary_dilation(new, iterations=CONFIG["near"])
    u, v = before[away], after[away].copy()
    changed, learn, held, rest = parts(
        np.random.default_rng(0), len(u), PLANTED, N, N, 2 * N
    )
    v[changed] = v[shuffled(changed)]
    pairs = {
        k: np.c_[u[r], v[r]].round(4).tolist()
        for k, r in dict(planted=changed, learn=learn, held=held, rest=rest).items()
    }
    return dict(
        levels={k: np.digitize(v, limits[k]).tolist() for k, v in scores.items()},
        pairs=pairs,
    )


def common(draws):
    """The setting that most draws chose, for each kernel method."""
    picks = {k: [tuple(d["chosen"][k]) for d in draws] for k in KERNEL}
    return {k: max(set(v), key=v.count) for k, v in picks.items()}


if __name__ == "__main__":
    began, seeds = time.perf_counter(), range(CONFIG["draws"])
    said = dict(alarms=ALARMS, lengths=LENGTHS, ridges=RIDGES)
    said["planted"] = run_jobs(planted, [(s,) for s in seeds])
    said["lava"] = {
        k: run_jobs(lava, [(s, k == "clean") for s in range(many)])
        for k, many in (("all", CONFIG["draws"]), ("clean", CONFIG["clean_draws"]))
    }
    said["sizes"] = {
        n: run_jobs(more, [(s, n) for s in range(CONFIG["size_draws"])])
        for n in CONFIG["sizes"]
    }
    before, after, land, new = island()
    said["counts"] = dict(land=int(land.sum()), lava=int(new.sum()))
    x, y = before[land][: 2 * N], after[land][: 2 * N]
    said["times"] = {
        k: median_seconds(lambda f=f: f(x[:N], y[:N], x, y, 3.0, 1.0), at_least=0.2)
        for k, f in KERNEL.items()
    }
    said["shown"] = figures(common(said["lava"]["all"]))
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/change.json").write_text(json.dumps(said) + "\n")

    mean = lambda draws: {
        k: " ".join(
            f"{np.mean(v):.3f} [{np.min(v):.2f} {np.max(v):.2f}]"
            for v in zip(*(d["found"][k] for d in draws), strict=True)
        )
        for k in draws[0]["found"]
    }
    for name, draws in (("planted", said["planted"]), *said["lava"].items()):
        print(name, *(f"\n  {k:18s} {v}" for k, v in mean(draws).items()))
        print("  chosen", {k: [d["chosen"][k] for d in draws] for k in KERNEL})
    print(
        "lava among the learned",
        np.mean([d["inside"] for d in said["lava"]["all"]]),
        said["counts"],
        said["times"],
    )
    for n, draws in said["sizes"].items():
        print(
            n,
            {k: np.mean([d[k] for d in draws], 0).round(3).tolist() for k in draws[0]},
        )
    print(round(said["seconds"], 1), "s")
