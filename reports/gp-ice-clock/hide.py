"""Settings and kernels chosen with the evidence, with single readings or with pieces left out, judged on hidden pieces."""

import json

import jax.numpy as jnp
import numpy as np
from ice import HERE, readings
from model import covariance, fit, left_out, log_density, predict

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def hidden(N, length, seed):
    """Pieces of `length` readings, at random places of a grid of such pieces, until a share of the readings is hidden."""
    rng, pieces = np.random.default_rng([seed, length]), N // length
    chosen = rng.permutation(pieces)[: max(1, round(CONFIG["share"] * pieces))]
    return np.isin(np.arange(N) // length, chosen)


def job(first, kind):
    """One window and one kernel, with every criterion, length and seed."""
    t, y = readings(first, first + CONFIG["windows"][2])
    rows = []
    for length in CONFIG["lengths"]:
        for seed in CONFIG["seeds"]:
            out = hidden(len(t), length, seed)
            old, new, middle = t[~out], t[out], y[~out].mean()
            for criterion in CONFIG["criteria"]:
                s, own = fit(criterion, kind, old, y[~out] - middle, CONFIG["piece"])
                mean, var = predict(kind, s, old, y[~out] - middle, new)
                off = y[out] - middle - mean
                rows.append([length, seed, criterion, own, float(log_density(off, var).mean()), float((off**2).mean()), float((np.abs(off) < 1.6449 * np.sqrt(var)).mean()), np.exp(s).tolist()])
    return dict(first=first, kind=kind, rows=rows)


def table(done):
    """For each length and criterion: the score of a hidden reading, the typical error and the share of 90 % ranges that hold.

    With red noise, and with the kernel that the criterion likes best in each window (`chosen`). `lead` is how much better
    the evidence is than single readings left out, over all kernels, and its standard error between the windows.
    """
    rows = {(w["first"], w["kind"], *r[:3]): r[3:7] for w in done for r in w["rows"]}
    cases = sorted({(k[0], k[3]) for k in rows})
    out = []
    for length in CONFIG["lengths"]:
        for criterion in CONFIG["criteria"]:
            get = lambda w, kind, seed: rows[w, kind, length, seed, criterion]  # noqa: B023
            best = [max(CONFIG["kernels"], key=lambda k: get(w, k, seed)[0]) for w, seed in cases]
            for name, kinds in {"rough": ["rough"] * len(cases), "chosen": best}.items():
                nats, square, inside = np.mean([get(w, k, seed)[1:] for (w, seed), k in zip(cases, kinds, strict=True)], axis=0)
                out.append(dict(length=length, criterion=criterion, kernel=name, nats=nats, error=square**0.5, inside=inside))
        gaps = [np.mean([rows[w, k, length, s, "evidence"][1] - rows[w, k, length, s, "one"][1] for k in CONFIG["kernels"] for s in CONFIG["seeds"]]) for w in sorted({w for w, _ in cases})]
        out.append(dict(length=length, lead=np.mean(gaps), spread=np.std(gaps, ddof=1) / len(gaps) ** 0.5))
    return out


def by_length():
    """How the error of a missing piece grows with its length, for the whole span and the settings of the evidence."""
    t, y = readings()
    y = y - y.mean()
    A = covariance("rough", fit("evidence", "rough", t, y)[0], jnp.asarray(t))
    parts = [left_out(A, jnp.asarray(y), n) for n in CONFIG["curve"]]
    return [dict(length=n, error=float(jnp.sqrt((o**2).mean())), said=float(jnp.sqrt(v.mean())), nats=float(log_density(o, v).mean())) for n, (o, v) in zip(CONFIG["curve"], parts, strict=True)]


if __name__ == "__main__":
    first, last, step = CONFIG["windows"]
    done = run_jobs(job, [(float(w), k) for k in CONFIG["kernels"] for w in np.arange(first, last, step)])
    curve = by_length()
    summary = [{k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()} for row in table(done)]
    print(*curve, *summary, sep="\n")
    (HERE / "fits/hide.json").write_text(json.dumps(dict(columns=["length", "seed", "criterion", "own", "nats", "square", "inside", "settings"], windows=done, table=summary, curve=curve)))
