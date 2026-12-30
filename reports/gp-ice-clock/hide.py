"""Settings and kernels chosen with the evidence, with single readings or with pieces left out, judged on hidden pieces."""

import json

import jax.numpy as jnp
import numpy as np
from ice import HERE, readings
from model import covariance, fit, left_out, log_density, predict

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def turns(N, length, first):
    """For each reading the turn in which it is hidden: pieces of `length` readings are dealt out in a random order."""
    pieces = N // length
    return (
        np.random.default_rng([CONFIG["seed"], length, int(first)]).permutation(pieces)
        % CONFIG["turns"]
    )[np.arange(N) // length]


def job(first, kind):
    """One window and one kernel, with every criterion, length and turn."""
    t, y = readings(first, first + CONFIG["windows"][2])
    rows = []
    for length in CONFIG["lengths"]:
        turn = turns(len(t), length, first)
        for k in range(CONFIG["turns"]):
            out = turn == k
            old, new, middle = t[~out], t[out], y[~out].mean()
            for criterion in CONFIG["criteria"]:
                s, own = fit(criterion, kind, old, y[~out] - middle, CONFIG["piece"])
                mean, var = predict(kind, s, old, y[~out] - middle, new)
                off = y[out] - middle - mean
                rows.append(
                    [
                        length,
                        k,
                        criterion,
                        own,
                        float(log_density(off, var).mean()),
                        float((off**2).mean()),
                        float((np.abs(off) < 1.6449 * np.sqrt(var)).mean()),
                        np.exp(s).tolist(),
                    ]
                )
    return dict(first=first, kind=kind, rows=rows)


def table(done):
    """For each length and criterion: the score of a hidden reading, the typical error and the share of 90 % ranges that hold.

    With red noise, and with the kernel that the criterion likes best in each window (`chosen`). `lead` is how much better
    the evidence is than single readings left out, for each kernel and for all, and its standard error between the windows.
    """
    rows = {(w["first"], w["kind"], *r[:3]): r[3:7] for w in done for r in w["rows"]}
    cases = sorted({(k[0], k[3]) for k in rows})
    out = []
    for length in CONFIG["lengths"]:
        for criterion in CONFIG["criteria"]:
            get = lambda w, kind, turn: rows[w, kind, length, turn, criterion]  # noqa: B023
            best = [
                max(CONFIG["kernels"], key=lambda k: get(w, k, turn)[0])
                for w, turn in cases
            ]
            for name, kinds in {
                "rough": ["rough"] * len(cases),
                "chosen": best,
            }.items():
                nats, square, inside = np.mean(
                    [
                        get(w, k, turn)[1:]
                        for (w, turn), k in zip(cases, kinds, strict=True)
                    ],
                    axis=0,
                )
                out.append(
                    dict(
                        length=length,
                        criterion=criterion,
                        kernel=name,
                        nats=nats,
                        error=square**0.5,
                        inside=inside,
                    )
                )
        for kinds in (*([k] for k in CONFIG["kernels"]), CONFIG["kernels"]):
            gaps = [
                np.mean(
                    [
                        rows[w, k, length, s, "evidence"][1]
                        - rows[w, k, length, s, "one"][1]
                        for k in kinds
                        for s in range(CONFIG["turns"])
                    ]
                )
                for w in sorted({w for w, _ in cases})
            ]
            out.append(
                dict(
                    length=length,
                    kernels=" ".join(kinds),
                    lead=np.mean(gaps),
                    spread=np.std(gaps, ddof=1) / len(gaps) ** 0.5,
                )
            )
    return out


def by_length():
    """How the error of a missing piece grows with its length, for the whole span and the settings of the evidence."""
    t, y = readings()
    y = y - y.mean()
    A = covariance("rough", fit("evidence", "rough", t, y)[0], jnp.asarray(t))
    parts = [left_out(A, jnp.asarray(y), n) for n in CONFIG["curve"]]
    return [
        dict(
            length=n,
            error=float(jnp.sqrt((o**2).mean())),
            said=float(jnp.sqrt(v.mean())),
            nats=float(log_density(o, v).mean()),
        )
        for n, (o, v) in zip(CONFIG["curve"], parts, strict=True)
    ]


if __name__ == "__main__":
    first, last, step = CONFIG["windows"]
    done = run_jobs(
        job,
        [
            (float(w), k)
            for k in CONFIG["kernels"]
            for w in np.arange(first, last, step)
        ],
    )
    curve = by_length()
    summary = [
        {k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()}
        for row in table(done)
    ]
    print(*curve, *summary, sep="\n")
    (HERE / "fits/hide.json").write_text(
        json.dumps(
            dict(
                columns=[
                    "length",
                    "turn",
                    "criterion",
                    "own",
                    "nats",
                    "square",
                    "inside",
                    "settings",
                ],
                windows=done,
                table=summary,
                curve=curve,
            )
        )
    )
