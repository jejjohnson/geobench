"""The numbers of the page on error bars. About 20 seconds on four cores."""

import json
import time

import numpy as np
from bars import HERE, bell, both, drawn, evidences, line, pixels, process, some

from geobench.tutorials.kernels import standardise
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LENGTHS = tuple(2.0**k for k in range(*CONFIG["log2_lengths"]))
RIDGES = tuple(10.0**k for k in range(*CONFIG["log10_ridges"]))
SHOWN = CONFIG[
    "shown"
]  # pixels for the map of the score, the same as in kern-two-dials
FAR = CONFIG["far"]  # degrees: learn below, guess above
KINDS = {
    "line": line,
    "short": bell(CONFIG["short"]),
    "bell": bell(CONFIG["bell"]),
    "both": both(CONFIG["both"]),
}
EDGES = list(range(*CONFIG["edges"]))
SHARES = [k / CONFIG["shares"] for k in range(1, CONFIG["shares"] + 1)]


def learn(d, old, new, options):
    """The guess for `new` from `old`, with the kernel and the ridge of `options` (name: kernel) that have the most evidence on `old`."""
    A, B = standardise(d["X"][old], d["X"][new])
    mean = d["y"][old].mean()
    z = d["y"][old] - mean
    table = np.array([evidences(k(A, A), z, RIDGES)[:, 0] for k in options.values()])
    i, j = np.unravel_index(table.argmax(), table.shape)
    f, unknown, size, _ = process(A, z, B, list(options.values())[i], RIDGES[j])
    return dict(
        guess=mean + f,
        unknown=unknown,
        noise=RIDGES[j] * size,
        kind=list(options)[i],
        ridge=RIDGES[j],
        evidence=float(table[i, j]),
        size=float(size),
    )


def judge(off, unknown, noise):
    bar = np.sqrt(unknown + noise)
    return dict(
        many=len(off),
        error=rms(off),
        typical=float(1.4826 * np.median(abs(off))),
        bar=rms(bar),
        unknown=rms(np.sqrt(unknown)),
        one=float(np.mean(abs(off) < bar)),
        two=float(np.mean(abs(off) < 1.96 * bar)),
    )


def by_slant(d, rows, off, unknown, noise):
    b = np.digitize(d["slant"][rows], EDGES) - 1
    return [
        judge(
            off[b == k], unknown[b == k], noise if np.isscalar(noise) else noise[b == k]
        )
        for k in range(len(EDGES) - 1)
    ]


if __name__ == "__main__":
    began = time.perf_counter()
    d = pixels()
    y, known = d["y"], drawn(d, SHOWN)
    small = some(d, SHOWN)
    Z = standardise(small["X"], small["X"])[0]
    z = small["y"] - small["y"].mean()

    # the score of every setting
    score = np.array([evidences(bell(length)(Z, Z), z, RIDGES) for length in LENGTHS])
    i, j = np.unravel_index(score[..., 0].argmax(), score.shape[:2])
    said = dict(
        N=len(y),
        shown=SHOWN,
        lengths=LENGTHS,
        ridges=RIDGES,
        score=score[..., 0].tolist(),
        price=score[..., 2].tolist(),
        best=dict(
            length=LENGTHS[i],
            ridge=RIDGES[j],
            score=score[i, j, 0],
            size=score[i, j, 1] ** 0.5,
            noise=(RIDGES[j] * score[i, j, 1]) ** 0.5,
        ),
    )
    said["kinds"] = {}
    for name, kernel in KINDS.items():
        table = evidences(kernel(Z, Z), z, RIDGES)
        c = table[:, 0].argmax()
        said["kinds"][name] = dict(
            score=table[c, 0], ridge=RIDGES[c], noise=(RIDGES[c] * table[c, 1]) ** 0.5
        )

    small_line = evidences(line(Z, Z) / 100 + bell(2.0)(Z, Z), z, RIDGES)[
        :, 0
    ]  # `both` has a line of size 100 next to an RBF of size 1
    said["small_line"] = float(small_line.max())

    # new days: each from the drawn pixels of the other days, which also choose the setting
    f, unknown, noise, settings = (
        np.empty(len(y)),
        np.empty(len(y)),
        np.empty(len(y)),
        [],
    )
    bells = {str(length): bell(length) for length in LENGTHS}
    for t in np.unique(d["day"]):
        new = d["day"] == t
        g = learn(d, known & ~new, new, bells)
        f[new], unknown[new], noise[new] = g["guess"], g["unknown"], g["noise"]
        settings.append([float(g["kind"]), g["ridge"]])
    every = np.ones(len(y), bool)
    said["days"] = dict(
        settings=settings,
        all=judge(f - y, unknown, noise),
        each=[
            judge((f - y)[d["day"] == t], unknown[d["day"] == t], noise[d["day"] == t])
            for t in range(12)
        ],
        bins=by_slant(d, every, f - y, unknown, noise),
    )

    # learn from the middle of the disk, guess the edge
    inside = d["slant"] < FAR
    said["far"] = dict(learn=int(inside.sum()), guess=int((~inside).sum()), slant=FAR)
    said["edges"], said["shares"], said["edge"] = EDGES, SHARES, {}
    for name, kernel in KINDS.items():
        g = learn(d, inside, every, {name: kernel})
        off = g["guess"] - y
        order = np.flatnonzero(~inside)[
            np.argsort(g["unknown"][~inside], kind="stable")
        ]
        # two rivals that need no process: drop what we see most slanted, or what is farthest from the mean of the known rows
        slanted = np.flatnonzero(~inside)[
            np.argsort(d["slant"][~inside], kind="stable")
        ]
        distant = np.flatnonzero(~inside)[
            np.argsort(
                (standardise(d["X"][inside], d["X"][~inside])[1] ** 2).sum(1),
                kind="stable",
            )
        ]
        said["edge"][name] = judge(
            off[~inside], g["unknown"][~inside], g["noise"]
        ) | dict(
            ridge=g["ridge"],
            bins=by_slant(d, every, off, g["unknown"], g["noise"]),
            **{
                k: [rms(off[o[: round(s * len(o))]]) for s in SHARES]
                for k, o in (
                    ("keep", order),
                    ("slanted", slanted),
                    ("distant", distant),
                )
            },
        )
    (HERE / "fits/bars.json").write_text(json.dumps(said) + "\n")
    print(
        np.round(score[..., 0]),
        said["best"],
        said["kinds"],
        said["days"]["settings"],
        said["days"]["all"],
        said["small_line"],
        sep="\n",
    )
    for k in ("bins", "each"):
        print(
            [
                [
                    round(b[q], 2)
                    for q in ("error", "typical", "bar", "unknown", "one", "two")
                ]
                for b in said["days"][k]
            ]
        )
    for name, e in said["edge"].items():
        print(
            name,
            {k: v for k, v in e.items() if k != "bins"},
            [[round(b[q], 2) for q in ("error", "bar")] for b in e["bins"]],
        )
    print(time.perf_counter() - began)
