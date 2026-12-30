"""The numbers of the page on the kernel classifier. About 80 seconds on four cores."""

import json
import time

import numpy as np
from sky import HERE, HIGH, KINDS, LOW, hinge, labels, line, pixels, scores, six

from geobench.tutorials.kernels import kernel_ridge, rbf
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SHOWN = CONFIG["shown"]  # pixels that we learn from
RIDGES = CONFIG["ridges"]
LENGTHS = CONFIG["lengths"]
INNER = CONFIG["inner"]
WAYS = {
    "line_squares": ("squares", {("line", c): line for c in RIDGES}),
    "line_hinge": ("hinge", {("line", c): line for c in RIDGES}),
    "bell_squares": (
        "squares",
        {
            (ell, c): (lambda A, B, ell=ell: rbf(A, B, ell))
            for ell in LENGTHS
            for c in RIDGES
        },
    ),
    "bell_hinge": (
        "hinge",
        {
            (ell, c): (lambda A, B, ell=ell: rbf(A, B, ell))
            for ell in LENGTHS
            for c in RIDGES
        },
    ),
}


def wrong(guess, y):
    return float(np.mean(guess != y))


def chosen(X, y, day, options, loss):
    """The setting with the fewest mistakes when the days guess each other in `INNER` groups."""
    group, best = np.unique(day, return_inverse=True)[1] % INNER, {}
    for key, kernel in options.items():
        best[key] = np.mean(
            [
                wrong(
                    scores(
                        X[group != g],
                        y[group != g],
                        X[group == g],
                        kernel,
                        key[1],
                        loss,
                    )[0].argmax(1),
                    y[group == g],
                )
                for g in range(INNER)
            ]
        )
    return min(best, key=best.get)


def cuts(t, y):
    """The two temperatures that cut the classes with the fewest mistakes."""
    grid = np.percentile(t, np.arange(1, 100))
    return min(
        ((a, b) for b in grid for a in grid[grid < b]),
        key=lambda c: wrong(2 - np.digitize(t, c), y),
    )


def one_number(X, y, cold, day, new):
    """Two rivals that guess one number and cut it. A straight line for 0, 1, 2 with the best two cuts, and the RBF for the °C themselves, cut at the limits."""
    order = kernel_ridge(X, y.astype(float), np.r_[X, new], line, 1.0)
    group = np.unique(day, return_inverse=True)[1] % INNER
    best = {}
    for ell in LENGTHS:
        for c in RIDGES:
            off = [
                wrong(
                    np.digitize(
                        kernel_ridge(
                            X[group != g],
                            cold[group != g],
                            X[group == g],
                            lambda A, B, ell=ell: rbf(A, B, ell),
                            c,
                        ),
                        [LOW, HIGH],
                    ),
                    y[group == g],
                )
                for g in range(INNER)
            ]
            best[ell, c] = np.mean(off)
    ell, c = min(best, key=best.get)
    return 2 - np.digitize(-order[len(X) :], cuts(-order[: len(X)], y)), np.digitize(
        kernel_ridge(X, cold, new, lambda A, B: rbf(A, B, ell), c), [LOW, HIGH]
    )


def judge(guess, d):
    table = np.array(
        [[np.sum((d["y"] == i) & (guess == j)) for j in range(3)] for i in range(3)]
    )
    return dict(
        wrong=wrong(guess, d["y"]),
        table=table.tolist(),
        days=[wrong(guess[d["day"] == t], d["y"][d["day"] == t]) for t in range(12)],
        sea=wrong(guess == 0, d["y"] == 0),
    )


if __name__ == "__main__":
    began = time.perf_counter()
    d = pixels()
    X, y, day = d["X"], d["y"], d["day"]
    known = np.zeros(len(y), bool)
    known[np.random.default_rng(CONFIG["seed"]).permutation(len(y))[:SHOWN]] = True
    said = dict(
        N=len(y),
        shown=SHOWN,
        kinds=np.bincount(y).tolist(),
        names=KINDS,
        settings={},
        ways={},
        sure={},
    )
    guess = {k: np.empty((len(y), 3)) for k in WAYS}
    simple, ordered, degrees = (np.empty(len(y), int) for _ in range(3))
    for t in range(12):
        old, new = known & (day != t), day == t
        for k, (loss, options) in WAYS.items():
            key = chosen(X[old], y[old], day[old], options, loss)
            said["settings"].setdefault(k, []).append([str(v) for v in key])
            guess[k][new] = scores(X[old], y[old], X[new], options[key], key[1], loss)[
                0
            ]
        ordered[new], degrees[new] = one_number(
            X[old], y[old], d["cold"][old], day[old], X[new]
        )
        simple[new] = 2 - np.digitize(X[new, 0], cuts(X[old, 0], y[old]))
    said["ways"] = {k: judge(g.argmax(1), d) for k, g in guess.items()} | dict(
        cuts=judge(simple, d), ordered=judge(ordered, d), degrees=judge(degrees, d)
    )
    said["mask"] = dict(
        sea=wrong(d["mask"] == 0, y == 0),
        missed=float(np.mean(y[d["mask"] == 0] > 0)),
        lost=float(np.mean(d["mask"][y == 0] == 1)),
    )
    g = guess["bell_hinge"].argmax(1)
    said["mine"] = dict(
        sea=wrong(g == 0, y == 0),
        missed=float(np.mean(y[g == 0] > 0)),
        lost=float(np.mean(g[y == 0] > 0)),
    )

    near = np.minimum(abs(d["cold"] - LOW), abs(d["cold"] - HIGH)) < 1
    g = guess["bell_squares"].argmax(1) != y
    said["near"] = dict(
        share=float(near.mean()),
        wrong=float(g[near].mean()),
        rest=float(g[~near].mean()),
        part=float(near[g].mean()),
    )

    # is a small lead of the winner a bad sign?
    for k in ("line_squares", "bell_squares", "bell_hinge"):
        s = np.sort(guess[k], 1)
        order = np.argsort(s[:, 1] - s[:, 2])  # the surest first
        off = (guess[k].argmax(1) != y)[order]
        said["sure"][k] = [
            float(off[: round(len(y) * q / 20)].mean()) for q in range(1, 21)
        ]

    # one fit on all known pixels: which rows carry it, and what is left when the others are gone
    Z = (X[known] - X[known].mean(0)) / X[known].std(0)
    K, Y = rbf(Z, Z, 2.0), labels(y[known])
    a, solves = hinge(K, Y, 0.1)
    said["support"] = dict(
        each=(a != 0).sum(0).tolist(), any=int((a != 0).any(1).sum()), solves=solves
    )
    again = [
        K[:, i] @ np.linalg.solve(K[np.ix_(i, i)] + 0.1 * np.eye(len(i)), Y[i, c])
        for c, i in enumerate(np.flatnonzero(v) for v in a.T)
    ]
    said["support"]["same"] = float(abs(K @ a - np.stack(again, 1)).max())

    # the map: the day of the picture had no say
    with np.load(HERE / "data/scene.npz") as s:
        bands, slant, mask = s["bands"].astype(float), s["slant"], s["mask"]
    warm = np.lib.stride_tricks.sliding_window_view(bands[..., 3], (3, 3))
    T = six(bands[1:-1, 1:-1], warm.std((-1, -2)), slant[1:-1, 1:-1])[::3, ::3]
    old = known & (day != 2)
    maps = {}
    for k in ("line_squares", "bell_hinge"):
        loss, options = WAYS[k]
        ell, c = said["settings"][k][2]
        kernel = options[(ell if ell == "line" else float(ell)), float(c)]
        maps[k] = (
            scores(X[old], y[old], T.reshape(-1, 6), kernel, float(c), loss)[0]
            .argmax(1)
            .reshape(T.shape[:2])
            .astype(np.int8)
        )
    said["map"] = {
        k: np.bincount(m.ravel(), minlength=3).tolist() for k, m in maps.items()
    } | dict(
        mask=float(np.mean(mask[1:-1:3, 1:-1:3])),
        agree={
            k: float(np.mean((m > 0) == mask[1:-1:3, 1:-1:3])) for k, m in maps.items()
        },
    )
    np.savez_compressed(
        HERE / "fits/guesses.npz",
        known=known,
        warm=T[..., 0].astype(np.float32),
        mask=mask[1:-1:3, 1:-1:3],
        **maps,
    )
    (HERE / "fits/sky.json").write_text(json.dumps(said) + "\n")
    for k, v in said.items():
        print(k, v)
    print(time.perf_counter() - began)
