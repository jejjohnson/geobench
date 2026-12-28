"""The numbers of page 8.3: kernel PCA of the channels, steered away from the angle or towards it. Under a minute."""

import json
import time

import numpy as np
from scipy.linalg import eigh
from track import HERE, centred, looks, standard, table

from geobench.tutorials.kernels import rbf, solve_ridge
from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SETS = {name: [c - 1 for c in many] for name, many in CONFIG["channels"].items()}
KEPT = CONFIG["components"]


def steered(X, target, weight, kept):
    """The way from new samples to their components: the variance plus `weight` times the HSIC with the target is largest."""
    mean, sd, N = X.mean(0), X.std(0), len(X)
    length = CONFIG["length"] * np.sqrt(X.shape[1])
    K = rbf((X - mean) / sd, (X - mean) / sd, length)
    middle = K.mean(0)
    sizes, U = np.linalg.eigh(centred(K))
    good = sizes > CONFIG["floor"] * sizes.max()
    root = U[:, good] * np.sqrt(sizes[good])  # the components of plain kernel PCA
    link = centred(table(standard(target), CONFIG["target_length"])) / N**2
    C = root.T @ root / N + weight * root.T @ link @ root
    top = [C.shape[0] - kept, C.shape[0] - 1]
    B = eigh(C, subset_by_index=top)[1][:, ::-1]
    A = U[:, good] / np.sqrt(sizes[good]) @ B

    def project(new):
        cross = rbf((new - mean) / sd, (X - mean) / sd, length)
        return (cross - middle - cross.mean(1, keepdims=True) + middle.mean()) @ A

    return project


def regressed(Z, t, Znew, length, ridge):
    """A kernel ridge regression from the components to `t`, or a line if the length is 0."""
    if not length:
        return t.mean() + Znew @ np.linalg.lstsq(Z, t - t.mean(), rcond=None)[0]
    weights = solve_ridge(rbf(Z, Z, length), t - t.mean(), ridge)
    return t.mean() + rbf(Znew, Z, length) @ weights


def found(Z, t, Znew, new, kind, held):
    """The share of the variance of `new` that a regression on the components explains: a `line`, or an `rbf` with the length and the ridge that do best on the `held` rows of the learning looks."""
    m, sd = Z.mean(0), Z.std(0)
    A, B = (Z - m) / sd, (Znew - m) / sd
    best = 0, 0
    if kind == "rbf":
        best = min(
            ((n, r) for n in CONFIG["lengths"] for r in CONFIG["ridges"]),
            key=lambda c: rms(regressed(A[~held], t[~held], A[held], *c) - t[held]),
        )
    return float(1 - ((regressed(A, t, B, *best) - new) ** 2).mean() / new.var())


def one(seed, channels, target, weight, kept=KEPT):
    """What is left of the angle and of the water vapour in the components, on later days."""
    d, rng = looks(), np.random.default_rng([CONFIG["seed"], seed])
    late = d["passage"] > d["passage"].max() // 2
    a, b = (
        rng.choice(np.flatnonzero(m), n, replace=False)
        for m, n in ((~late, CONFIG["learn"]), (late, CONFIG["test"]))
    )
    X, s, y = d["heat"][:, SETS[channels]], d["angle"], d["water"]
    project = steered(X[a], dict(angle=s, water=y)[target][a], weight, kept)
    Z, Znew = project(X[a]), project(X[b])
    # the settings are chosen on whole passes that the regression has not seen
    held = d["passage"][a] > d["passage"].max() // 2 - CONFIG["held"]
    scores = {
        f"{name}, {kind}": found(Z, t[a], Znew, t[b], kind, held)
        for name, t in (("angle", np.abs(s)), ("water", y))
        for kind in ("line", "rbf")
    }
    return scores | dict(variance=float((Z**2).sum(1).mean()))


def shown():
    """The components of one pass that was not learned from, plain and steered, and 1,000 test looks."""
    d, rng = looks(), np.random.default_rng(CONFIG["shown_seed"])
    with np.load(HERE / "data/track.npz") as whole:
        good = whole["shown_good"]
        new = whole["shown_heat"][good] / 100.0
    late = d["passage"] > d["passage"].max() // 2
    a = rng.choice(np.flatnonzero(~late & (d["passage"] != CONFIG["shown"])), CONFIG["learn"], replace=False)  # fmt: skip
    b = rng.choice(np.flatnonzero(late), CONFIG["dots"], replace=False)
    out = {}
    for weight in CONFIG["mapped"]:
        project = steered(d["heat"][a], d["angle"][a], weight, KEPT)
        Z, spots = project(new), project(d["heat"][b])
        # a component has no sign of its own: more water is up
        sign = np.sign([np.corrcoef(z, d["water"][b])[0, 1] for z in spots.T])
        scale = spots.std(0)
        out[f"{weight:g}"] = dict(
            maps=np.round(Z * sign / scale, 2).T[:2].tolist(),
            dots=np.round(spots * sign / scale, 2).T[:2].tolist(),
        )
    return dict(views=out, angle=d["angle"][b].tolist(), water=d["water"][b].tolist())


if __name__ == "__main__":
    began = time.perf_counter()
    cases = [
        (channels, "angle", weight, KEPT)
        for channels in SETS
        for weight in CONFIG["weights"]["angle"]
    ] + [
        ("all", "water", weight, kept)
        for kept in range(1, KEPT + 1)
        for weight in CONFIG["weights"]["water"]
    ]
    draws = range(CONFIG["draws"])
    tasks = [(k, *case) for case in cases for k in draws]
    results = run_jobs(one, tasks)
    said = dict(weights=CONFIG["weights"], scores={}, shown=shown())
    for case, i in zip(cases, range(0, len(tasks), len(draws)), strict=True):
        part = results[i : i + len(draws)]
        mean = {k: float(np.mean([g[k] for g in part])) for k in part[0]}
        ends = {k: [min(g[k] for g in part), max(g[k] for g in part)] for k in part[0]}
        name = " | ".join([*case[:2], f"{case[2]:g}", str(case[3])])
        said["scores"][name] = dict(mean=mean, ends=ends)
        print(f"{name:24s}", {k: round(v, 2) for k, v in mean.items()})
    # looks for the page's code: the first half to learn from, the others from later days
    d, rng = looks(), np.random.default_rng(CONFIG["page_seed"])
    late = d["passage"] > d["passage"].max() // 2
    rows = np.concatenate([rng.choice(np.flatnonzero(m), CONFIG["carried"], replace=False) for m in (~late, late)])  # fmt: skip
    said["looks"] = {k: d[k][rows].T.tolist() for k in ("heat", "water", "angle")}
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits/steer.json").write_text(json.dumps(said) + "\n")
    print(round(said["seconds"], 1), "s")
