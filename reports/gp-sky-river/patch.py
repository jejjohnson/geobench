"""The families of q against the exact GP, on a patch of sea of 1,600 km and a day and a half: every reading in it, exactly.

The gap between the exact score and the bound, the map, its error bar, and the error bar of a mean over many places.
"""

import json

import numpy as np
from model import (
    HERE,
    SEED,
    Look,
    Settings,
    Summary,
    averages,
    exact,
    fit_exact,
    fitted_settings,
    inverse,
    kernel,
    lattice,
    places,
    read_week,
)
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LOW, HIGH = np.array(CONFIG["low"]), np.array(CONFIG["high"])
STEPS = tuple(map(list, CONFIG["steps"]))
SHOWN = CONFIG["shown"]  # the row of STEPS that the figures open up
SIDES = np.arange(*CONFIG["sides"])  # km, of the squares that are averaged
NOON = CONFIG["noon"]
FIT = CONFIG["fit"]  # readings of the patch for the noise that each family would choose


def cut(week, mean):
    inside = ((week.where >= LOW) & (week.where < HIGH)).all(1)
    return week.where[inside], week.vapour[inside] - mean


def grid():
    """Where the maps are compared, at noon of 19 December and six hours before and after."""
    axis = lambda k: np.linspace(LOW[k] + 50, HIGH[k] - 50, 16)
    return np.stack(
        np.meshgrid(axis(0), axis(1), [54.0, NOON, 66.0], indexing="ij"), -1
    ).reshape(-1, 3)


def squares():
    """The places at noon on a grid of 50 km, and for each side the weights of the mean over a square in the middle."""
    middle = (LOW + HIGH)[:2] / 2
    axis = np.arange(-775.0, 800.0, 50.0)
    at = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    inside = np.abs(at).max(1)[None] < SIDES[:, None] / 2
    return np.c_[at + middle, np.full(len(at), NOON)], inside / inside.sum(
        1, keepdims=True
    )


def looks(step):
    centres, width = lattice(LOW, HIGH, step)
    return dict(place=places(centres), average=averages(centres, width))


def families(x, y, s, score, truth, new, square, weights):
    rows, opened = [], {}
    for k, step in enumerate(STEPS):
        for kind, look in looks(step).items():
            q = Summary(look, s)
            sums = q.add(x, y)
            m, L = q.best(*sums[:2])
            U_new, U_sq = q.at(new), q.at(square)
            rest = kernel(square, square, s) - U_sq @ U_sq.T
            for family, S in (
                ("full", inverse(L)),
                ("each", q.one_bar_each(sums[0])),
                ("each_white", q.one_bar_each_white(sums[0])),
            ):
                var = s.size**2 - (U_new**2).sum(1) + ((U_new @ S) * U_new).sum(1)
                bars = np.sqrt(
                    np.einsum(
                        "ij,jk,ik->i",
                        weights,
                        rest + U_sq @ S @ U_sq.T,
                        weights,
                        optimize=True,
                    )
                )
                rows.append(
                    dict(
                        kind=kind, M=len(look), family=family, gap=score - q.bound(m, S, sums, len(y), y @ y), off=float(np.sqrt(((U_new @ m - truth) ** 2).mean())),
                        bar=float(np.sqrt(var).mean()), means=bars.tolist(), lost=sums[2] / len(y),
                    )
                )  # fmt: skip
                if k == SHOWN and family == "full":
                    # how the errors of the inducing variables go together
                    C = q.root @ S @ q.root.T
                    sd = np.sqrt(np.diag(C))
                    opened[kind] = dict(corr=(C / sd / sd[:, None]).astype("f4"), sd=sd)
    return rows, opened


def decoupled(x, y, s, score, truth, new):
    """Few averages for the error bar, and many more for the mean."""
    rows = []
    for a, few in enumerate(STEPS[:3]):
        base = Summary(looks(few)["average"], s)
        G, _, lost = base.add(x, y)
        S = inverse(cholesky(base.precision(G), lower=True))
        _, var = base.predict(new, np.zeros(len(S)), S)
        spread = 0.5 * ((S * G).sum() + lost) / s.noise**2 + 0.5 * (
            np.trace(S) - len(S) - np.linalg.slogdet(S)[1]
        )
        for many in STEPS[a:]:
            look = looks(many)["average"]
            if many is not few:
                look = Look(np.concatenate([base.look.nodes, look.nodes]), look.weights)
            q = Summary(look, s)
            sums = q.add(x, y)
            m, _ = q.best(*sums[:2])
            fit = (
                0.5 * (y @ y - 2 * m @ sums[1] + m @ sums[0] @ m) / s.noise**2
                + 0.5 * m @ m
            )
            bound = -0.5 * len(y) * np.log(2 * np.pi * s.noise**2) - fit - spread
            rows.append(
                dict(
                    few=len(base.look),
                    more=len(look) - len(base.look),
                    gap=score - bound,
                    off=float(np.sqrt(((q.at(new) @ m - truth) ** 2).mean())),
                    bar=float(np.sqrt(var).mean()),
                )
            )
    return rows


def chosen(x, y):
    """The settings that the bound of each family likes best, next to the exact ones."""
    best, _ = fit_exact(x, y)
    rows = [dict(kind="exact", M=0, family="exact", **best._asdict())]
    for step in (STEPS[1], STEPS[3]):
        for kind, look in looks(step).items():
            for family in ("full", "each", "each_white"):

                def loss(log):
                    q = Summary(look, Settings(*np.exp(log)))
                    sums = q.add(x, y)
                    m, L = q.best(*sums[:2])
                    S = dict(
                        full=lambda: inverse(L),
                        each=lambda: q.one_bar_each(sums[0]),
                        each_white=lambda: q.one_bar_each_white(sums[0]),
                    )[family]()
                    return -q.bound(m, S, sums, len(y), y @ y)

                found = minimize(
                    loss,
                    np.log(best),
                    method="L-BFGS-B",
                    options=dict(maxiter=25, ftol=1e-7),
                )
                rows.append(
                    dict(
                        kind=kind,
                        M=len(look),
                        family=family,
                        **Settings(*np.exp(found.x).tolist())._asdict(),
                    )
                )
    return rows


if __name__ == "__main__":
    s, week = fitted_settings(), read_week()
    x, y = cut(week, week.vapour.mean())
    new, (square, weights) = grid(), squares()
    L, white, score = exact(x, y, s)
    cross = solve_triangular(L, kernel(x, new, s), lower=True, check_finite=False)
    truth, bar = cross.T @ white, np.sqrt(s.size**2 - (cross**2).sum(0))
    cross = (
        solve_triangular(L, kernel(x, square, s), lower=True, check_finite=False)
        @ weights.T
    )
    means = np.sqrt(
        np.einsum(
            "ij,jk,ik->i", weights, kernel(square, square, s), weights, optimize=True
        )
        - (cross**2).sum(0)
    )
    del L, cross
    rows, opened = families(x, y, s, score, truth, new, square, weights)
    out = dict(
        N=len(y),
        score=score,
        bar=float(bar.mean()),
        sides=SIDES.tolist(),
        means=means.tolist(),
        families=rows,
        decoupled=decoupled(x, y, s, score, truth, new),
    )
    few = np.random.default_rng(SEED).choice(len(y), FIT, replace=False)
    out["chosen"] = chosen(x[few], y[few])
    np.savez_compressed(
        HERE / "fits/patch.npz",
        **{
            f"{kind}_{name}": value
            for kind, part in opened.items()
            for name, value in part.items()
        },
    )
    (HERE / "fits/patch.json").write_text(json.dumps(out, indent=1))
    print(out["N"], score, out["bar"], means[[0, 7, 15]])
    for r in rows:
        print(
            r["kind"],
            r["M"],
            r["family"],
            round(r["gap"], 1),
            round(r["off"], 3),
            round(r["bar"], 3),
            np.round(r["means"], 3)[[0, 7, 15]],
            round(r["lost"], 2),
        )
    for r in out["decoupled"] + out["chosen"]:
        print(r)
