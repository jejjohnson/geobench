"""The numbers of the page, one block for each of the four verbs."""

import json

import numpy as np
from model import ELL, HERE, RIDGE, bottles, components, distance, kernel, slopes, solve

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SHUFFLES = CONFIG["shuffles"]


def average(d):
    """Did the water change between 2012 and 2015? Whole stations are shuffled, and for comparison single bottles."""
    K, first = kernel(d["X"], d["X"]), ~d["later"]
    rng = np.random.default_rng(CONFIG["seed_average"])
    gap, shuffled = distance(K, d["station"] + 1e6 * d["later"], first)
    by_station = np.array([shuffled(rng) for _ in range(SHUFFLES)])
    single = distance(K, np.arange(len(first)), first)[1]
    by_bottle = np.array([single(rng) for _ in range(CONFIG["shuffles_single"])])
    halves = distance(
        kernel(d["X"][first], d["X"][first]), d["station"][first], d["mine"][first]
    )
    same = np.array([halves[1](rng) for _ in range(SHUFFLES)])
    out = dict(
        gap=gap,
        p=float((1 + (by_station >= gap).sum()) / (1 + SHUFFLES)),
        q95=float(np.quantile(by_station, 0.95)),
        largest=float(by_station.max()),
        bottles95=float(np.quantile(by_bottle, 0.95)),
    )
    return out | dict(
        halves=halves[0],
        halves_p=float((1 + (same >= halves[0]).sum()) / (1 + SHUFFLES)),
        shuffled=by_station[:1000].tolist(),
    )


def predict(d):
    """Nitrate from temperature and salinity: at the hidden stations, and three years later."""
    X, y = d["X"][d["mine"]], d["nitrate"][d["mine"]]
    alpha = solve(X, y)
    curve = lambda new, ell=ELL, a=alpha: y.mean() + kernel(new, X, ell) @ a
    powers = lambda Z, g: np.column_stack(
        [Z[:, 0] ** i * Z[:, 1] ** j for i in range(g + 1) for j in range(g + 1 - i)]
    )
    rivals = {"kernel": curve}
    for g, name in ((1, "plane"), (3, "cubic")):
        w = np.linalg.lstsq(powers(X, g), y, rcond=None)[0]
        rivals[name] = lambda new, g=g, w=w: powers(new, g) @ w
    warm = lambda Z: np.column_stack([Z[:, 0], 0 * Z[:, 0]])
    only = solve(warm(X), y, ridge=1e-3)
    rivals["temperature"] = lambda new: y.mean() + kernel(warm(new), warm(X)) @ only
    out = {
        name: {
            part: rms(f(d["X"][d[part]]) - d["nitrate"][d[part]])
            for part in ("hidden", "later")
        }
        for name, f in rivals.items()
    }
    # the average says where the answer can be trusted
    density = kernel(d["X"], X).mean(1)
    off = curve(d["X"]) - d["nitrate"]
    thin = density < np.quantile(density[d["mine"]], 0.05)
    known = {
        part: dict(
            share=float(thin[d[part]].mean()),
            thin=rms(off[d[part] & thin]),
            rest=rms(off[d[part] & ~thin]),
        )
        for part in ("hidden", "later")
    }
    # settings: the same error at the hidden stations for other lengths and ridges
    grid = [
        dict(
            ell=l,
            ridge=r,
            hidden=rms(
                y.mean()
                + kernel(d["X"][d["hidden"]], X, l) @ solve(X, y, l, r)
                - d["nitrate"][d["hidden"]]
            ),
        )
        for l in CONFIG["lengths"]
        for r in CONFIG["ridges"]
    ]
    return dict(rmse=out, spread=float(y.std()), known=known, grid=grid)


def decompose(d):
    X, y = d["X"][d["mine"]], d["nitrate"][d["mine"]]
    values, U = components(X)
    share = values / values.sum()
    names = ("temperature", "salinity", "nitrate", "depth")
    corr = [
        {n: float(np.corrcoef(U[:, j], d[n][d["mine"]])[0, 1]) for n in names}
        for j in range(4)
    ]
    # the solve is the decomposition with each part shrunk; and how much of nitrate the first parts hold
    kept = values / (values + RIDGE * len(y))
    held = np.cumsum((U.T @ (y - y.mean())) ** 2) / ((y - y.mean()) ** 2).sum()
    return dict(
        share=share[:12].tolist(),
        corr=corr,
        kept=kept[[0, 9, 19, 49, 99]].tolist(),
        held=held[[0, 1, 2, 3, 5, 9, 19]].tolist(),
        above=int((kept > 0.5).sum()),
        count=len(y),
    )


def differentiate(d):
    X, y = d["X"][d["mine"]], d["nitrate"][d["mine"]]
    alpha = solve(X, y)
    g = slopes(X, X, alpha)
    each = g / d["sd"]
    t = d["temperature"][d["mine"]]
    bands = [
        dict(
            low=a,
            high=b,
            n=int(((t >= a) & (t < b)).sum()),
            warm=float(each[(t >= a) & (t < b), 0].mean()),
            salt=float(each[(t >= a) & (t < b), 1].mean()) / 10,
        )
        for a, b in ((5, 8), (8, 10), (10, 12), (12, 15), (15, 21))
    ]
    # two halves of the stations give the same slopes?
    rng, names = (
        np.random.default_rng(CONFIG["seed_differentiate"]),
        np.unique(d["station"][d["mine"]]),
    )
    half = np.isin(d["station"][d["mine"]], rng.permutation(names)[: len(names) // 2])
    twins = [slopes(X, X[h], solve(X[h], y[h])) for h in (half, ~half)]
    return dict(
        mean_square=(g**2).mean(0).tolist(),
        mean_abs=abs(g).mean(0).tolist(),
        bands=bands,
        twins=[
            float(np.corrcoef(twins[0][:, k], twins[1][:, k])[0, 1]) for k in (0, 1)
        ],
    )


if __name__ == "__main__":
    d = bottles()
    said = dict(
        ell=ELL,
        ridge=RIDGE,
        n={k: int(d[k].sum()) for k in ("mine", "hidden", "later")},
        stations={
            k: len(np.unique(d["station"][d[k]])) for k in ("mine", "hidden", "later")
        },
        mean=d["mean"].tolist(),
        sd=d["sd"].tolist(),
    )
    said |= dict(
        average=average(d),
        solve=predict(d),
        decompose=decompose(d),
        differentiate=differentiate(d),
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/verbs.json").write_text(json.dumps(said, indent=1) + "\n")
    said["average"].pop("shuffled")
    for k, v in said.items():
        print(k, json.dumps(v))
