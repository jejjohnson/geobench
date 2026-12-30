"""The numbers of the page on the two spaces, without the clock."""

import json

import numpy as np
from model import HERE, RIDGES, dual, forecast, left_out, middle, nino, primal, winters

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FIRST = CONFIG["first"]  # the first winter that we forecast from the ones before
SHUFFLES = CONFIG["shuffles"]


def by_index(y, index, new):
    """A line on one number."""
    slope, start = np.polyfit(index, y, 1)
    return start + slope * new


if __name__ == "__main__":
    X, rain, year, cells, share = winters()
    past = np.isfinite(rain)
    A, y, K, warm = X[past], rain[past], X[past] @ X[past].T, nino(X, cells, share)
    N, D = A.shape
    said = dict(N=N, D=D, mean=float(y.mean()), sd=rms(y - y.mean()))

    # each winter from all the others
    errors = np.sqrt((left_out(K, y) ** 2).mean(1))
    ridge = float(RIDGES[errors.argmin()])
    mask = ~np.eye(N, dtype=bool)
    said["left_out"] = dict(
        ridge=ridge,
        map=float(errors.min()),
        curve=errors.tolist(),
        mean=rms(y - np.array([y[m].mean() for m in mask])),
    )
    said["left_out"]["nino"] = rms(
        [
            y[n] - by_index(y[mask[n]], warm[past][mask[n]], warm[past][n])
            for n in range(N)
        ]
    )
    # and with the ridge chosen without that winter
    said["left_out"]["nested"] = rms(
        [
            y[n]
            - forecast(K[np.ix_(mask[n], mask[n])], y[mask[n]], K[n : n + 1, mask[n]])[
                0
            ][0]
            for n in range(N)
        ]
    )
    # maps that belong to other winters
    rng = np.random.default_rng(CONFIG["seed"])
    said["shuffled"] = [
        float(np.sqrt((left_out(K, rng.permutation(y)) ** 2).mean(1).min()))
        for _ in range(SHUFFLES)
    ]

    # the two solves
    M, z = A - A.mean(0), y - y.mean()
    alpha = dual(middle(K), z, ridge)
    w = M.T @ alpha
    box = slice(
        None, None, 4
    )  # a quarter of the cells is enough to compare, and solves in a second
    small = (
        primal(M[:, box], z, ridge),
        M[:, box].T @ dual(M[:, box] @ M[:, box].T, z, ridge),
    )
    said["agree"] = dict(
        columns=small[0].size,
        largest=float(abs(small[0] - small[1]).max() / abs(small[0]).max()),
    )
    said["fit"] = dict(
        error=rms(z - M @ w),
        alpha=alpha.tolist(),
        left_over=float(abs(alpha - (z - M @ w) / ridge).max()),
    )
    values, U = (v[..., ::-1] for v in np.linalg.eigh(middle(K)))
    said["values"] = values.tolist()

    # each winter from the ones before it
    rows = [
        dict(
            year=int(year[n]),
            rain=float(y[n]),
            mean=float(y[:n].mean()),
            nino=float(by_index(y[:n], warm[:n], warm[n])),
        )
        | dict(
            zip(
                ("map", "ridge"),
                (
                    float(np.ravel(v)[0])
                    for v in forecast(K[:n, :n], y[:n], K[n : n + 1, :n])
                ),
                strict=True,
            )
        )
        for n in range(FIRST - year[0], N)
    ]
    said["forward"] = rows
    said["forward_error"] = {
        k: rms([r[k] - r["rain"] for r in rows]) for k in ("mean", "nino", "map")
    }
    said["forward_wins"] = sum(
        abs(r["map"] - r["rain"]) < abs(r["nino"] - r["rain"]) for r in rows
    )
    # the winter that is not over
    guess, _ = forecast(K, y, X[~past] @ A.T)
    said["next"] = dict(
        year=int(year[~past][0]),
        map=float(guess[0]),
        nino=float(by_index(y, warm[past], warm[~past])[0]),
        warm=float(warm[~past][0]),
    )
    # and without the winters with the largest votes
    for name, gone in (("without_1997", [1997]), ("without_three", [1997, 2015, 2023])):
        rest = ~np.isin(year[past], gone)
        said["next"][name] = float(
            forecast(K[np.ix_(rest, rest)], y[rest], X[~past] @ A[rest].T)[0][0]
        )

    show = U[:, :6] * np.sign(U[np.argmax(abs(U[:, :6]), 0), range(6)])
    maps = dict(
        weights=w, patterns=M.T @ show / np.sqrt(values[:6]), series=show, warm=warm
    )
    (HERE / "fits/spaces.json").write_text(json.dumps(said) + "\n")
    np.savez_compressed(
        HERE / "fits/maps.npz", **{k: v.astype(np.float32) for k, v in maps.items()}
    )
    print(
        {
            k: v
            for k, v in said.items()
            if k not in ("shuffled", "values", "forward", "fit")
        },
        "shuffled",
        np.percentile(said["shuffled"], [0, 5, 50]),
    )
    print(
        year[past][np.argsort(-abs(alpha))[:8]],
        np.round(np.sort(-abs(alpha))[:8], 1),
        "fit",
        said["fit"]["error"],
        said["fit"]["left_over"],
        np.round(100 * values[:6] / values.sum(), 1),
    )
