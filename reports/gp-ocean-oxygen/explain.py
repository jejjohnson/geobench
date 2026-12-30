"""The simpler model against the exact one on 4,742 bottles off Mexico, where the exact GP is still possible. Minutes.

    python reports/gp-ocean-oxygen/explain.py

Writes `fits/explain.json` (what each order, number and kind of neighbour loses) and `fits/explain.npz` (the section at
110° W from few and from all bottles, and the order of the bottles).
"""

import json

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import model
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


PATCH = CONFIG["patch"]  # ° E and ° N
COUNTS = list(CONFIG["counts"])
RIDGE = list(CONFIG["ridge"])
FIELD, PAIRS = list(CONFIG["field"]), list(CONFIG["pairs"])
LATS, DEPTHS, WEST_110 = (
    np.linspace(*CONFIG["lats"]),
    np.linspace(*CONFIG["depths"]),
    CONFIG["west_110"],
)


def patch():
    """The bottles of the patch, and their oxygen without the mean profile of the fit."""
    bottles = model.load()
    west, east, south, north = PATCH
    near = bottles.where(
        (bottles.lon >= west)
        & (bottles.lon <= east)
        & (bottles.lat >= south)
        & (bottles.lat <= north)
    )
    mean = json.loads((model.HERE / "fits/settings.json").read_text())["profile"]
    return near, near.oxygen - np.interp(near.depth, model.LEVELS, mean)


def in_km(a, b):
    """A kernel that falls with the distance in km, to find the neighbours that are closest in km."""
    scale = jnp.array([1.0, 1.0, 1e-3])
    return jnp.exp(
        -jnp.sqrt(jnp.sum(((a[:, None] - b) * scale) ** 2, -1) + 1e-12) / 1000
    )


def orders(theta, bottles):
    return {
        "spread": model.spread_out(theta, bottles.x),
        "random": np.random.default_rng(CONFIG["seed"]).permutation(len(bottles.lon)),
        "file": np.arange(len(bottles.lon)),
        "depth": np.lexsort((bottles.lat, bottles.depth)),
    }


if __name__ == "__main__":
    theta = json.loads((model.HERE / "fits/settings.json").read_text())["settings"]
    bottles, y = patch()
    x, n, k, nugget = bottles.x, len(y), model.kernel(theta), theta["noise"] ** 2
    K = np.asarray(k(jnp.asarray(x), jnp.asarray(x)))
    A = K + nugget * np.eye(n)
    factor = cholesky(A, lower=True)
    logdet = 2 * np.log(np.diag(factor)).sum()
    exact = -0.5 * (y @ cho_solve((factor, True), y) + logdet + n * np.log(2 * np.pi))
    out = dict(bottles=n, exact=exact, counts=COUNTS, kl={}, score={}, field={}, gap={})
    print(n, exact, flush=True)

    def judge(order, count, choose=None):
        """What it loses (KL, nats), its own score, and its factors."""
        ordered = jnp.asarray(x[order])
        near = gl.vecchia_neighbors(choose or k, ordered, num_neighbors=count)
        weights, left = gl.vecchia_factors(k, ordered, near, nugget=nugget)
        z = gl.vecchia_whiten(weights, left, near, jnp.asarray(y[order]))
        whole = float(jnp.sum(jnp.log(left)))
        return (
            0.5 * (whole - logdet),
            -0.5 * (float(z @ z) + whole + n * np.log(2 * np.pi)),
            near,
        )

    order_of = orders(theta, bottles)
    for name, order in order_of.items():
        out["kl"][name], out["score"][name] = zip(
            *(judge(order, count)[:2] for count in COUNTS), strict=True
        )
        print(name, np.round(out["kl"][name], 1), flush=True)
    order = order_of["spread"]
    out["kl"]["km"] = [judge(order, count, in_km)[0] for count in COUNTS]
    print("km", np.round(out["kl"]["km"], 1), flush=True)

    # a larger size and a longer reach, with size² / reach³ kept: the neighbours hardly see it
    out["ridge"] = []
    for times in RIDGE:
        wide = (
            theta
            | dict(size=theta["size"] * times)
            | {
                name: theta[name] * times ** (2 / 3)
                for name in ("east", "north", "down")
            }
        )
        k_wide = model.kernel(wide)
        low = cholesky(
            np.asarray(k_wide(jnp.asarray(x), jnp.asarray(x))) + nugget * np.eye(n),
            lower=True,
        )
        z = solve_triangular(low, y, lower=True)
        ordered = jnp.asarray(x[order])
        near = gl.vecchia_neighbors(k_wide, ordered, num_neighbors=model.NEIGHBOURS)
        few = model.score(wide, ordered, jnp.asarray(y[order]), near)
        out["ridge"].append(
            dict(
                times=times,
                exact=-0.5 * (z @ z + n * np.log(2 * np.pi))
                - np.log(np.diag(low)).sum(),
                few=float(few),
            )
        )
        print("ridge", out["ridge"][-1], flush=True)

    # neighbours of the ocean itself, with the noise added afterwards
    ordered, sorted_A = jnp.asarray(x[order]), A[np.ix_(order, order)]
    for count in FIELD:
        near = gl.vecchia_neighbors(k, ordered, num_neighbors=count)
        simpler = np.linalg.inv(
            np.asarray(gl.vecchia_precision(k, ordered, near).as_matrix())
        ) + nugget * np.eye(n)
        low = cholesky(simpler, lower=True)
        loss = (
            np.trace(cho_solve((low, True), sorted_A))
            - n
            + 2 * np.log(np.diag(low)).sum()
            - logdet
        )
        out["field"][count] = 0.5 * loss
        print("field", count, out["field"][count], flush=True)

    # the covariance that we got, for random pairs of bottles
    i, j = np.random.default_rng(CONFIG["seed_main"]).integers(0, n, (2, 1500))
    scaled = x / np.asarray(model.reach(theta))
    out["pair_r"] = (
        np.linalg.norm(scaled[order[i]] - scaled[order[j]], axis=1).round(3).tolist()
    )
    out["pair_k"] = (K[order[i], order[j]] / theta["size"] ** 2).round(4).tolist()
    for count in PAIRS:
        near = gl.vecchia_neighbors(k, ordered, num_neighbors=count)
        got = np.linalg.inv(
            np.asarray(
                gl.vecchia_precision(k, ordered, near, nugget=nugget).as_matrix()
            )
        ) - nugget * np.eye(n)
        out["gap"][count] = (got[i, j] / theta["size"] ** 2).round(4).tolist()

    # the section at 110° W
    lat, depth = (part.ravel() for part in np.meshgrid(LATS, DEPTHS))
    there = model.places(np.full(len(lat), WEST_110), lat, depth)
    cross = np.asarray(k(jnp.asarray(there), jnp.asarray(x)))
    mean = cross @ cho_solve((factor, True), y)
    bar = np.sqrt(
        theta["size"] ** 2 - (solve_triangular(factor, cross.T, lower=True) ** 2).sum(0)
    )
    section, out["map"] = (
        {"exact": np.stack([mean, bar])},
        dict(off=[], bar=[], exact_bar=bar.mean()),
    )
    for count in COUNTS:
        m, v = model.predict(
            theta, jnp.asarray(x), jnp.asarray(y), jnp.asarray(there), count
        )
        section[str(count)] = np.stack([m, np.sqrt(v)])
        out["map"]["off"].append(float(np.sqrt(np.mean((m - mean) ** 2))))
        out["map"]["bar"].append(float(np.sqrt(v).mean()))
    print(out["map"])
    jax.clear_caches()
    np.savez_compressed(
        model.HERE / "fits/explain.npz",
        spread=order,
        random=order_of["random"],
        profile=np.interp(
            depth,
            model.LEVELS,
            json.loads((model.HERE / "fits/settings.json").read_text())["profile"],
        ),
        **{f"map_{a}": b.astype("f4") for a, b in section.items()},
    )
    (model.HERE / "fits/explain.json").write_text(json.dumps(out, default=float) + "\n")
