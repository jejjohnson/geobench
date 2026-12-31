"""What the caches do on January 2020, with the fitted settings, against the exact answer: the numbers behind the figures."""

import json

import numpy as np
from model import (
    FIT_MONTH,
    HERE,
    cached_variance,
    covariance,
    kernel,
    lanczos,
    load,
    sea,
)
from months import per_float, without_floats
from scipy.linalg import cho_factor, cho_solve, cholesky

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


STEPS = CONFIG["steps"]
SOLVES = CONFIG["solves"]
RANK, SEED = CONFIG["rank"], CONFIG["seed"]


def preconditioner(K, shift, rank):
    """r to (L Lᵀ + shift)⁻¹ r, with L from `rank` steps of a pivoted Cholesky."""
    left, L = np.diag(K).copy(), np.zeros((len(K), rank))
    for j in range(rank):
        p = left.argmax()
        L[:, j] = (K[:, p] - L[:, :j] @ L[p, :j]) / np.sqrt(left[p])
        left = np.maximum(left - L[:, j] ** 2, 0)
    small = np.linalg.inv(np.diag(shift * np.ones(rank)) + L.T @ L)
    return lambda r: (r - L @ (small @ (L.T @ r))) / shift


def cg_steps(A, b, ready, tolerances=(1e-4, 1e-8)):
    """How many steps of conjugate gradients until the residual is below each tolerance."""
    x, r, z = np.zeros_like(b), b.copy(), ready(b)
    q, rz, out = z, b @ z, {}
    for j in range(1, 1000):
        w = A @ q
        a = rz / (q @ w)
        x, r = x + a * q, r - a * w
        off = np.linalg.norm(r) / np.linalg.norm(b)
        out |= {f"{t:g}": j for t in tolerances if off < t and f"{t:g}" not in out}
        if off < min(tolerances):
            break
        z = ready(r)
        rz, old = r @ z, rz
        q = z + rz / old * q
    return out


def from_lanczos(A, y, cross, exact, theta, inverse):
    """The error bar after a number of steps, how far off it is and can be, and what goes wrong at single readings."""
    Q, T = lanczos(A, y, max(STEPS))
    over, table = [], {}
    for J in STEPS:
        variance, weights = cached_variance(Q[:, :J], T[:J, :J], cross, theta["size"])
        gap = variance - exact
        bound = ((A @ weights - cross) ** 2).sum(0) / theta["noise"] ** 2
        assert (gap > -1e-6).all() and (gap <= bound * (1 + 1e-6) + 1e-6).all()
        over.append(np.sqrt(variance))
        block = (Q[:, :J] * np.linalg.solve(T[:J, :J], Q[:, :J].T).T).sum(1)
        table[J] = dict(
            ratio=np.median(np.sqrt(variance / exact)), ratio_max=np.sqrt(variance / exact).max(), gap=np.median(gap), bound=np.median(bound),
            left_out=np.median(np.sqrt(np.diag(inverse) / block)),
        )  # fmt: skip
    return np.array(over), table


def from_random_numbers(data, theta, places, factor, cross, exact):
    """The variance from random signs, from draws of the explained part, and from the spread of the misses."""
    rng = np.random.default_rng(SEED)
    n, m, most = len(data["y"]), len(places), max(SOLVES)
    both = np.concatenate([places, data["where"]])
    root = cholesky(
        kernel(both, both, theta) + 1e-8 * theta["size"] ** 2 * np.eye(m + n),
        lower=True,
    )
    explained = cross.T @ cho_solve(factor, cross)
    signs = rng.choice([-1.0, 1.0], (m, most))
    first = signs * (explained @ signs)
    second = (
        cross.T @ cho_solve(factor, np.tril(factor[0]) @ rng.normal(size=(n, most)))
    ) ** 2
    pretend = root @ rng.normal(size=(m + n, most))
    floats, index = np.unique(data["name"], return_inverse=True)
    read = (
        pretend[m:]
        + theta["own"] * rng.normal(size=(len(floats), most))[index]
        + theta["noise"] * rng.normal(size=(n, most))
    )
    third = (pretend[:m] - cross.T @ cho_solve(factor, read)) ** 2
    size, table = theta["size"] ** 2, {}
    out = dict(signs=[], draws=[], misses=[])
    for S in SOLVES:
        new = dict(
            signs=size - first[:, :S].mean(1),
            draws=size - second[:, :S].mean(1),
            misses=third[:, :S].mean(1),
        )
        table[S] = {k: np.sqrt(np.mean((v - exact) ** 2)) for k, v in new.items()} | {
            f"{k}_negative": (v < 0).mean() for k, v in new.items()
        }
        table[S]["misses_relative"] = np.sqrt(
            np.mean((np.sqrt(new["misses"] / exact) - 1) ** 2)
        )
        for k, v in new.items():
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}, table


def left_out(data, theta, inverse, v, K):
    """Every float with everything in, without the reading, and without all of its readings."""
    names, index = np.unique(data["name"], return_inverse=True)
    alone = np.diag(inverse)
    miss, var = without_floats(inverse, v, index, theta["own"])
    each = data["y"] - K @ v, v / alone, np.sqrt(1 / alone)
    everything, one, one_sd = (per_float(index, x) for x in each)
    return np.stack([names, everything, one, one_sd, miss, np.sqrt(var)], axis=1)


if __name__ == "__main__":
    theta = json.loads((HERE / "fits/settings.json").read_text())["offset"]["settings"]
    data, (places, _) = load(FIT_MONTH), sea()
    A, K, cross = (
        covariance(data, theta),
        kernel(data["where"], data["where"], theta),
        kernel(data["where"], places, theta),
    )
    factor = cho_factor(A, lower=True)
    v, inverse = cho_solve(factor, data["y"]), cho_solve(factor, np.eye(len(A)))
    exact = theta["size"] ** 2 - (cross * (inverse @ cross)).sum(0)
    values = np.linalg.eigvalsh(A)

    ready = preconditioner(
        A - theta["noise"] ** 2 * np.eye(len(A)), theta["noise"] ** 2, RANK
    )
    over, love = from_lanczos(A, data["y"], cross, exact, theta, inverse)
    random, solves = from_random_numbers(data, theta, places, factor, cross, exact)
    out = dict(
        readings=len(A), floats=len(np.unique(data["name"])), places=len(places), mean=data["mean"], condition=values[-1] / values[0],
        variance=np.median(exact), bar=np.quantile(np.sqrt(exact), [0, 0.1, 0.5, 0.9, 1]).tolist(),
        cg=dict(readings=cg_steps(A, data["y"], ready), place=cg_steps(A, cross[:, 100], ready), unit=cg_steps(A, np.eye(len(A))[100], ready)),
        love=love, solves=solves,
    )  # fmt: skip
    (HERE / "fits/caches.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(
        HERE / "fits/caches.npz",
        bar=np.sqrt(exact),
        over=over,
        floats=left_out(data, theta, inverse, v, K),
        **random,
    )
