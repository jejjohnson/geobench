"""Hot days per sea: the counts, the priors on a map and the solve.

The model of tutorial 4.2: y_i ~ Binomial(n_i, p_i), logit p_i = β + α_c(i) + σ (√(1−φ) v_i + √φ u_i), where
u is the intrinsic field of the map, rescaled in each part. With 98 seas everything fits in small dense
matrices, so the settings are averaged over a full grid; each point of it is a Laplace approximation. The
page itself calls pyrox-lgm, which keeps the sparse precision; `compare.py` checks one against the other.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
WORLD_SD = np.sqrt(CONFIG["world_sd"])  # the level of the world: no opinion
SD_TOP = CONFIG["sd_top"]  # P(σ > 1 logit) = 0.01, for the seas and for the parts
SHARE_LOW = CONFIG["share_low"]  # P(φ < 0.5) = 2/3
SDS, SHARES = (
    np.exp(np.linspace(*np.log(CONFIG["sds"][:2]), CONFIG["sds"][2])),
    1 / (1 + np.exp(-np.linspace(*CONFIG["share_logits"]))),
)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(41)
SEED = CONFIG["seed"]


def map_of_seas():
    """The outlines file, with the links as a matrix."""
    seas = json.loads((HERE / "data/seas.json").read_text(encoding="utf-8"))
    part = np.array(seas["part"])
    W = np.zeros((len(part), len(part)))
    for i, j in seas["links"]:
        W[i, j] = W[j, i] = 1
    return seas, part, W


def counts(every=1, first=0):
    """Days with a buoy and hot days of each sea. A sea with several buoys on a day has one of them drawn."""
    table = pd.read_csv(HERE / "data/buoys.csv.gz")
    lot = np.random.default_rng(SEED).random(len(table))
    one = (
        table.assign(lot=lot)
        .sort_values("lot")
        .drop_duplicates(["day", "sea"])
        .sort_values(["sea", "day"])
    )
    one = one[one.day % every == first]
    one = one.assign(hot=one.temp_c > one.limit_c)
    size = len(map_of_seas()[1])
    return (
        np.bincount(one.sea, minlength=size),
        np.bincount(one.sea, one.hot, minlength=size),
        one,
    )


def truth():
    """The share of hot days that the satellite saw: the average over the sea and over the year."""
    return (
        pd.read_csv(HERE / "data/satellite.csv.gz").groupby("sea").hot.mean().to_numpy()
    )


def shared(W, part):
    """The covariance of u: ones in each part have variance zero, and the typical variance is one."""
    R, S = np.diag(W.sum(1)) - W, np.zeros_like(W)
    for c in np.unique(part):
        here = np.ix_(part == c, part == c)
        level = np.full(R[here].shape, 1 / (part == c).sum())
        block = np.linalg.inv(R[here] + level) - level
        S[here] = block / np.exp(np.log(np.diag(block)).mean())
    return S


def log_prior_sd(sd):
    """Exponential in σ, times σ for the grid in log σ."""
    rate = -np.log(SD_TOP[1]) / SD_TOP[0]
    return np.log(rate * sd) - rate * sd


def log_prior_share(shares, S):
    """The PC prior of φ (Riebler et al., 2016) on the grid, for equal steps in logit φ."""
    g = np.clip(np.linalg.eigvalsh(S), 0, None)

    def distance(p):
        return np.sqrt(np.sum(p * (g - 1) - np.log1p(p * (g - 1)), axis=-1))

    def slope(p, step=1e-6):
        return (distance(p + step * p * (1 - p)) - distance(p - step * p * (1 - p))) / (
            2 * step
        )

    rate = -np.log(1 - SHARE_LOW[1]) / distance(np.array([SHARE_LOW[0]]))
    p = np.asarray(shares)[:, None]
    return np.log(rate) - rate * distance(p) + np.log(slope(p))


def laplace(K, y, n):
    """Mode of the logits at the counted seas, and the log evidence: K is (seas, seas), y and n are counts."""
    eta = np.full(len(y), np.log((y.sum() + 1) / (n.sum() - y.sum() + 1)))
    a = np.linalg.solve(K, eta)

    def goal(a):
        eta = K @ a
        return y @ eta - n @ np.logaddexp(0, eta) - 0.5 * a @ eta

    for _ in range(60):
        eta = K @ a
        p = 1 / (1 + np.exp(-eta))
        root = np.sqrt(n * p * (1 - p))
        L = np.linalg.cholesky(np.eye(len(y)) + root[:, None] * K * root)
        b = root**2 * eta + y - n * p
        new = b - root * np.linalg.solve(L.T, np.linalg.solve(L, root * (K @ b)))
        step, now = 1.0, goal(a)
        while goal(a + step * (new - a)) < now - 1e-9 and step > 1e-4:
            step /= 2
        done = np.abs(K @ (new - a)).max() < 1e-8
        a = a + step * (new - a)
        if done:
            break
    else:
        raise RuntimeError("the Newton steps did not settle")
    return a, root, L, goal(a) - np.log(np.diag(L)).sum()


def fit(n, y, part, W, sds=SDS, part_sds=SDS, shares=SHARES):
    """Average over the settings: weights on the grid, and mean, sd and 95 % range of p for every sea."""
    seen, S = n > 0, shared(W, part)
    together = (part[:, None] == part).astype(float)
    shape = len(part_sds), len(sds), len(shares)
    log_w, m, v = (
        np.empty(shape),
        np.empty((*shape, len(n))),
        np.empty((*shape, len(n))),
    )
    prior_share = log_prior_share(shares, S) if len(shares) > 1 else np.zeros(1)
    for i, part_sd in enumerate(part_sds):
        for j, sd in enumerate(sds):
            for k, share in enumerate(shares):
                K = (
                    WORLD_SD**2
                    + part_sd**2 * together
                    + sd**2 * ((1 - share) * np.eye(len(n)) + share * S)
                )
                a, root, L, score = laplace(
                    K[np.ix_(seen, seen)] + 1e-9 * np.eye(seen.sum()), y[seen], n[seen]
                )
                half = np.linalg.solve(L, root[:, None] * K[seen])
                m[i, j, k], v[i, j, k] = K[:, seen] @ a, np.diag(K) - (half**2).sum(0)
                log_w[i, j, k] = (
                    score + log_prior_sd(part_sd) + log_prior_sd(sd) + prior_share[k]
                )
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return dict(
        weights=w,
        **shares_of(
            w.ravel(), m.reshape(-1, len(n)), np.maximum(v, 0).reshape(-1, len(n))
        ),
    )


def shares_of(w, m, v):
    """The mixture of Gaussians in the logits, as a share of days."""
    keep = w > 1e-6 * w.max()
    w, m, v = w[keep] / w[keep].sum(), m[keep], v[keep]
    q = WEIGHTS / WEIGHTS.sum()
    p = 1 / (1 + np.exp(-(m[:, None] + np.sqrt(v)[:, None] * NODES[None, :, None])))
    joint = w[:, None] * q
    mean = np.einsum("kq,kqi->i", joint, p)
    spread = np.sqrt(np.einsum("kq,kqi->i", joint, (p - mean) ** 2))
    grid = np.linspace(-14, 10, 1201)
    z = (grid[:, None, None] - m) / np.sqrt(v)
    chance = np.einsum("k,gki->gi", w, ndtr(z))
    low, high = (
        np.array([np.interp(c, chance[:, i], grid) for i in range(m.shape[1])])
        for c in (0.025, 0.975)
    )
    eta = w @ m
    return dict(
        mean=mean,
        sd=spread,
        low=1 / (1 + np.exp(-low)),
        high=1 / (1 + np.exp(-high)),
        eta=eta,
        eta_sd=np.sqrt(w @ (v + (m - eta) ** 2)),
    )
