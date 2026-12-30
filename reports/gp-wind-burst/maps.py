"""The wind over ten days from buoys and speeds, and what ASCAT, which no fit has seen, says about it.

The methods: only the buoys, one round and more rounds of the recipe with matched moments, the same with a Taylor series,
and a simple rival without vectors: the speed from a map of all speeds, the direction from the buoys.
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from model import (
    DEGREE,
    END,
    HERE,
    PIECES,
    SEED,
    START,
    altimeters,
    ask_buoys,
    buoys,
    elsewhere,
    fifth,
    matern,
    prior_of,
    recipe,
    scatterometer,
    settings,
    through,
)
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WAYS = {
    "slope": ("slope", 1),
    "slope_10": ("slope", 10),
    "round_1": (fifth(2 * PIECES), 1),
    "round_2": (fifth(2 * PIECES), 2),
    "round_3": (fifth(2 * PIECES), 3),
    "round_10": (fifth(2 * PIECES), 10),
}
SCALE = np.array(CONFIG["scale"])  # an hour counts like 25 km
KNOWN = list(
    CONFIG["known"]
)  # how well the buoys know the direction: |mean| over the standard deviation
STRONG = CONFIG["strong"]  # m/s, a fresh breeze
DRAWS = CONFIG["draws"]


def each_log(mean, cov, wind, small):
    """Log density of the wind (n, 2) under N(mean, cov + squalls), and the squared distance in units of it."""
    S = cov + np.diag(small**2)
    z = np.linalg.solve(np.linalg.cholesky(S), (wind - mean)[..., None])[..., 0]
    return -0.5 * (z**2).sum(1) - 0.5 * np.linalg.slogdet(S)[1] - np.log(2 * np.pi), (
        z**2
    ).sum(1)


def length(mean, cov, small):
    """The mean speed, by nine points of a rule with three on each axis."""
    x, w = np.sqrt(3) * np.array([-1.0, 0, 1]), np.array([1, 4, 1]) / 6
    root = np.linalg.cholesky(cov + np.diag(small**2))
    points = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    return (
        np.hypot(*np.moveaxis(mean[:, None] + points @ root.transpose(0, 2, 1), -1, 0))
        @ np.outer(w, w).ravel()
    )


def compare(mean, cov, wind, small):
    log, far = each_log(mean, cov, wind, small)
    return dict(
        rmse=np.sqrt(((wind - mean) ** 2).mean(0)).round(3).tolist(),
        log=round(float(log.mean()), 3),
        speed=round(
            float(
                np.sqrt(((np.hypot(*wind.T) - length(mean, cov, small)) ** 2).mean())
            ),
            3,
        ),
        far=round(float(far.mean()), 2),
    )


def above(mean, cov, small, rng):
    """The chance of more than STRONG."""
    root = np.linalg.cholesky(cov + np.diag(small**2))
    z = rng.standard_normal((400, 2))
    return (
        np.hypot(*np.moveaxis(mean[:, None] + z @ root.transpose(0, 2, 1), -1, 0))
        > STRONG
    ).mean(1)


def together(field, belief, new):
    """Mean (M, 2) and joint covariance (2M, 2M) of the smooth field at new places."""
    new = jnp.asarray(new)
    own = np.asarray(field.cov(new, new))
    M = len(new)
    cov = np.zeros((M, 2, M, 2))
    for c in range(2):
        cov[:, c, :, c] = own[c]
    mean = np.asarray(field.mean(new))
    if belief is not None:
        half = [
            through(belief.sites.A[..., c], table)
            for c, table in enumerate(field.cov(belief.where, new))
        ]
        V = np.stack(
            [np.asarray(solve_triangular(belief.root, h, lower=True)) for h in half], -1
        ).reshape(len(belief.weight), 2 * M)
        mean = mean + np.stack([np.asarray(h.T @ belief.weight) for h in half], -1)
        cov = cov.reshape(2 * M, 2 * M) - V.T @ V
    return mean, cov.reshape(2 * M, 2 * M)


def diag2(v):
    return v[:, :, None] * np.eye(2)


def plain_speeds(read, at, said, new, p):
    """A GP on the speeds of altimeters and buoys as plain numbers, with the reaches of the east wind."""
    x = np.concatenate([read.where.mean(1), at])
    y = np.concatenate([read.speed, np.hypot(*said.T)])
    middle, size = y.mean(), y.std()
    p = jnp.asarray(np.r_[size, p[0, 1:4], 0.0])
    root = np.linalg.cholesky(
        np.asarray(matern(p, jnp.asarray(x), jnp.asarray(x))) + np.eye(len(x))
    )
    return middle + np.asarray(
        matern(p, jnp.asarray(new), jnp.asarray(x))
    ) @ np.linalg.solve(root.T, np.linalg.solve(root, y - middle))


if __name__ == "__main__":
    p, buoy, noise = settings()
    small = p[:, 5]
    read = altimeters(START, END)
    at, said, _ = buoys(START, END)
    x, wind, instrument = scatterometer(START, END)
    rng = np.random.default_rng(SEED)
    some = np.sort(rng.choice(len(x), 20000, replace=False))
    x, wind, instrument = x[some], wind[some], instrument[some]
    # a pass of ASCAT is the unit that shares its errors
    _, passes = np.unique(
        np.stack([instrument // 2, np.round(x[:, 2] / 1.7)], 1),
        axis=0,
        return_inverse=True,
    )

    field = ask_buoys(p, at, said, buoy)
    prior = prior_of(field, read.where)
    # the smooth field on a grid every 12 hours, and along the equator
    lat, lon, hours = (
        np.arange(-12.0, 12.1, 2.0),
        np.arange(161.0, 210.0, 2.0),
        START + np.arange(6.0, 240.0, 12.0),
    )
    H, La, Lo = np.meshgrid(hours, lat, lon, indexing="ij")
    grid = np.stack([(Lo - 185) * DEGREE, La * DEGREE, H], -1).reshape(-1, 3)

    results = {
        "buoys": (
            np.asarray(field.mean(jnp.asarray(x))),
            diag2(
                np.asarray(
                    jax.vmap(lambda o: field.cov(o[None], o[None])[:, 0, 0])(
                        jnp.asarray(x)
                    )
                )
            ),
        )
    }
    saved = {
        "buoys_mean": np.asarray(field.mean(jnp.asarray(grid))),
        "buoys_cov": diag2(
            np.asarray(
                jax.vmap(lambda o: field.cov(o[None], o[None])[:, 0, 0])(
                    jnp.asarray(grid)
                )
            )
        ),
    }
    seconds, moved, beliefs = {}, {}, {}
    for name, (how, rounds) in WAYS.items():
        began = time.time()
        belief, _, _, moves = recipe(prior, read.speed, noise, how, rounds)
        seconds[name], moved[name], beliefs[name] = (
            round(time.time() - began, 1),
            np.round(moves, 3).tolist(),
            belief,
        )
        results[name] = elsewhere(field, belief, x)
        print(name, compare(*results[name], wind, small), moved[name][-1], flush=True)
        if name in ("round_1", "round_10"):
            saved[f"{name}_mean"], saved[f"{name}_cov"] = elsewhere(field, belief, grid)

    towards = results["buoys"][0] / np.hypot(*results["buoys"][0].T)[:, None]
    rival = plain_speeds(read, at, said, x, p)[:, None] * towards
    from_buoys = np.sqrt(np.einsum("nii->n", results["buoys"][1]) / 2)
    known = np.hypot(*results["buoys"][0].T) / from_buoys
    near = cKDTree(np.asarray(prior.where) * SCALE).query(x * SCALE)[0] < 250
    logs = {n: each_log(*r, wind, small)[0] for n, r in results.items()}
    out = dict(
        readings=len(read.speed),
        tracks=len(np.unique(read.track)),
        buoy_days=len(at),
        cells=len(x),
        passes=int(passes.max() + 1),
        near=round(float(near.mean()), 3),
        seconds=seconds,
        moved=moved,
        extra=round(
            float(np.sqrt(np.asarray(beliefs["round_1"].sites.var) - noise**2).mean()),
            3,
        ),
        ways={},
        known=[],
    )
    strong = np.hypot(*wind.T) > STRONG
    sums = lambda v: np.bincount(passes, v)
    for name, r in results.items():
        # the difference to the buoys, with an error from redrawing whole passes
        gain, many = sums(logs[name] - logs["buoys"]), sums(np.ones(len(x)))
        redraw = rng.integers(0, len(many), (2000, len(many)))
        out["ways"][name] = dict(
            **compare(*r, wind, small),
            gain=round(float(gain.sum() / many.sum()), 3),
            gain_error=round(
                float((gain[redraw].sum(1) / many[redraw].sum(1)).std()), 3
            ),
            brier=round(float(((above(*r, small, rng) - strong) ** 2).mean()), 4),
        )
    out["ways"]["rival"] = dict(
        rmse=np.sqrt(((wind - rival) ** 2).mean(0)).round(3).tolist(),
        speed=round(
            float(np.sqrt(((np.hypot(*wind.T) - np.hypot(*rival.T)) ** 2).mean())), 3
        ),
        brier=round(
            float((((np.hypot(*rival.T) > STRONG) - 1.0 * strong) ** 2).mean()), 4
        ),
    )
    out["ways"]["always"] = dict(
        brier=round(float(strong.mean() * (1 - strong.mean())), 4),
        share=round(float(strong.mean()), 3),
    )
    for a, b in zip(KNOWN[:-1], KNOWN[1:], strict=True):
        pick = near & (known >= a) & (known < b)
        out["known"].append(
            dict(
                low=a,
                high=b,
                share=round(float(pick.mean()), 3),
                ways={
                    n: dict(
                        rmse=np.sqrt(((wind - r[0]) ** 2)[pick].mean(0))
                        .round(3)
                        .tolist(),
                        log=round(float(logs[n][pick].mean()), 3),
                    )
                    for n, r in results.items()
                },
            )
        )

    # what share of the box had more than STRONG, at noon of each day, as ASCAT would see it
    full, all_wind, _ = scatterometer(START, END)
    box = np.stack(
        np.meshgrid(
            np.arange(161.25, 210, 2.5), np.arange(-11.25, 12, 2.5), indexing="ij"
        ),
        -1,
    ).reshape(-1, 2)
    cell = lambda v: (
        np.floor((v[:, 0] / DEGREE + 25) / 2.5) * 100
        + np.floor((v[:, 1] / DEGREE + 12.5) / 2.5)
    )
    out["strong"] = []
    for day in range(10):
        spot = np.stack(
            [
                (box[:, 0] - 185) * DEGREE,
                box[:, 1] * DEGREE,
                np.full(len(box), START + 24 * day + 12),
            ],
            -1,
        )
        today = full[:, 2] // 24 == START // 24 + day
        ids, back = np.unique(cell(full[today]), return_inverse=True)
        share = np.bincount(back, np.hypot(*all_wind[today].T) > STRONG) / np.bincount(
            back
        )
        row = dict(day=5 + day, ascat=round(float(share.mean()), 3), squares=len(ids))
        for name in ("buoys", "round_1", "round_10"):
            mean, cov = together(field, beliefs.get(name), spot)
            draws = (
                mean.ravel()
                + rng.standard_normal((DRAWS, 2 * len(box)))
                @ np.linalg.cholesky(cov + 1e-6 * np.eye(len(cov))).T
            )
            wind_there = draws.reshape(DRAWS, -1, 2) + small * rng.standard_normal(
                (DRAWS, len(box), 2)
            )
            above = (np.hypot(*np.moveaxis(wind_there, -1, 0)) > STRONG).mean(1)
            row[name] = [
                round(float(v), 3)
                for v in (above.mean(), *np.quantile(above, [0.025, 0.975]))
            ]
        out["strong"].append(row)
    (HERE / "fits/maps.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        HERE / "fits/maps.npz",
        lat=lat,
        lon=lon,
        hours=hours - START,
        **{k: np.asarray(v, np.float32) for k, v in saved.items()},
    )
    print(json.dumps({k: v for k, v in out.items() if k != "moved"}, indent=None))
