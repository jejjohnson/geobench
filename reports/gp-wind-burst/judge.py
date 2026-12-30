"""As good as exact, on three pieces of two days: annealed samples from the true posterior of the wind given the speeds.

The particles start as draws from what the buoys say, and the likelihood comes in slowly (sequential Monte Carlo with
Hamiltonian moves). So they can end on both sides of a ring, where a single chain stays on one side. Four independent
runs say how far we can trust it. Then every approximation is compared with it, and all of them with ASCAT.
"""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from maps import WAYS, compare
from model import (
    END,
    HERE,
    PIECES,
    START,
    altimeters,
    ask_buoys,
    blocks,
    buoys,
    elsewhere,
    prior_of,
    recipe,
    scatterometer,
    settings,
    speed,
)
from scipy.special import logsumexp

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


PARTICLES, KEEP, LEAPS, MOVES, RUNS = (
    CONFIG["particles"],
    CONFIG["keep"],
    CONFIG["leaps"],
    CONFIG["moves"],
    CONFIG["runs"],
)
PIECES_OF_TIME = list(CONFIG["pieces_of_time"])
HALF = CONFIG["half"]  # km to the west and east of 185° E


def anneal(prior, y, noise, seed):
    """Draws (pieces, PARTICLES, 2) of the wind, and log p(y)."""
    roots = [jnp.linalg.cholesky(c + 1e-6 * jnp.eye(len(c))) for c in prior.cov]
    middle = prior.mean.reshape(-1, 2)
    wind = lambda z: (
        jnp.stack([roots[c] @ z[c] for c in range(2)], -1) + middle[:, None]
    )
    fit = jax.jit(
        lambda z: (
            -0.5
            * (
                (
                    (
                        y
                        - speed(
                            wind(z).transpose(1, 0, 2).reshape(PARTICLES, -1, PIECES, 2)
                        )
                    )
                    / noise
                )
                ** 2
            ).sum(1)
        )
    )
    height = lambda z, b: b * fit(z) - 0.5 * (z**2).sum((0, 1))
    slope = jax.grad(lambda z, b: height(z, b).sum())

    @jax.jit
    def move(z, b, step, key):
        def one(state, key):
            z, now, step = state
            k1, k2, k3 = jax.random.split(key, 3)
            push = jax.random.normal(k1, z.shape)
            e = step * jax.random.uniform(k3, (PARTICLES,), minval=0.6, maxval=1.2)

            def leap(s, _):
                q = s[0] + e * s[1]
                return (q, s[1] + e * slope(q, b)), None

            (q, end), _ = jax.lax.scan(
                leap, (z, push + 0.5 * e * slope(z, b)), None, length=LEAPS
            )
            end = end - 0.5 * e * slope(q, b)
            there = height(q, b)
            gain = there - now + 0.5 * ((push**2) - (end**2)).sum((0, 1))
            chance = jnp.exp(jnp.minimum(0.0, jnp.nan_to_num(gain, nan=-1e9)))
            yes = jax.random.uniform(k2, (PARTICLES,)) < chance
            return (
                jnp.where(yes, q, z),
                jnp.where(yes, there, now),
                step * jnp.clip(0.2 + chance.mean(), 0.5, 1.5),
            ), None

        (z, _, step), _ = jax.lax.scan(
            one, (z, height(z, b), step), jax.random.split(key, MOVES)
        )
        return z, step

    key, start = jax.random.split(jax.random.key(seed))
    z, b, step, log_p, rounds = (
        jax.random.normal(start, (2, len(middle), PARTICLES)),
        0.0,
        0.3,
        0.0,
        0,
    )
    while b < 1.0:
        l = np.asarray(fit(z))
        share = lambda d: (lambda w: w.sum() ** 2 / (w**2).sum() / PARTICLES)(
            np.exp(d * (l - l.max()))
        )
        low, high = 0.0, 1.0 - b
        if share(high) < KEEP:
            for _ in range(40):
                half = 0.5 * (low + high)
                low, high = (half, high) if share(half) > KEEP else (low, half)
        w = np.exp(high * (l - l.max()))
        b, log_p, rounds = (
            min(1.0, b + high),
            log_p + np.log(w.mean()) + high * l.max(),
            rounds + 1,
        )
        key, k1, k2 = jax.random.split(key, 3)
        u = (np.arange(PARTICLES) + float(jax.random.uniform(k1))) / PARTICLES
        z, step = move(
            z[
                :,
                :,
                np.minimum(np.searchsorted(np.cumsum(w / w.sum()), u), PARTICLES - 1),
            ],
            b,
            step,
            k2,
        )
    return (
        np.asarray(wind(z)),
        float(log_p - 0.5 * len(y) * np.log(2 * np.pi * noise**2)),
        rounds,
    )


def carry(field, prior, where, draws, new, seed=CONFIG["seed"]):
    """Draws of the smooth field at new places, given draws at the pieces: (M, draws, 2)."""
    x, new, rng = (
        jnp.asarray(where.reshape(-1, 3)),
        jnp.asarray(new),
        np.random.default_rng(seed),
    )
    cross, own = (
        np.asarray(field.cov(x, new)),
        np.asarray(jax.vmap(lambda o: field.cov(o[None], o[None])[:, 0, 0])(new)),
    )
    before, out = np.asarray(prior.mean).reshape(-1, 2), []
    for c in range(2):
        back = np.linalg.solve(
            np.asarray(prior.cov[c]) + 1e-6 * np.eye(len(x)), cross[c]
        )
        left = np.sqrt(np.maximum(own[:, c] - (cross[c] * back).sum(0), 0))
        out.append(
            np.asarray(field.mean(new))[:, c, None]
            + back.T @ (draws[..., c] - before[:, c, None])
            + left[:, None] * rng.standard_normal((len(new), draws.shape[1]))
        )
    return np.stack(out, -1)


if __name__ == "__main__":
    p, buoy, noise = settings()
    at, said, _ = buoys(START, END)
    field, rows, extra = ask_buoys(p, at, said, buoy), [], {}
    for k, (a, b) in enumerate(PIECES_OF_TIME):
        read = altimeters(START + a, START + b)
        keep = abs(read.where[..., 0].mean(1)) < HALF
        read = type(read)(*[v[keep] for v in read])
        prior, y = prior_of(field, read.where), jnp.asarray(read.speed)
        began, runs = (
            time.time(),
            [anneal(prior, y, noise, 10 * k + r) for r in range(RUNS)],
        )
        took = time.time() - began
        each = np.array([r[0].mean(1) for r in runs])  # (RUNS, pieces, 2)
        draws = np.concatenate([r[0] for r in runs], 1)
        mean, sd = draws.mean(1), draws.std(1)
        x, wind, _ = scatterometer(START + a, START + b)
        some = np.flatnonzero(abs(x[:, 0]) < HALF - 200)
        some = np.random.default_rng(k).choice(some, 3000, replace=False)
        new = carry(field, prior, read.where, draws, x[some])
        spread = p[:, 5]
        log_exact = (
            logsumexp(
                -0.5 * (((wind[some][:, None] - new) / spread) ** 2).sum(-1), axis=1
            )
            - np.log(new.shape[1])
            - np.log(2 * np.pi * spread.prod())
        )
        length = np.hypot(
            *np.moveaxis(
                new + spread * np.random.default_rng(k).standard_normal(new.shape),
                -1,
                0,
            )
        ).mean(1)
        row = dict(
            hours=[a, b], readings=len(y), seconds=round(took), log_p=[round(r[1], 2) for r in runs], rounds=[r[2] for r in runs],
            between_runs=np.quantile(each.std(0, ddof=1) / np.sqrt(RUNS), [0.5, 0.9]).round(3).tolist(), sd=sd.mean(0).round(3).tolist(),
            wide=round(float((sd > 1.1 * np.sqrt(np.einsum("nii->ni", np.asarray(blocks(prior))).reshape(-1, 2))).any(1).mean()), 3),
            ways={"exact": dict(rmse=np.sqrt(((wind[some] - new.mean(1)) ** 2).mean(0)).round(3).tolist(), log=round(float(log_exact.mean()), 3), speed=round(float(np.sqrt(((np.hypot(*wind[some].T) - length) ** 2).mean())), 3))},
        )  # fmt: skip
        own = np.asarray(
            jax.vmap(lambda o: field.cov(o[None], o[None])[:, 0, 0])(
                jnp.asarray(x[some])
            )
        )
        found = {
            "buoys": (
                np.asarray(prior.mean).reshape(-1, 2),
                np.sqrt(np.einsum("nii->ni", np.asarray(blocks(prior)))).reshape(-1, 2),
                (
                    np.asarray(field.mean(jnp.asarray(x[some]))),
                    own[:, :, None] * np.eye(2),
                ),
            )
        }
        for name, (how, rounds) in WAYS.items():
            belief, m, S, _ = recipe(prior, read.speed, noise, how, rounds)
            found[name] = (
                np.asarray(m).reshape(-1, 2),
                np.sqrt(np.einsum("nii->ni", np.asarray(S))).reshape(-1, 2),
                elsewhere(field, belief, x[some]),
            )
        for name, (m, s, there) in found.items():
            row["ways"][name] = dict(
                gap=np.sqrt(((m - mean) ** 2).mean(0)).round(3).tolist(),
                sd=np.exp(np.log(s / sd).mean(0)).round(3).tolist(),
                **compare(*there, wind[some], spread),
            )
        rows.append(row)
        print(json.dumps(row), flush=True)
        if k == 1:
            # one draw out of four at two places, for the figure: where the exact answer is a ring, and where it is not
            extra = dict(
                draws=draws[:, ::2].astype(np.float32),
                where=read.where.reshape(-1, 3),
                mean=mean,
                sd=sd,
                **{
                    f"{n}_{part}": v
                    for n, f in found.items()
                    for part, v in (("mean", f[0]), ("sd", f[1]))
                },
            )
            extra["round_1_cov"] = np.asarray(
                recipe(prior, read.speed, noise, WAYS["round_1"][0], 1)[2]
            )
            extra["round_10_cov"] = np.asarray(
                recipe(prior, read.speed, noise, WAYS["round_10"][0], 10)[2]
            )
            extra["slope_10_cov"] = np.asarray(
                recipe(prior, read.speed, noise, "slope", 10)[2]
            )
            extra["speed"] = read.speed
    (HERE / "fits/judge.json").write_text(json.dumps(rows, indent=1))
    np.savez_compressed(HERE / "fits/judge.npz", **extra)
