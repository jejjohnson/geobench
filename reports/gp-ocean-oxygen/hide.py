"""The bottles of every tenth cruise, predicted from the other cruises. About 8 minutes.

    python reports/gp-ocean-oxygen/hide.py

The settings were fitted without these cruises. Writes `fits/hidden.json`.
"""

import json
import time

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import lineax as lx
import model
import numpy as np
from explain import in_km

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


BOX, LAYER = CONFIG["box"], CONFIG["layer"]  # °, m
BANDS = CONFIG["bands"]  # m
DRAWS = CONFIG[
    "draws"
]  # of the ocean at the bottles, for the error bar of the last row


def boxes(seen, y, new):
    """The mean of the readings in the same box, or zero (the mean profile) where there is none."""

    def cell(b):
        return (
            (b.lon // BOX).astype(int) * 10_000
            + ((b.lat + 90) // BOX).astype(int) * 100
            + (b.depth // LAYER).astype(int)
        )

    names, index = np.unique(cell(seen), return_inverse=True)
    means = np.bincount(index, y) / np.bincount(index)
    at = np.searchsorted(names, cell(new)).clip(0, len(names) - 1)
    found = names[at] == cell(new)
    return np.where(found, means[at], 0.0), found


def ocean(theta, x, y, there, count):
    """Neighbours of the ocean instead of the readings, for the mean and the variance at each place.

    K̃ = (I − B)⁻¹ D (I − B)⁻ᵀ is the simpler covariance of the ocean at the bottles, and we need K̃ (K̃ + noise² I)⁻¹ y.
    There is no factor for the sum, so conjugate gradients solve it. The bottles hang so close together that they need
    thousands of steps; the neighbours of the readings are the preconditioner, and then it is a few. The error bar comes
    from `DRAWS` posterior draws, each from a draw of the prior and one more solve.
    """
    k, noise = model.kernel(theta), theta["noise"]
    order = model.spread_out(theta, x)
    ordered, y = jnp.asarray(x[order]), jnp.asarray(y[order])

    near = gl.vecchia_neighbors(k, ordered, num_neighbors=count)
    weights, left = gl.vecchia_factors(k, ordered, near)
    noisy, noisy_left = gl.vecchia_factors(k, ordered, near, nugget=noise**2)

    def colour(z):
        """D^½ then (I − B)⁻¹: z ~ N(0, I) → f ~ N(0, K̃)."""
        return gl.vecchia_unwhiten(weights, left, near, z)

    def colour_t(v):
        """(I − B)⁻ᵀ then D^½, from the last reading to the first. JAX's own transpose copies all N numbers per reading."""

        def pass_on(v, row):
            i, beside, share = row
            return v.at[beside].add(share * v[i]), None

        v, _ = jax.lax.scan(
            pass_on, v, (jnp.arange(len(v)), near, weights), reverse=True
        )
        return jnp.sqrt(left) * v

    def whiten(f):
        return gl.vecchia_whiten(noisy, noisy_left, near, f)

    whiten_t = jax.linear_transpose(whiten, y)
    shape = jax.eval_shape(lambda: y)
    system = lx.FunctionLinearOperator(
        lambda v: colour(colour_t(v)) + noise**2 * v,
        shape,
        lx.positive_semidefinite_tag,
    )
    about = lx.FunctionLinearOperator(
        lambda v: whiten_t(whiten(v))[0], shape, lx.positive_semidefinite_tag
    )

    @jax.jit
    def smooth(y):
        """K̃ (K̃ + noise² I)⁻¹ y, and the steps it took."""
        # lineax holds rtol against every single entry, also one near zero, so the tolerance is absolute
        cg = lx.CG(rtol=0.0, atol=1e-3 * jnp.sqrt(jnp.mean(y**2)), max_steps=500)
        solution = lx.linear_solve(system, y, cg, options=dict(preconditioner=about))
        return colour(colour_t(solution.value)), solution.stats["num_steps"]

    f, steps = smooth(y)
    print("steps", int(steps), flush=True)
    beside = gl.vecchia_neighbors(k, ordered, num_neighbors=count, new_inputs=there)
    a, v = gl.vecchia_factors(k, ordered, beside, new_inputs=there)
    predict = jax.vmap(jnp.dot, (0, 0))

    def miss(key):
        """A draw of the prior minus what its own noisy readings make of it, at the new places."""
        one, two = jax.random.normal(key, (2, len(y)))
        prior = colour(one)
        return predict(a, (prior - smooth(prior + noise * two)[0])[beside])

    misses = jax.lax.map(
        miss, jax.random.split(jax.random.key(CONFIG["seed"]), DRAWS), batch_size=20
    )
    spread = jnp.mean(misses**2, 0)
    return np.asarray(predict(a, f[beside])), np.asarray(v + spread)


if __name__ == "__main__":
    fitted = json.loads((model.HERE / "fits/settings.json").read_text())
    theta, bottles = fitted["settings"], model.load()
    gone = model.hidden(bottles)
    seen, new = bottles.where(~gone), bottles.where(gone)
    y, truth = (
        b.oxygen - np.interp(b.depth, model.LEVELS, fitted["profile"])
        for b in (seen, new)
    )
    x, there = jnp.asarray(seen.x), jnp.asarray(new.x)
    results = {"profile": (np.zeros(len(truth)), None)}
    means, found = boxes(seen, y, new)
    results["boxes"] = (means, None)
    for count in (10, 30, 100):
        results[f"readings_{count}"] = model.predict(
            theta, x, jnp.asarray(y), there, count, chunk=256
        )
    km = gl.vecchia_neighbors(in_km, x, num_neighbors=30, new_inputs=there)
    results["km_30"] = model.predict(theta, x, jnp.asarray(y), there, near=km)
    begin = time.perf_counter()
    results["ocean_30"] = ocean(theta, seen.x, y, there, 30)
    print("ocean", round(time.perf_counter() - begin), "s")
    cruises = np.unique(new.cruise)
    out = dict(
        bottles=len(truth),
        cruises=len(cruises),
        without_box=float(np.mean(~found)),
        rows={},
    )
    for name, (mean, variance) in results.items():
        off = truth - mean
        row = dict(
            error=np.sqrt(np.mean(off**2)),
            by_cruise=[np.sqrt(np.mean(off[new.cruise == c] ** 2)) for c in cruises],
        )
        if variance is not None:
            bar = np.sqrt(variance + theta["noise"] ** 2)
            row |= dict(
                inside=np.mean(np.abs(off) < 2 * bar), bar=np.sqrt(np.mean(bar**2))
            )
            band = np.digitize(new.depth, BANDS) - 1
            row["by_depth"] = [
                dict(
                    top=top,
                    bottles=int(n.sum()),
                    error=np.sqrt(np.mean(off[n] ** 2)),
                    inside=np.mean(np.abs(off[n]) < 2 * bar[n]),
                )
                for top, n in ((top, band == i) for i, top in enumerate(BANDS[:-1]))
            ]
        out["rows"][name] = row
        print(
            name,
            {
                key: np.round(value, 3)
                for key, value in row.items()
                if not key.startswith("by_")
            },
            flush=True,
        )
    (model.HERE / "fits/hidden.json").write_text(json.dumps(out, default=float) + "\n")
