"""The settings of the GP, from the summers of 1986 to 2010. Writes `fits/settings.json`, and `fits/sea.npz` with the cells and the months."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from reef import HERE, covariance, load
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    sea = load()
    cells = np.random.default_rng(CONFIG["seed"]).choice(
        len(sea["x"]), CONFIG["cells"], replace=False
    )
    out, names = {}, list(CONFIG["start"])
    for name, among in {"sea": cells, "reef": np.nonzero(sea["reef"])[0]}.items():
        x, maps = (
            jnp.asarray(sea["x"][among]),
            jnp.asarray(sea["warmer"][sea["learned"]][:, among]),
        )

        def loss(v, smoothness, x=x, maps=maps):
            s = dict(zip(names, jnp.exp(v), strict=True))
            L = jnp.linalg.cholesky(
                covariance(s, x, smoothness=smoothness)
                + s["ripple"] ** 2 * jnp.eye(len(x))
            )
            z = jax.scipy.linalg.solve_triangular(L, maps.T, lower=True)
            return (
                0.5 * (z**2).sum()
                + len(maps) * jnp.log(jnp.diag(L)).sum()
                + 0.5 * maps.size * jnp.log(2 * jnp.pi)
            )

        rows = []
        for smoothness in CONFIG["smoothnesses"]:
            slope = jax.jit(jax.value_and_grad(lambda v, s=smoothness: loss(v, s)))  # noqa: B023
            best = minimize(
                lambda v: [np.asarray(a, float) for a in slope(v)],
                np.log(list(CONFIG["start"].values())),
                jac=True,
                method="L-BFGS-B",
            )
            rows.append(
                dict(
                    smoothness=smoothness,
                    evidence=-float(best.fun),
                    **dict(zip(names, np.exp(best.x).tolist(), strict=True)),
                )
            )
            print(name, rows[-1])
        out[name] = rows
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(out))
    np.savez_compressed(
        HERE / "fits/sea.npz",
        at=sea["at"],
        reef=sea["reef"],
        month=sea["month"],
        warmer=sea["warmer"].astype(np.float32),
    )
