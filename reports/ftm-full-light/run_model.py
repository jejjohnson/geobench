"""Tutorial 9.5: runs of the full model with their slopes, for a copy to learn from and
to be tested on."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from air import HERE
from emulator import CONFIG, HIGH, LOW, NAMES, pixel
from scipy.stats import qmc


if __name__ == "__main__":
    model = pixel()
    runs = CONFIG["runs"]
    points = qmc.Sobol(len(NAMES), seed=runs["seed"]).random(
        2 ** int(np.ceil(np.log2(runs["train"] + runs["test"])))
    )
    x = LOW + (HIGH - LOW) * points[: runs["train"] + runs["test"]]
    outside = LOW + (HIGH - LOW) * np.random.default_rng(runs["seed"]).uniform(
        size=(runs["outside"], len(NAMES))
    )
    for name, (a, b) in CONFIG["outside"].items():
        i = NAMES.index(name)
        outside[:, i] = a + (outside[:, i] - LOW[i]) / (HIGH[i] - LOW[i]) * (b - a)
    x = np.concatenate([x, outside])

    @eqx.filter_jit
    def both(model, x):
        """−ln light and its slopes: one pass of forward derivatives for each of the six
        numbers."""

        def one(x):
            y, push = jax.linearize(model, x)
            return y, jax.vmap(push)(jnp.eye(len(NAMES))).T

        return jax.lax.map(one, x, batch_size=CONFIG["batch"])

    y, slopes = [], []
    for part in np.array_split(x, 1 + len(x) // 100):
        a, b = both(model, jnp.asarray(part))
        y.append(np.asarray(a))
        slopes.append(np.asarray(b))
    (HERE / "fits").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "fits/runs.npz", x=x, y=np.concatenate(y), slopes=np.concatenate(slopes)
    )
