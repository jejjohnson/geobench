"""Tutorial 9.5, the second half: a small network that copies the model, taught by
values alone or by values and slopes, against a quadratic, and where it fails."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from air import HERE, save
from emulator import CENTRES, CONFIG as MODEL, HIGH, LOW, NAMES, scaled, train

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def quadratic(x, y):
    """The least-squares fit of every product of two of the six numbers."""
    i, j = np.triu_indices(len(NAMES) + 1)

    def features(x):
        u = jnp.concatenate([jnp.ones(1), scaled(x)])
        return u[i] * u[j]

    c = np.linalg.lstsq(np.asarray(jax.vmap(features)(jnp.asarray(x))), y, rcond=None)[
        0
    ]
    return lambda x: features(x) @ c


def errors(copy, x, y, slopes):
    """How far a copy is from the model: the light, the slope of the plume, and a plume
    read back with it."""
    values = np.asarray(jax.vmap(copy)(jnp.asarray(x)))
    theirs = np.asarray(jax.vmap(jax.jacfwd(copy))(jnp.asarray(x)))
    light = np.exp(y - values) - 1
    p = NAMES.index("plume")
    slope = theirs[:, :, p] / slopes[:, :, p] - 1
    # every channel weighs the same: the plume that explains what is left, from the
    # slope of the copy
    size = lambda s: np.linalg.norm(s, axis=1)
    whole = size(theirs[:, :, p] - slopes[:, :, p]) / size(slopes[:, :, p])
    read = ((y - values) * theirs[:, :, p]).sum(1) / size(theirs[:, :, p]) ** 2
    q = lambda v: [float(np.quantile(np.abs(v), a)) for a in (0.5, 0.95)]
    each = [
        float(
            np.median(size(theirs[:, :, k] - slopes[:, :, k]) / size(slopes[:, :, k]))
        )
        for k in range(len(NAMES))
    ]
    return dict(
        light=q(light), slope=q(slope), whole=q(whole), read=q(read), slopes=each
    )


if __name__ == "__main__":
    runs = np.load(HERE / "fits/runs.npz")
    n, m = MODEL["runs"]["train"], MODEL["runs"]["test"]
    x, y, slopes = (runs[k] for k in ("x", "y", "slopes"))
    parts = {"test": slice(n, n + m), "outside": slice(n + m, None)}
    options = {k: CONFIG[k] for k in ("width", "depth", "steps", "rate")}
    rows, best = [], None
    for count in CONFIG["sizes"]:
        copies = {"quadratic": [quadratic(x[:count], y[:count])]}
        for name, weight in {
            "values": 0.0,
            "values and slopes": CONFIG["slopes"],
        }.items():
            copies[name] = [
                train(
                    x[:count],
                    y[:count],
                    slopes[:count],
                    weight=weight,
                    seed=s,
                    **options,
                )[0]
                for s in CONFIG["seeds"]
            ]
        for name, several in copies.items():
            found = {
                part: [errors(c, x[at], y[at], slopes[at]) for c in several]
                for part, at in parts.items()
            }
            mean = {
                part: {k: np.mean([f[k] for f in fs], 0).tolist() for k in fs[0]}
                for part, fs in found.items()
            }
            rows.append(dict(runs=count, way=name, **mean))
            print(
                count,
                name,
                {k: np.round(v, 5).tolist() for k, v in mean["test"].items()},
                np.round(mean["outside"]["light"], 4),
                flush=True,
            )
        best = copies
    net = best["values and slopes"][0]
    plain = best["values"][0]
    eqx.tree_serialise_leaves(HERE / "fits/copy.eqx", net)

    weights = lambda c: dict(
        layers=[
            dict(w=np.asarray(l.weight).tolist(), b=np.asarray(l.bias).tolist())
            for l in c.net.layers
        ],
        mean=np.asarray(c.mean).tolist(),
        spread=np.asarray(c.spread).tolist(),
    )
    p = NAMES.index("plume")
    at = parts["test"]
    show = lambda c: np.asarray(jax.vmap(jax.jacfwd(c))(jnp.asarray(x[at])))[:, :, p]
    save(
        "emulator",
        dict(
            names=NAMES,
            low=LOW.tolist(),
            high=HIGH.tolist(),
            centres=CENTRES.tolist(),
            rows=rows,
            weights=dict(slopes=weights(net), values=weights(plain)),
            parameters=int(
                sum(l.size for l in jax.tree.leaves(eqx.filter(net.net, eqx.is_array)))
            ),
            strongest=int(np.abs(slopes[:n, :, p]).mean(0).argmax()),
            truth=slopes[at][:, :, p].tolist(),
            said=dict(slopes=show(net).tolist(), values=show(plain).tolist()),
        ),
    )
