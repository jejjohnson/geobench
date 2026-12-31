"""The scores against dense algebra, the starts against the grid of two periods, and the weights against NUTS.

env PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import json

import jax.numpy as jnp
import numpy as np
from model import (
    HERE,
    PRIOR,
    SEEN,
    log_evidence,
    log_joint,
    log_prior,
    predict,
    swing,
    windows,
)
from scipy.stats import multivariate_normal, norm


if __name__ == "__main__":
    first = json.loads((HERE / "fits/chile.json").read_text())[0]
    top = max(first["tops"], key=lambda q: q["top"])
    p = {k: jnp.log(jnp.array(top[k])) for k in PRIOR}
    y, truth = windows()[0][2:]
    t = 0.1 * jnp.arange(SEEN + 1)
    K = np.asarray(swing(t[:, None] - t, p)) + top["noise"] ** 2 * np.eye(SEEN + 1)
    dense = lambda v: multivariate_normal(
        np.zeros(len(v)), K[: len(v), : len(v)]
    ).logpdf(v)
    assert abs(log_evidence(p, t[:SEEN], jnp.asarray(y)) - dense(y)) < 1e-6
    assert (
        abs(
            log_prior(p)
            - sum(
                norm(np.log(m), s).logpdf(np.log(top[k])).sum()
                for k, (m, s) in PRIOR.items()
            )
        )
        < 1e-9
    )
    assert abs(sum(log_joint(p, t[:SEEN], jnp.asarray(y))) - top["top"]) < 1e-6
    # the forecast of the first hidden reading is a ratio of two evidences
    m, v = predict(p, t[:SEEN], jnp.asarray(y), t[SEEN:])
    assert (
        abs(
            norm(m[0], np.sqrt(v[0])).logpdf(truth[0])
            - dense(np.append(y, truth[0]))
            + dense(y)
        )
        < 1e-6
    )
    # no pair of periods on the grid beats the best start
    land = np.load(HERE / "fits/one.npz")["land"]
    print(
        "best start against the best of the grid, nats:",
        round(top["top"] - float(land.max()), 2),
    )
    assert top["top"] >= land.max()
    # a period and its mirror look the same to a clock that ticks every six minutes
    print("mirror of 17 minutes, seen every 6:", round(1 / (1 / 6 - 1 / 17), 2))
    # every chain of NUTS lives where a heavy top is
    for middle in json.loads((HERE / "fits/one.json").read_text())["nuts"]["middle"]:
        near = min(
            first["tops"],
            key=lambda q: np.abs(np.log(np.array(q["period"]) / middle)).max(),
        )
        print(
            "chain at",
            np.round(middle, 1),
            "top at",
            np.round(near["period"], 1),
            f"with weight {near['weight']:.2f}",
        )
        assert near["weight"] > 0.04
        assert np.abs(np.log(np.array(near["period"]) / middle)).max() < 0.03
    print("all good")
