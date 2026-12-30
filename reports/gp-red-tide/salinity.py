"""The salinity of the same bottles, with Gaussian and with Student-t noise.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:salinity

On 28 August two places at Sarasota read 8.0 and 13.2, where the week before they had 31.2 and 32.5. The same bottle of
the first one has a temperature of 38.2 °C, which the archive flags. The salinities carry the flag "good".
"""

import json

import jax.numpy as jnp
import numpy as np
from hide import folds, pieces
from model import (
    GUESS,
    HERE,
    LIKELIHOODS,
    NODES,
    WEIGHTS,
    climb,
    gaussian,
    mode,
    named,
    predict,
    read,
    student,
)
from scipy.stats import t as student_t
from scipy.stats import norm
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LIKELIHOODS |= dict(gaussian=gaussian, student=student)
GUESS |= {
    name: np.array([33.0, *np.log([5.0, 30.0, 10.0, 20.0, 1.0])])
    for name in ("gaussian", "student")
}
ODD = CONFIG["odd"]  # day and salinity of the two


def density(name, p, mean, var, y):
    """log p(y) of new readings, noise included."""
    f = mean[:, None] + np.sqrt(np.maximum(var, 0))[:, None] * NODES
    noise = (
        norm(scale=np.exp(p[5]))
        if name == "gaussian"
        else student_t(4, scale=np.exp(p[5]))
    )
    return np.log((noise.pdf(y[:, None] - f) * WEIGHTS).sum(1))


if __name__ == "__main__":
    b = read()
    have = np.isfinite(b.salinity)
    x, y = b.where[have], b.salinity[have]
    odd = np.array(
        [
            any(day == d and v == s for d, s in ODD)
            for day, v in zip(x[:, 2], y, strict=True)
        ]
    )
    spot = x[odd][y[odd] == 8.0]
    days = np.arange(1.0, 32.0)
    line = np.column_stack([np.repeat(spot[:, :2], len(days), 0), days])
    fold, piece = folds(b.where)[have], pieces(b.where)[have]
    said, curves, points = {}, {}, {}
    for name in ("gaussian", "student"):
        # the evidence with Student-t noise has several peaks, so we start from three means
        p, value, f = max(
            (
                climb(name, x, y, start=np.r_[mean, GUESS[name][1:]])
                for mean in (27.0, 30.0, 33.0)
            ),
            key=lambda fit: fit[1],
        )
        ask = lambda new, f=f, p=p, keep=slice(None), name=name: tuple(
            np.asarray(v)
            for v in predict(
                LIKELIHOODS[name],
                jnp.asarray(p),
                jnp.asarray(x[keep]),
                jnp.asarray(y[keep]),
                f,
                jnp.asarray(new),
            )
        )
        mean, var = ask(line)
        curves[name] = dict(
            mean=mean.round(3).tolist(), sd=np.sqrt(var).round(3).tolist()
        )
        points[name] = ask(x)[0].round(2).tolist()
        # the same settings without the two
        clean, _ = mode(
            LIKELIHOODS[name],
            jnp.asarray(p),
            jnp.asarray(x[~odd]),
            jnp.asarray(y[~odd]),
        )
        there, sure = ask(line, f=clean, keep=~odd)
        curves[f"{name}_clean"] = dict(
            mean=there.round(3).tolist(), sd=np.sqrt(sure).round(3).tolist()
        )
        nats, miss = np.zeros(len(y)), np.zeros(len(y))
        for k in range(10):
            out = fold == k
            q, _, g = climb(name, x[~out], y[~out], start=p, steps=20)
            m, v = (
                np.asarray(a)
                for a in predict(
                    LIKELIHOODS[name],
                    jnp.asarray(q),
                    jnp.asarray(x[~out]),
                    jnp.asarray(y[~out]),
                    g,
                    jnp.asarray(x[out]),
                )
            )
            nats[out], miss[out] = density(name, q, m, v, y[out]), y[out] - m
        said[name] = dict(
            evidence=value,
            **named(p),
            nats=float(nats.mean()),
            rmse=float(np.sqrt((miss**2).mean())),
            typical=float(np.median(abs(miss))),
        )
        said[name]["_nats"] = nats
        print(name, {k: v for k, v in said[name].items() if k != "_nats"})
    gain = said["student"].pop("_nats") - said["gaussian"].pop("_nats")
    better = dict(
        mean=float(gain.mean()),
        error=float(np.sqrt((np.bincount(piece, gain) ** 2).sum()) / len(gain)),
    )
    far = {name: (y - np.array(points[name])) / said[name]["extra"] for name in said}
    outside = [
        dict(
            day=int(x[i, 2]),
            along=round(float(x[i, 0]), 1),
            away=round(float(x[i, 1]), 1),
            read=float(y[i]),
            map=points["student"][i],
            bars=round(float(far["student"][i]), 1),
        )
        for i in np.argsort(-abs(far["student"]))[:12]
    ]
    print(better, outside)
    print({k: (v["mean"][20:29], v["sd"][20:29]) for k, v in curves.items()})
    near = (abs(x[:, :2] - spot[:, :2]) < 4).all(1)
    json.dump(
        dict(
            readings=len(y),
            fits=said,
            better=better,
            days=days.tolist(),
            curves=curves,
            outside=outside,
            near=np.column_stack([x[near, 2], y[near], odd[near]]).tolist(),
        ),
        open(HERE / "fits/salinity.json", "w"),
        indent=1,
    )
