"""Winds and heights at stations that were hidden, on the maps that were not used for the settings."""

import json

import jax.numpy as jnp
import numpy as np
from balloons import HERE, maps
from fits import half
from model import HEIGHTS, WINDS, covariance, predict, push_of, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def saved(kind):
    """The settings as the model takes them."""
    raw = json.loads((HERE / "fits/settings.json").read_text())[kind]["settings"]
    return {k: jnp.asarray(v) if k == "mixing" else jnp.log(v) for k, v in raw.items()}


def summary(parts, vector):
    """Typical error (of the whole vector for winds), log density of a reading, and the share of 90 % ranges that hold."""
    off, var = (np.concatenate(p) for p in zip(*parts, strict=True))
    nats = -0.5 * off**2 / var - 0.5 * np.log(2 * np.pi * var)
    return dict(
        rmse=float(np.sqrt((off**2).mean() * (2 if vector else 1))),
        nats=float(nats.mean()),
        inside=float((np.abs(off) < 1.6449 * np.sqrt(var)).mean()),
    )


if __name__ == "__main__":
    test = half(maps(), 1)
    N = len(test["x"])
    rng = np.random.default_rng(CONFIG["seed"])
    fold, order = rng.permutation(N) % CONFIG["folds"], rng.permutation(N)
    few, tied, stations = {}, {}, []
    for kind in (*WINDS, *HEIGHTS):
        K, noise = (
            np.asarray(a)
            for a in covariance(
                kind, saved(kind), jnp.asarray(test["x"]), push_of(test)
            )
        )
        Y = readings(kind, test)
        heights = 0 if kind in WINDS else N
        is_wind = np.arange(len(K)) >= heights
        station = np.r_[np.arange(heights), np.repeat(np.arange(N), 2)]
        cases = {}

        def ask(name, vector, y, given, asked):
            mean, var = predict(K, noise, y, given, asked)
            cases.setdefault((name, vector), []).append((y[asked] - mean, var))

        for y in Y:
            there = np.isfinite(y)
            for q in range(CONFIG["folds"]):
                hidden = fold[station] == q
                elsewhere, wind, height = (
                    there & ~hidden,
                    there & hidden & is_wind,
                    there & hidden & ~is_wind,
                )
                left = [
                    s
                    for s in order
                    if fold[s] != q and np.isfinite(y[station == s]).all()
                ]
                stations.append(len(left))
                for count in (*CONFIG["counts"], N):
                    ask(
                        count, True, y, elsewhere & np.isin(station, left[:count]), wind
                    )
                if kind in HEIGHTS:
                    ask("wind from heights", True, y, elsewhere & ~is_wind, wind)
                    ask("wind from winds", True, y, elsewhere & is_wind, wind)
                    ask(
                        "wind from both and its height",
                        True,
                        y,
                        elsewhere | height,
                        wind,
                    )
                    ask("height from heights", False, y, elsewhere & ~is_wind, height)
                    ask("height from both", False, y, elsewhere, height)
                    ask(
                        "height from both and its wind",
                        False,
                        y,
                        elsewhere | wind,
                        height,
                    )
            if (
                kind in HEIGHTS
            ):  # all winds, and the height of the station in the middle
                middle = min(
                    (s for s in range(N) if np.isfinite(y[s])),
                    key=lambda s: (test["x"][s] ** 2).sum(),
                )
                one = there & (is_wind | (station == middle))
                ask("heights from winds and one height", False, y, one, there & ~one)
        few[kind] = {
            ("all" if c == N else c): summary(cases[c, True], True)
            for c in (*CONFIG["counts"], N)
        }
        if kind in HEIGHTS:
            tied[kind] = {
                name: summary(parts, vector)
                for (name, vector), parts in cases.items()
                if isinstance(name, str)
            }
        print(
            kind,
            {c: [round(v, 2) for v in r.values()] for c, r in few[kind].items()},
            *(
                f"\n   {n}: {[round(v, 2) for v in r.values()]}"
                for n, r in tied.get(kind, {}).items()
            ),
            flush=True,
        )
    speed = float(np.sqrt(np.nanmean((test["wind"] ** 2).sum(-1))))
    (HERE / "fits/scores.json").write_text(
        json.dumps(
            dict(
                few=few,
                tied=tied,
                maps=len(test["day"]),
                stations=float(np.mean(stations)),
                speed=speed,
            )
        )
    )
