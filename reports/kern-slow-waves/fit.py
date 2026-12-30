"""The numbers of the page on attention. About three minutes on four cores."""

import json
import time

import numpy as np
from waves import (
    HERE,
    WEEKS,
    asks,
    attend,
    guess,
    lagged,
    learn,
    low_rank,
    maps,
    nearest_only,
    pairs,
    random_waves,
    regress,
    start,
)

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


WIDTHS = CONFIG["widths"]
SOME = CONFIG["some"]  # places whose future we learn from
RANKS = CONFIG["ranks"]


def scaled(F, B):
    """The factor that makes a guess fit best to the years that we learn from."""
    return float((F * B).sum() / (F * F).sum())


if __name__ == "__main__":
    began = time.perf_counter()
    D = maps()
    at, ((A, B), (C, E)) = D["at"], pairs(D["Z"])
    print(at.shape, A.shape, C.shape)
    said = dict(
        places=len(at),
        learn=len(A),
        test=len(C),
        spread=rms(E),
        same=rms(C - E),
        shrunk=rms(scaled(A, B) * C - E),
        average={},
        heads={},
    )
    fits = {}
    for h in WIDTHS:
        P = attend(*start([h])[0][0], at, at)
        a = scaled(A @ P.T, B)
        said["average"][h] = dict(
            factor=a, learn=rms(a * A @ P.T - B), test=rms(a * C @ P.T - E)
        )
    said["width"] = best = min(WIDTHS, key=lambda h: said["average"][h]["learn"])
    new = np.random.default_rng(CONFIG["seed"]).permutation(len(at))[:SOME]
    for name, widths, bend in (
        ("line", [1.0], False),
        ("one", [1.0], True),
        ("two", [1.0, 2.0], True),
    ):
        t = time.perf_counter()
        fits[name], steps = learn(widths, at[new], at, A, B[:, new], bend, 100)
        F = guess(fits[name], at, at, C, bend)
        heads, mix = fits[name]
        said["heads"][name] = dict(
            test=rms(F - E),
            learn=rms(guess(fits[name], at, at, A, bend) - B),
            steps=steps,
            seconds=time.perf_counter() - t,
            mix=mix.tolist(),
            Wq=[h[0].tolist() for h in heads],
            Wk=[h[1].tolist() for h in heads],
        )
        print(
            name,
            {k: v for k, v in said["heads"][name].items() if k not in ("Wq", "Wk")},
            flush=True,
        )
    t = time.perf_counter()
    R = regress(D, A, B, C)
    said["regress"] = dict(test=rms(R - E), seconds=time.perf_counter() - t)
    # where the head looks, at each latitude, in the middle of the map
    (Wq, Wk), a = fits["one"][0][0], fits["one"][1][0]
    north = np.unique(at[:, 1])
    q = np.c_[np.zeros(len(north)), north]
    P = attend(Wq, Wk, q, at)
    middle = P @ at
    said["look"] = dict(
        north=(north + 22).tolist(),
        east=(middle - q)[:, 0].tolist(),
        up=(middle - q)[:, 1].tolist(),
        width=np.sqrt(P @ at**2 - middle**2).mean(0).tolist(),
        lagged=lagged(D, A, B).tolist(),
    )
    # who listens to whom: a place at 140 W, and the one that it listens to most
    i = np.argmin(((at - [12.0, -8.0]) ** 2).sum(1))
    row = attend(Wq, Wk, at[[i]], at)[0]
    j = row.argmax()
    said["pair"] = dict(
        a=at[i].tolist(),
        b=at[j].tolist(),
        listens=float(row[j]),
        back=float(attend(Wq, Wk, at[[j]], at)[0][i]),
        half=int((np.cumsum(np.sort(row)[::-1]) < 0.99).sum() + 1),
    )
    # each latitude on its own
    rows = np.digitize(at[:, 1], [-7, 0, 7])
    F, G = (
        a * C @ attend(Wq, Wk, at, at).T,
        said["average"][best]["factor"] * C @ attend(*start([best])[0][0], at, at).T,
    )
    said["bands"] = [
        dict(
            spread=rms(E[:, rows == r]),
            average=rms((G - E)[:, rows == r]),
            one=rms((F - E)[:, rows == r]),
            regress=rms((R - E)[:, rows == r]),
        )
        for r in range(4)
    ]
    # cheaper versions of the same matrix
    P, rng = attend(Wq, Wk, at, at), np.random.default_rng(CONFIG["seed_main"])
    exact = C @ P.T
    said["cheap"] = dict(exact=rms(a * exact - E), window={}, rank={}, waves={})
    for m in RANKS:
        said["cheap"]["window"][m] = rms(a * C @ nearest_only(P, m).T - E)
    for r, (U, V) in low_rank(P, RANKS, rng).items():
        said["cheap"]["rank"][r] = rms(a * (C @ V.T) @ U.T - E)
    for r in (*RANKS, 3000, 10000):
        U, V = random_waves(asks(at) @ Wq, at @ Wk, r, rng)
        total = U @ V.sum(0)
        said["cheap"]["waves"][r] = min(
            rms(a * ((C @ V) @ U.T) / np.maximum(total, 0.5 * np.median(total)) - E),
            99.0,
        )
    said["weeks"], said["seconds"] = WEEKS, time.perf_counter() - began
    (HERE / "fits/waves.json").write_text(json.dumps(said) + "\n")
    print({k: v for k, v in said.items() if k not in ("heads", "look")})
    print({k: np.round(v, 1).tolist() for k, v in said["look"].items()})
