"""A flux for every box and month: the long way, with one run forwards and one backwards
in each round of conjugate gradients. Writes `fits/window_<cases>.npz`. Run as

    uv run python run_window.py <case> [<case> ...]

with cases among `all` (satellite and flasks), `satellite`, `flasks` and `known` (the
readings of a world that we know). Cases in one call are carried together.
"""

import sys
import time

import numpy as np
from beliefs import CONFIG as BELIEFS, in_space, in_time, sizes
from inverse import ends, responses
from trust import real  # the variances of 33.1
from truth import known_world
from window import CONFIG, Year
from world import HERE, ROWS


KINDS = ("rest", "wetlands")


class Beliefs:
    """The square root of the prior covariance, for whitened numbers `v`: two kinds of
    sources, then the first air and the offsets."""

    def __init__(self):
        root = np.linalg.cholesky
        self.space = [root(in_space(k) + 1e-9 * np.eye(3312)) for k in KINDS]
        self.time = [root(in_time(k)) for k in KINDS]
        self.size = [sizes(k) for k in KINDS]
        self.cells = 2 * 12 * 3312

    def flux(self, v):
        """(case, unknown) to Tg a month, by kind   (case, kind, 12, 46, 72)."""
        w = v[:, : self.cells].reshape(-1, 2, 12, 3312)
        out = [
            np.einsum("mn,cnb->cmb", t, w[:, k]) @ s.T * z
            for k, (s, t, z) in enumerate(
                zip(self.space, self.time, self.size, strict=True)
            )
        ]
        return np.stack(out, 1).reshape(-1, 2, 12, 46, 72)

    def back(self, g):
        """The transpose, for slopes with the whole flux   (case, 12, 46, 72)."""
        g = g.reshape(-1, 12, 3312)
        out = [
            np.einsum("nm,cnb->cmb", t, (g * z) @ s)
            for s, t, z in zip(self.space, self.time, self.size, strict=True)
        ]
        return np.stack(out, 1).reshape(len(g), -1)


def main(cases):
    year, root, runs = Year(), Beliefs(), responses()
    p = real(runs)  # the measurements less the maps, with their variances
    near = np.abs(ROWS[(year.keys % 3312) // 72]) <= BELIEFS["within"]
    kept = np.isin(
        np.load(HERE / "fits/eyes.npz")["flask_site"], p.site[~p.sat]
    )  # the stations that stay in
    size = len(root_diag(p))
    some = p.h[:, -size:] * root_diag(p)  # first air and offsets, whitened
    y = np.stack([known_world(runs, p)["y"] if c == "known" else p.y for c in cases])
    alone = real(runs, eye="sat").r[0]  # the satellite's, with no flasks in it
    trust = np.stack(
        [
            (p.sat if c == "satellite" else ~p.sat if c == "flasks" else True)
            / (alone if c == "satellite" else p.r)
            * np.ones(len(p.y))
            for c in cases
        ]
    )

    def there(v):
        sat, ground = year.there(root.flux(v).sum(1))
        return (
            np.concatenate([sat[:, near], ground[:, kept]], 1)
            + v[:, root.cells :] @ some.T
        )

    def back(w):
        sat = np.zeros((len(w), len(near)))
        sat[:, near] = w[:, p.sat]
        ground = np.zeros((len(w), len(kept)))
        ground[:, kept] = w[:, ~p.sat]
        g = year.back(sat, ground)
        return np.concatenate([root.back(g), w @ some], 1)

    dot = lambda a, b: (a * b).sum(1, keepdims=True)
    v = np.zeros((len(cases), root.cells + size))
    left, began = back(trust * y), time.time()
    way, old = left.copy(), dot(left, left)
    seen, costs, path = np.zeros_like(y), [], []
    for n in range(CONFIG["rounds"] + 1):
        cost = (trust * (y - seen) ** 2).sum(1), (v**2).sum(1)
        costs.append(np.stack(cost))
        path.append(root.flux(v).astype(np.float32).sum(2))
        slope = np.sqrt(dot(left, left)[:, 0])
        print(
            n,
            np.round(np.stack(cost).sum(0)),
            slope.round(2),
            round(time.time() - began),
            flush=True,
        )
        np.savez_compressed(
            HERE / f"fits/window_{'_'.join(cases)}.npz",
            cases=cases,
            flux=root.flux(v).astype(np.float32),
            some=v[:, root.cells :] * root_diag(p),
            seen=seen,
            costs=np.array(costs),
            path=np.array(path),
            slope=slope,
        )
        if n == CONFIG["rounds"]:
            break
        ahead = there(way)
        bend = way + back(trust * ahead)
        step = old / dot(way, bend)
        v, seen, left = v + step * way, seen + step * ahead, left - step * bend
        new = dot(left, left)
        way, old = left + new / old * way, new


def root_diag(p):
    """One sigma of the first air and of the offsets."""
    return np.sqrt(np.diag(p.b)[ends(p)[0].stop :])


if __name__ == "__main__":
    main(sys.argv[1:])
