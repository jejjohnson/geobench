"""Tutorial 34.1: the network reads every tile of the year. For a tile that it calls a
plume we keep the loudest spot, and count tiles with the same spot once."""

import numpy as np
from eye import ask, eyes, heights, look, loudness
from orbits import HERE, months, tiles, year

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def spots(gas):
    """The row and column of the loudest spot in the inner part of each tile."""
    x = heights(gas)
    rim = CONFIG["rim"]
    x[:, :rim], x[:, -rim:], x[:, :, :rim], x[:, :, -rim:] = [-np.inf] * 4
    at = np.stack(np.unravel_index(x.reshape(len(x), -1).argmax(1), x.shape[1:]), 1)
    return at, x.reshape(len(x), -1).max(1)


def once(at, score):
    """The best tile of each group whose spots are the same place: from the best down,
    a tile is dropped if its spot is near one that is kept."""
    kept = []
    for k in np.argsort(-score):
        if all(np.abs(at[k] - at[j]).max() > CONFIG["same"] for j in kept):
            kept.append(k)
    return np.array(kept, int)


if __name__ == "__main__":
    nets, every, finds = eyes(), [], []
    for month in months():
        orbits = [o for o in year(month) if len(o["tile"])]
        cut = [tiles(o["gas"], o["tile"].astype(int)) for o in orbits]
        gas = np.concatenate(cut)
        said = np.mean([ask(n, look(gas)) for n in nets], 0)
        loud, begin = loudness(gas), 0
        for o, c in zip(orbits, cut, strict=True):
            part = slice(begin, begin + len(c))
            begin += len(c)
            s, here = said[part], dict(orbit=np.full(len(c), o["orbit"]))
            here |= dict(
                tile=o["tile"],
                north=o["north"],
                east=o["east"],
                score=s,
                loud=loud[part],
            )
            every.append(here)
            hot = np.flatnonzero(s > 0)
            if not len(hot):
                continue
            at, height = spots(c[hot])
            fine = np.isfinite(height)
            hot, at = hot[fine], at[fine] + o["tile"][hot[fine]]
            k = once(at, s[hot])
            finds.append(
                {n: here[n][hot[k]] for n in here}
                | dict(spot=at[k], ppb=height[fine][k])
            )
        print(
            month,
            len(gas),
            int((said > 0).sum()),
            sum(len(f["score"]) for f in finds),
            flush=True,
        )
    join = lambda parts: {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    short = lambda d: {
        k: v.astype("f4") if v.dtype.kind == "f" else v for k, v in d.items()
    }
    np.savez_compressed(HERE / "fits/tiles.npz", **short(join(every)))
    np.savez_compressed(HERE / "fits/finds.npz", **short(join(finds)))
