"""Tutorial 34.1: plumes of our own in real tiles of 2021, and what the network and the
rule without one say about them."""

import numpy as np
from eye import ask, eyes, look, loudness
from orbits import CONFIG as ORBITS, HERE, months, tiles, year

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.puff_plume import puff_plume_column


CONFIG = read_settings(__file__)
TILE = ORBITS["tile"]


def quiet(rng):
    """Tiles of the year, drawn from all that have no published plume near."""
    c, out = CONFIG, []
    for month in months():
        found = []
        for o in year(month):
            at = o["tile"].astype(int)
            far = [
                (np.abs(p[1:] - at - TILE["side"] // 2) >= c["clear"]).any(1)
                for p in o["known"]
            ]
            at = at[np.all(far, 0)] if far else at
            at = at[rng.random(len(at)) < c["share"]]
            if len(at):
                found.append(tiles(o["gas"], at))
        found = np.concatenate(found)
        out.append(
            found[rng.choice(len(found), c["tiles"] // len(months()), replace=False)]
        )
    return np.concatenate(out)


def plume(rng, wind, side):
    """ppb that 1 t/h makes, with the source at a random pixel near the middle, and that
    pixel."""
    half = side
    gas = puff_plume_column(
        rng, 1000 / 3600, wind, CONFIG["pixel"], 2 * half, CONFIG["puffs"]
    )
    r, k = half - rng.integers(side // 4, side - side // 4, 2)
    return gas[r : r + side, k : k + side] / CONFIG["ppb"], (half - r, half - k)


def readings(ground, at):
    """The share of readings in the square of `near` pixels around each source."""
    half = CONFIG["near"] // 2
    seen = np.isfinite(ground)
    cut = lambda s, r, k: s[
        max(r - half, 0) : r + half, max(k - half, 0) : k + half
    ].mean()
    return np.array([cut(s, *a) for s, a in zip(seen, at, strict=True)])


if __name__ == "__main__":
    c, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    nets, ground = eyes(), quiet(rng)
    side = ground.shape[1]
    rate = np.exp(rng.uniform(*np.log(c["rates"]), len(ground)))
    wind = np.exp(rng.uniform(*np.log(c["winds"]), len(ground)))
    one, at = (
        np.stack(a) for a in zip(*(plume(rng, u, side) for u in wind), strict=True)
    )
    full = ground + rate[:, None, None] * one
    said, before = (np.mean([ask(n, look(g)) for n in nets], 0) for g in (full, ground))
    np.savez_compressed(
        HERE / "fits/planted.npz",
        rate=rate,
        wind=wind,
        score=said.astype("f4"),
        before=before.astype("f4"),
        loud=loudness(full).astype("f4"),
        loud_before=loudness(ground).astype("f4"),
        valid=np.isfinite(ground).mean((1, 2)),
        near=readings(ground, at),
        example=full[: c["shown"]].astype("f4"),
        noise=np.nanmedian(
            np.abs(ground - np.nanmedian(ground, (1, 2), keepdims=True)), (1, 2)
        )
        * 1.4826,
    )
    print(len(rate), (said > 0).mean())
