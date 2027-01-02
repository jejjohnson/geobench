"""The numbers of tutorial 34.1, second half: what the network finds in a year, how many
of the published plumes are among it, and from which leak on it sees our own."""

import numpy as np
from orbits import CONFIG as ORBITS, HERE, months, save
from sky import WIDE, looks, square_of

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def known():
    """Every published plume that lies in our picture of its orbit: the orbit, the row
    and the column."""
    rows = []
    for month in months():
        d = np.load(HERE / f"data/year/{month}.npz")
        orbit = np.repeat(d["orbit"], np.diff(np.append(0, d["known_ends"])))
        rows.append(np.column_stack([orbit, d["known"]]))
    return np.concatenate(rows)


def caught(plumes, orbit, spot, near):
    """Which plumes have a spot within `near` pixels, in the same orbit."""
    out = np.zeros(len(plumes), bool)
    order = np.argsort(orbit, kind="stable")
    begin, end = (
        np.searchsorted(orbit[order], plumes[:, 0], k) for k in ("left", "right")
    )
    for k, (a, b) in enumerate(zip(begin, end, strict=True)):
        far = np.abs(spot[order[a:b]].astype(int) - plumes[k, 2:]).max(1, initial=-1)
        out[k] = ((far >= 0) & (far <= near)).any()
    return out


if __name__ == "__main__":
    c = CONFIG
    t, f, p = (np.load(HERE / f"fits/{k}.npz") for k in ("tiles", "finds", "planted"))
    flagged = t["score"] > 0
    plumes = known()
    ours = caught(plumes, f["orbit"], f["spot"], c["near"])
    # the loudness rule gets as many tiles, and a tile must hold the plume
    middle = t["tile"].astype(int) + ORBITS["tile"]["side"] // 2
    near = lambda pick: caught(plumes, t["orbit"][pick], middle[pick], c["inner"])
    loud = np.argsort(-t["loud"])[: flagged.sum()]
    line = np.sort(t["loud"])[-flagged.sum()]
    bands, steps = (
        np.digitize(p["wind"], c["winds"]),
        np.digitize(p["rate"], c["rates"]),
    )
    chance = {}
    for name, now, before in (
        ("eye", p["score"] > 0, p["before"] > 0),
        ("loud", p["loud"] > line, p["loud_before"] > line),
    ):
        # tiles that a rule calls a plume before we put one there don't count
        part = [
            [
                now[(bands == b) & (steps == s) & ~before]
                for s in range(1, len(c["rates"]))
            ]
            for b in range(len(c["winds"]) + 1)
        ]
        chance[name] = dict(
            share=[[q.mean() for q in row] for row in part],
            every=[
                np.concatenate([row[s] for row in part]).mean()
                for s in range(len(part[0]))
            ],
            count=[[len(q) for q in row] for row in part],
            false=before.mean(),
        )
    seen, square = looks(), square_of(f["north"], f["east"])
    out = dict(
        year=dict(
            tiles=len(t["score"]),
            flagged=int(flagged.sum()),
            finds=len(f["score"]),
            published=len(plumes),
        ),
        found=dict(finds=ours.mean(), eye=near(flagged).mean(), loud=near(loud).mean()),
        chance=chance,
        sky=dict(
            middle=np.median(seen[seen > 0]),
            squares=int((seen > 0).sum()),
            few=float((seen[seen > 0] < c["few"]).mean()),
        ),
    )
    save("scan", out)
    np.savez_compressed(
        HERE / "fits/sky.npz",
        looks=seen.astype("i2"),
        finds=np.bincount(square, minlength=180 * WIDE).reshape(180, WIDE).astype("i4"),
    )
    print({k: v for k, v in out.items() if k != "chance"})
    for k, v in chance.items():
        print(k, np.round(v["every"], 2), round(v["false"], 4))
        print(np.round(v["share"], 2))
