"""Score the maps at the readings of the hidden satellites. Writes `fits/scores.json`, from `fits/hidden.npz`."""

import numpy as np
from hide import NEAR, WAYS
from model import HERE, WIDTH, satellites, write
from scipy.spatial import cKDTree

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


Z = CONFIG["z"]
BLOCK, ENOUGH = (
    CONFIG["block"],
    CONFIG["enough"],
)  # km, and readings in a block of that size
THICK, BESIDE, FEW = (
    CONFIG["thick"],
    CONFIG["beside"],
    CONFIG["few"],
)  # cm, km, and readings within NEAR km
REGIONS = ("thick", "beside", "central", "outer", "edge")
MODELS = ("own noise", "shared error")


def regions(place, around, count, seen):
    """Where a hidden reading lies, from the readings that are not hidden.

    Thick ice has a mean above THICK cm within NEAR km. `beside` is the thinner ice up to BESIDE km from it, `edge` has
    few readings around, and the rest is split at 1,000 km from the pole, about 81° N.
    """
    tree, axis = cKDTree(seen[:, :2]), np.arange(-3000, 3000, 50.0)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    level = np.array(
        [
            seen[i, 2].mean() if len(i) > ENOUGH else np.nan
            for i in tree.query_ball_point(grid, NEAR)
        ]
    )
    high = cKDTree(grid[level > THICK]).query(place)[0] < BESIDE
    out = np.where(np.hypot(*place.T) < 1000, "central", "outer").astype("U8")
    out[high] = "beside"
    out[around > THICK] = "thick"
    out[count < FEW] = "edge"
    return out


def to_border(place):
    """Distance to the closest border between two windows, km."""
    into = (
        place - np.array([0, WIDTH / 2])
    ) % WIDTH  # the windows start at multiples of 200 km, and 100 further in y
    return np.minimum(into, WIDTH - into).min(axis=1)


def one_run(saved, data, period, satellite):
    """The errors at the hidden readings that every way can predict."""
    get = lambda name: saved[f"{period}/{satellite}/{name}"]  # noqa: E731
    seen = (data["period"] == period) & (data["satellite"] != satellite)
    place, ways = (
        get("place"),
        np.stack([get(f"{model}/ways") for model in MODELS]),
    )  # (model, way, 3, hidden)
    ok = np.isfinite(ways).all(axis=(0, 1, 2))
    place, ways = place[ok].astype(float), ways[..., ok].astype(float)
    where = regions(
        place,
        ways[0, 0, 0],
        get("around")[ok],
        np.stack([data["x"], data["y"], data["cm"]], axis=1)[seen].astype(float),
    )
    off, sd = ways[:, :, 0] - get("cm")[ok], np.sqrt(ways[:, :, 1] + ways[:, :, 2])
    block = np.unique(np.floor(place / BLOCK), axis=0, return_inverse=True)[1].ravel()
    size = np.bincount(block)
    blocks = np.stack([[np.bincount(block, e) / size for e in model] for model in off])[
        ..., size >= ENOUGH
    ]
    votes = np.stack([np.bincount(block, where == r) for r in REGIONS])
    of_block = np.array(REGIONS)[
        votes.argmax(axis=0)
    ]  # the region of most of its readings
    return dict(
        off=off,
        sd=sd,
        region=where,
        border=to_border(place),
        blocks=blocks,
        block_region=of_block[size >= ENOUGH],
        left_out=int((~ok).sum()),
    )


def over_periods(values, periods):
    """Mean and standard error. The three runs of a period share their ice, so the periods count and not the runs."""
    each = np.array([values[periods == p].mean() for p in np.unique(periods)])
    return [each.mean(), each.std(ddof=1) / len(each) ** 0.5]


def scores(runs, periods):
    """One row for each model and way, over all runs, and the difference to the plain mean with its error."""
    joined = {
        k: np.concatenate([r[k] for r in runs], axis=-1)
        for k in ("off", "sd", "region", "border", "blocks", "block_region")
    }
    out = {}
    for m, model in enumerate(MODELS):
        out[model] = {}
        for w, way in enumerate(WAYS):
            off, sd = joined["off"][m, w], joined["sd"][m, w]
            nats = lambda e, s: -0.5 * np.log(2 * np.pi * s**2) - 0.5 * (e / s) ** 2  # noqa: E731
            gain = np.array(
                [
                    (
                        nats(r["off"][m, w], r["sd"][m, w])
                        - nats(r["off"][m, 0], r["sd"][m, 0])
                    ).mean()
                    for r in runs
                ]
            )
            less = np.array(
                [rms(r["blocks"][m, w]) - rms(r["blocks"][m, 0]) for r in runs]
            )
            out[model][way] = dict(
                error=rms(off), bias=off.mean(), inside=(np.abs(off) < Z * sd).mean(), nats=nats(off, sd).mean(), block_error=rms(joined["blocks"][m, w]),
                near_border=rms(off[joined["border"] < 10]), away_from_border=rms(off[joined["border"] >= 50]),
                gain=over_periods(gain, periods), block_less=over_periods(less, periods), runs_better=int((less < 0).sum()),
                regions={r: [rms(off[joined["region"] == r]), (np.abs(off) < Z * sd)[joined["region"] == r].mean(), rms(joined["blocks"][m, w][joined["block_region"] == r])] for r in REGIONS},
            )  # fmt: skip
    return out, {r: int((joined["region"] == r).sum()) for r in REGIONS}


if __name__ == "__main__":
    data = satellites()
    with np.load(HERE / "fits/hidden.npz") as file:
        saved = dict(file)
    names = sorted({tuple(int(v) for v in k.split("/")[:2]) for k in saved})
    runs = [one_run(saved, data, *name) for name in names]
    table, counts = scores(runs, np.array([p for p, _ in names]))
    out = dict(
        runs=len(runs),
        hidden=sum(counts.values()),
        left_out=sum(r["left_out"] for r in runs),
        blocks=sum(r["blocks"].shape[-1] for r in runs),
        regions=counts,
        scores=table,
    )
    out["steps"], out["one"], out["windows"] = {}, {}, {}
    for model, columns in zip(MODELS, (4, 6), strict=True):
        steps = np.concatenate(
            [saved[f"{p}/{s}/{model}/steps"] for p, s in names], axis=1
        )
        out["steps"][model] = {
            name: [np.median(v), np.percentile(v, 95), v.max()]
            for name, v in zip(("one", "own", "smooth"), steps, strict=True)
        }
        out["one"][model] = np.median(
            [saved[f"{p}/{s}/{model}/one"][1:] for p, s in names], axis=0
        )
        windows = np.concatenate([saved[f"{p}/{s}/{model}/windows"] for p, s in names])
        out["windows"][model] = np.percentile(
            windows[:, 4 : 4 + columns], [25, 50, 75], axis=0
        ).T
    write("scores.json", out)
    for model in MODELS:
        for way in WAYS:
            v = table[model][way]
            print(
                f"{model:13s}{way:15s}",
                *(
                    f"{k} {v[k]:.3f}"
                    for k in (
                        "error",
                        "block_error",
                        "inside",
                        "nats",
                        "near_border",
                        "away_from_border",
                        "bias",
                    )
                ),
                "gain",
                np.round(v["gain"], 3),
                "less",
                np.round(v["block_less"], 3),
                v["runs_better"],
            )
            print(
                " " * 28, {r: np.round(q, 2).tolist() for r, q in v["regions"].items()}
            )
    print(counts, out["steps"], out["one"])
