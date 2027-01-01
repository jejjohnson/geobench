"""The numbers of 22.6: how loud sites are in radar, what radar adds to the finder, and
which hot and bright spots at night belong to a flame or a pad."""

import json

import numpy as np
from fetch_lights import CONFIG as LIGHTS
from fields import CONFIG as FIELDS, FETCH, HERE, Field
from fit_count import each_pad
from fit_where import by_size, found, judged
from pyproj import Transformer
from scipy.ndimage import label, median_filter
from scipy.spatial import cKDTree
from scores import inside, tells

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
METRE = FIELDS["unit"]


def loud(field, rng):
    """The loudest pixel of each pad and of pieces of empty ground of the same sizes, in
    decibels above the middle of the ground, for both polarisations."""
    _, names, tanks = each_pad(field, (0, 0, field.side, field.side))
    echo = field.radar * FIELDS["radar"]["spread"]
    empty = ~field.drawn(field.shapes, touched=True)
    echo = echo - np.median(echo[:, empty], axis=1)[:, None, None]
    out = dict(tanks=[], bare=[], ground=[])
    for k, box in enumerate(
        field.boxes[inside(field.boxes, 0, 0, field.side, field.side)]
    ):
        top, left = np.maximum(np.floor(box[:2]).astype(int), 0)
        bottom, right = np.ceil(box[2:]).astype(int)
        window = slice(top, bottom), slice(left, right)
        here = names[window] == k + 1
        if here.sum() < CONFIG["least"]:
            continue
        out["tanks" if tanks[k] else "bare"].append(echo[:, *window][:, here].max(1))
        high, wide = here.shape
        r, c = rng.integers(0, field.side - high), rng.integers(0, field.side - wide)
        spot = slice(r, r + high), slice(c, c + wide)
        if empty[spot].all():
            out["ground"].append(echo[:, *spot][:, here].max(1))
    return {k: np.array(v) for k, v in out.items()}


def flames(field):
    """Where a flame burnt when Sentinel-2 came by in the morning: pixels that send more
    at 2.2 um than at 1.6 um. The middle of each patch, as row and column."""
    c, light = CONFIG, field.light.astype(float)
    hot = (light[5] > c["hot"]["ratio"] * np.maximum(light[4], c["hot"]["floor"])) & (
        light[5] > c["hot"]["least"]
    )
    names, _ = label(hot)
    at, which = np.argwhere(names > 0), names[names > 0]
    return np.stack(
        [np.bincount(which, at[:, k])[1:] / np.bincount(which)[1:] for k in (0, 1)], 1
    )


def cells(field_name="delaware"):
    """The row and column in the field of each cell of the maps of the night."""
    place, c = FETCH["fields"][field_name], LIGHTS
    west, _, _, north = c["box"]
    with np.load(HERE / "lights.npz") as file:
        shape = file["light"].shape[1:]
    rows, columns = np.indices(shape) + 0.5
    to = Transformer.from_crs(4326, place["epsg"], always_xy=True)
    x, y = to.transform(west + c["step"] * columns, north - c["step"] * rows)
    return np.stack(
        [(place["corner"][1] - y) / METRE, (x - place["corner"][0]) / METRE], -1
    )


def excess():
    """How much warmer each cell is at 3.7 um than at 11.5 um, against the cells around
    it, each night (K)."""
    with np.load(HERE / "lights.npz") as file:
        gap = file["warm"] - file["air"]
    gap = np.where(np.isfinite(gap), gap, np.nanmedian(gap, axis=(1, 2), keepdims=True))
    return np.stack([one - median_filter(one, CONFIG["around"]) for one in gap])


if __name__ == "__main__":
    rng, field = np.random.default_rng(CONFIG["seed"]), Field("delaware")
    edges = np.arange(*CONFIG["decibels"])
    heard = loud(field, rng)
    share = lambda v: (
        (np.histogram(np.clip(v, edges[0], edges[-1] - 1e-6), edges)[0] / len(v))
        .round(4)
        .tolist()
    )
    out = dict(
        radar=dict(
            edges=edges.tolist(),
            counts={k: len(v) for k, v in heard.items()},
            shares={
                p: {k: share(v[:, j]) for k, v in heard.items()}
                for j, p in enumerate(("vv", "vh"))
            },
            middle={
                p: {k: float(np.median(v[:, j])) for k, v in heard.items()}
                for j, p in enumerate(("vv", "vh"))
            },
        )
    )
    out["radar"]["tells"] = {
        p: dict(
            tanks=tells(heard["tanks"][:, j], heard["bare"][:, j]),
            pad=tells(heard["bare"][:, j], heard["ground"][:, j]),
        )
        for j, p in enumerate(("vv", "vh"))
    }
    print(out["radar"]["counts"], out["radar"]["middle"], out["radar"]["tells"])

    at, fire, over = cells(), flames(field), excess()
    here = ((at > 0) & (at < field.side)).all(-1)
    near, reach = cKDTree(fire), CONFIG["reach"] / METRE
    close = near.query(at[here])[0] <= reach
    rows = []
    for line in CONFIG["lines"]:
        nights = (over > line).sum(0)[here]
        for least in range(1, len(over) + 1):
            hot = nights >= least
            seen = (
                cKDTree(at[here][hot]).query(fire)[0] <= reach
                if hot.any()
                else np.zeros(len(fire), bool)
            )
            rows.append(
                dict(
                    line=line,
                    nights=least,
                    cells=int(hot.sum()),
                    flame=int((hot & close).sum()),
                    found=int(seen.sum()),
                )
            )
    out["heat"] = dict(
        flames=len(fire), rows=rows, chance=float(close.mean()), cells=int(here.sum())
    )
    print(len(fire), out["heat"]["chance"], [r for r in rows if r["nights"] in (1, 2)])
    pad = cKDTree(field.middles)
    out["heat"]["by_pad"] = float(
        (pad.query(fire)[0] * METRE < CONFIG["by_pad"]).mean()
    )

    with np.load(HERE / "lights.npz") as file:
        light = np.nanmedian(file["light"], 0)
    many = np.array([len(k) for k in pad.query_ball_point(at[here], reach)])
    groups = np.digitize(many, CONFIG["pads"])
    out["light"] = [
        dict(
            cells=int((groups == k).sum()),
            light=np.nanpercentile(light[here][groups == k], [10, 50, 90]).tolist(),
        )
        for k in range(len(CONFIG["pads"]) + 1)
    ]
    print(out["light"], out["heat"]["by_pad"])

    out["finder"] = {}
    for name in CONFIG["nets"]:
        boxes, scores = found(name)
        one = judged(field, boxes, scores)
        one["sizes"] = by_size(field, boxes, scores, one["line"])
        out["finder"][name] = {k: v for k, v in one.items() if k != "curve"}
        print(name, out["finder"][name])
    (HERE / "fits/beyond.json").write_text(json.dumps(out))
