"""The numbers of 23.1: how far apart two finds of one pad lie, what each way to merge
them gets wrong, and what the merged list is worth against one picture."""

import csv
import json

import numpy as np
from fields import FETCH, Field
from finder import finds
from fit_where import judged, part
from merging import (
    CONFIG as MERGING,
    HERE,
    METRE,
    chained,
    day,
    gather,
    gathered,
    lonlat,
    middles,
    scenes_of,
    sites,
)
from pyproj import Transformer
from read_dates import CONFIG as DATES
from scipy.spatial import cKDTree
from scipy.special import logit
from scores import inside, matched

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def of_pad(boxes, which, pads):
    """The pad of the map that each find is, one find a pad in each picture; or -1."""
    out = np.full(len(boxes), -1)
    for k in np.unique(which):
        out[which == k] = matched(boxes[which == k], pads)
    return out


def apart(at, which, top):
    """All pairs of finds closer than `top` (m) that come from two pictures, and how far
    apart they are."""
    a, b = cKDTree(at).query_pairs(top, output_type="ndarray").T
    use = which[a] != which[b]
    a, b = a[use], b[use]
    return a, b, np.hypot(*(at[a] - at[b]).T)


def distances(boxes, which, pad):
    """Between finds of different pictures (m): how many pairs are of one pad and how
    many of two, in steps of `edges`."""
    at, top = middles(boxes) * METRE, CONFIG["farthest"]
    a, b, far = apart(at, which, top)
    edges = np.arange(0, top + 1, CONFIG["edges"])
    count = lambda x: np.histogram(x, edges)[0].tolist()
    known = (pad[a] >= 0) & (pad[b] >= 0)
    same = known & (pad[a] == pad[b])
    return dict(
        same=count(far[same]),
        other=count(far[known & ~same]),
        typical=float(np.median(far[same])),
        most=float(np.quantile(far[same], CONFIG["most"])),
    )


def plumes(radii):
    """The methane plumes that aircraft saw in 2024: where each began, as boxes of one
    pixel, and how many sites they make for each radius."""
    table = []
    for name in CONFIG["plumes"]:
        with open(HERE / CONFIG["plume_folder"] / name) as file:
            table += [r for r in csv.DictReader(file) if r["gas"] == "CH4"]
    place = FETCH["fields"][DATES["field"]]
    to = Transformer.from_crs(4326, place["epsg"], always_xy=True)
    x, y = to.transform(
        *(
            np.array([float(r[f"plume_{k}"]) for r in table])
            for k in ("longitude", "latitude")
        )
    )
    at = np.stack([-y, x], 1)
    boxes = np.concatenate([at, at], 1) / METRE
    passes = np.unique([r["datetime"] for r in table], return_inverse=True)[1]
    *_, far = apart(at, passes, CONFIG["farthest"])
    edges = np.arange(0, CONFIG["farthest"] + 1, CONFIG["edges"])
    return dict(
        plumes=len(table),
        days=len({r["datetime"][:10] for r in table}),
        passes=int(passes.max() + 1),
        pairs=np.histogram(far, edges)[0].tolist(),
        sites=[
            len(np.unique(gather(boxes, np.zeros(len(at)), passes, near)))
            for near in radii
        ],
    )


def wrong(site, pad):
    """How many pads are split over several sites, and how many sites hold several
    pads, of the pads with at least two finds."""
    ok = pad >= 0
    pairs = np.unique(np.stack([pad[ok], site[ok]], 1), axis=0)
    finds_of = np.bincount(pad[ok])
    several = finds_of >= 2
    split = np.bincount(pairs[:, 0], minlength=len(several)) > 1
    lumps = np.bincount(pairs[:, 1]) > 1
    return dict(
        pads=int(several.sum()),
        split=int((split & several).sum()),
        sites=len(np.unique(site)),
        lumped=int(lumps.sum()),
        in_lumps=int(
            np.isin(np.arange(len(several)), pairs[lumps[pairs[:, 1]], 0]).sum()
        ),
    )


def worth(field, boxes, scores):
    """A list on the test ground, with the line that is best on practice."""
    out = judged(field, boxes, scores)
    out.pop("curve")
    return out


def mean_map(scenes):
    """The finds in the mean of the pictures' maps of hills, each with the box of the
    closest find of any picture."""
    hills = 0
    for s in scenes:
        with np.load(HERE / f"dates/{s}.npz") as file:
            hills = hills + file["hill"].astype("float32") / 255
    hill = hills / len(scenes)
    boxes, *_ = gathered(scenes, 0.0)
    top, left, *_ = part("test")
    tree = cKDTree(middles(boxes) - [top, left])
    rr, cc = np.indices(hill.shape)
    sizes = np.zeros((2, *hill.shape), "float32")
    peak = hill > CONFIG["lowest"]
    near = tree.query(np.stack([rr[peak], cc[peak]], 1) + 0.5)[1]
    sizes[:, peak] = np.log((boxes[near, 2:] - boxes[near, :2]).T)
    maps = np.stack([logit(np.clip(hill, *CONFIG["sure"])), *sizes])
    b, s = finds(maps)
    return b + np.array([top, left, top, left]), s


def names():
    """Two years' lists: how many sites keep a name made of rounded coordinates."""
    old, new = (sites(scenes_of(CONFIG[k])) for k in ("before", "after"))
    line = MERGING["line"]
    a, b = (middles(x["boxes"][x["score"] >= line]) for x in (old, new))
    far, other = cKDTree(a).query(b)
    back = cKDTree(b).query(a)[1]
    pair = (back[other] == np.arange(len(b))) & (far * METRE < MERGING["near"])

    def cell(at):
        return np.round(np.stack(lonlat(at), 1) / CONFIG["cell"]).astype(int)

    kept = (cell(a[other[pair]]) == cell(b[pair])).all(1)
    return dict(
        before=len(a),
        after=len(b),
        pairs=int(pair.sum()),
        same_name=int(kept.sum()),
        moved=float(np.median(far[pair]) * METRE),
    )


if __name__ == "__main__":
    field, scenes = Field(DATES["field"]), scenes_of(CONFIG["year"])
    boxes, scores, which = gathered(scenes, MERGING["line"])
    pad = of_pad(boxes, which, field.boxes)
    out = dict(
        finds=len(boxes),
        days=[s.split("_")[2] for s in scenes],
        each=np.bincount(which).tolist(),
        distances=distances(boxes, which, pad),
        radii={},
    )
    for near in CONFIG["radii"]:
        out["radii"][near] = dict(
            chained=wrong(chained(boxes, near), pad),
            gathered=wrong(gather(boxes, scores, which, near), pad),
        )
        print(near, out["radii"][near])
    lists = {s: day(s) for s in scenes}
    merged = sites(scenes, line=CONFIG["lowest"])
    lists["merged"] = merged["boxes"], merged["score"]
    lists["votes"] = (
        merged["boxes"],
        merged["days"] + merged["score"],
    )  # a tie goes to the score
    order = np.argsort(-lists["votes"][1], kind="stable")
    lists["votes"] = tuple(x[order] for x in lists["votes"])
    b, s, w = gathered(scenes, CONFIG["lowest"])
    at = gather(b, s, w, MERGING["near"])
    top = np.array([s[at == k].max() for k in range(at.max() + 1)])
    first = np.array([b[at == k][s[at == k].argmax()] for k in range(at.max() + 1)])
    order = np.argsort(-top)
    lists["best"] = first[order], top[order]
    lists["mean map"] = mean_map(scenes)
    out["lists"] = {k: worth(field, *v) for k, v in lists.items()}
    for k, v in out["lists"].items():
        print(k, {a: round(c, 3) for a, c in v.items()})
    place = part("test")
    counted = sites(scenes)
    here = inside(counted["boxes"], *place)
    pads = field.boxes[inside(field.boxes, *place)]
    hit = matched(counted["boxes"][here], pads) >= 0
    days = counted["days"][here]
    out["by_days"] = [
        dict(days=k, sites=int((days == k).sum()), on_map=int(hit[days == k].sum()))
        for k in range(1, len(scenes) + 1)
    ]
    out["names"] = names()
    out["plumes"] = plumes(CONFIG["radii"])
    print(out["plumes"]["sites"])
    print(
        out["distances"]["typical"],
        out["distances"]["most"],
        out["by_days"],
        out["names"],
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/one_site.json").write_text(json.dumps(out))
