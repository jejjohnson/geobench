"""Tutorial 18.5, is it shaped like a plume: the length, the width and the skeleton of
published plumes, of false finds and of leaks of ours, and what a gate does to them."""

import numpy as np
from candidates import is_ours, save
from geoops.measure import regionprops_frame, skeleton_length
from hunt import RATES
from masks import PLUMES, Map
from plumax.geo import PlumeShapeFilter
from skimage.morphology import skeletonize
from trials import layouts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def cut(mask, edge=2):
    """A mask in its own box."""
    rows, columns = np.nonzero(mask)
    return np.pad(
        mask[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1], edge
    )


def measure(mask):
    """Four numbers of a mask, in pixels."""
    small = cut(mask)
    frame = regionprops_frame(
        small, properties=("axis_major_length", "axis_minor_length", "solidity")
    ).iloc[0]
    long, area = float(skeleton_length(small)), int(small.sum())
    return dict(
        area=area,
        skeleton=long,
        major=float(frame["axis_major_length"]),
        minor=float(frame["axis_minor_length"]),
        solid=float(frame["solidity"]),
        ratio=long / max(float(frame["axis_major_length"]), 1e-9),
        width=area / max(long, 1e-9),
        stretch=float(frame["axis_major_length"])
        / max(float(frame["axis_minor_length"]), 1.0),
    )


def kept(masks, **gate):
    """Which masks `PlumeShapeFilter` lets through."""
    op = PlumeShapeFilter(**gate)
    return [bool(np.asarray(op(cut(m).astype("int32"))).any()) for m in masks]


def auc(good, bad):
    """The chance that a plume has more of something than a false find."""
    good, bad = np.asarray(good)[:, None], np.asarray(bad)[None]
    return float((good > bad).mean() + 0.5 * (good == bad).mean())


def level_auc(good, bad, key):
    """The same, in the pairs of a plume and a false find with equally many pixels."""
    pairs = [(g[key], b[key]) for g in good for b in bad if g["area"] == b["area"]]
    return float(np.mean([(g > b) + 0.5 * (g == b) for g, b in pairs]))


if __name__ == "__main__":
    groups = {
        "published outline": [],
        "published, as the filter sees it": [],
        "false find": [],
        "leak": [],
    }
    where = {k: [] for k in groups}
    for name in CONFIG["scenes"]:
        map_ = Map(name)
        found = map_.finds(map_.empty)
        sets = {"false find": map_.false(found)}
        if name in PLUMES:
            sets["published outline"] = map_.outlines()
            sets["published, as the filter sees it"] = [
                m for m in found if map_.mask[m].any()
            ]
        if name in CONFIG["leaks"]:
            leaks = layouts(map_.scene, "ragged", CONFIG["layouts"])
            sets["leak"], old = [], np.any(found, axis=0)
            for one in leaks:
                for k in CONFIG["rates"]:
                    z = map_.read(RATES[k] * one.gas)
                    sets["leak"] += [
                        m for m in map_.finds(z) if is_ours(m, one.names, old)
                    ]
        for kind, masks in sets.items():
            groups[kind] += masks
            where[kind] += [name] * len(masks)
    numbers = {k: [measure(m) for m in v] for k, v in groups.items()}
    gates = {
        words: {k: kept(v, **gate) for k, v in groups.items()}
        for words, gate in CONFIG["gates"].items()
    }
    false = numbers["false find"]
    chances = {
        kind: {
            key: auc([m[key] for m in numbers[kind]], [m[key] for m in false])
            for key in false[0]
        }
        for kind in groups
        if kind != "false find"
    }
    # The same for finds of one size: does the shape say more than the size?
    low, high = CONFIG["alike"]
    some = {k: [m for m in v if low <= m["area"] <= high] for k, v in numbers.items()}
    alike = {
        key: auc([m[key] for m in some["leak"]], [m[key] for m in some["false find"]])
        for key in false[0]
    }
    # And only between finds of exactly the same size
    level = {key: level_auc(some["leak"], some["false find"], key) for key in false[0]}
    pictures = {}
    for kind, masks in groups.items():
        order = np.argsort([-m.sum() for m in masks])[: CONFIG["most"]]
        fits = [i for i in order if max(cut(masks[i]).shape) <= CONFIG["side"]]
        pictures[kind] = [
            dict(
                scene=where[kind][i],
                mask=cut(masks[i]).astype(int).tolist(),
                bone=skeletonize(cut(masks[i])).astype(int).tolist(),
                **numbers[kind][i],
            )
            for i in fits[:: max(len(fits) // CONFIG["pictures"], 1)][
                : CONFIG["pictures"]
            ]
        ]
    save(
        "shape",
        dict(
            numbers=numbers,
            where=where,
            gates={
                w: {k: [sum(v), len(v)] for k, v in g.items()} for w, g in gates.items()
            },
            chances=chances,
            alike=alike,
            level=level,
            alike_count={k: len(v) for k, v in some.items()},
            pictures=pictures,
        ),
    )
    print(
        {k: len(v) for k, v in groups.items()},
        {w: {k: f"{sum(v)}/{len(v)}" for k, v in g.items()} for w, g in gates.items()},
        chances,
        alike,
    )
