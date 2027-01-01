"""The numbers of 22.4: how many pads each list finds, and how well the boxes fit."""

import json

import numpy as np
from fields import CONFIG as FIELDS, HERE, Field
from finder import CONFIG as FINDER
from scipy.ndimage import find_objects, label, uniform_filter
from scores import at_line, best_line, curve, inside, matched

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
METRE = FIELDS["unit"]


def part(blocks):
    """The piece of the Delaware field that blocks make: top, left, bottom, right."""
    rows, columns = np.array(FINDER[blocks]).T * FINDER["block"]
    return (
        rows.min(),
        columns.min(),
        rows.max() + FINDER["block"],
        columns.max() + FINDER["block"],
    )


def found(name, where="delaware"):
    """The finds of a network, and their scores."""
    with np.load(HERE / f"maps/{name}-{where}.npz") as file:
        return file["boxes"].astype(float), file["scores"].astype(float)


def bright(field, place, wide, line, least):
    """A rival without a network: patches of touching pixels that are brighter than the
    ground around them, `wide` pixels across, by `line`. The score is how much."""
    top, left, bottom, right = place
    light = field.seen[:3].mean(0)
    over = (light - uniform_filter(light, wide))[top:bottom, left:right]
    names, _ = label(over > line)
    boxes, scores = [], []
    for k, (r, c) in enumerate(find_objects(names), 1):
        here = names[r, c] == k
        if least <= here.sum() and here.mean() >= CONFIG["full"]:
            boxes.append([r.start + top, c.start + left, r.stop + top, c.stop + left])
            scores.append(over[r, c][here].mean())
    order = np.argsort(-np.array(scores))
    return np.array(boxes, float).reshape(-1, 4)[order], np.array(scores)[order]


def judged(field, boxes, scores, line=None):
    """A list's scores on the test ground, with the line that is best on practice."""
    practice, test = (inside(boxes, *part(p)) for p in ("practice", "test"))
    pads = {p: field.boxes[inside(field.boxes, *part(p))] for p in ("practice", "test")}
    line = (
        best_line(boxes[practice], scores[practice], pads["practice"])
        if line is None
        else line
    )
    b, s = boxes[test], scores[test]
    hit = matched(b, pads["test"]) >= 0
    precision, recall, mean = curve(hit, len(pads["test"]))
    keep = np.unique(np.linspace(0, len(hit) - 1, CONFIG["points"]).astype(int))
    keep = keep[: len(hit)]  # none, if nothing was found
    return dict(
        line=line,
        mean=mean,
        **at_line(b, s, pads["test"], line),
        curve=dict(
            precision=precision[keep].tolist(),
            recall=recall[keep].tolist(),
            score=s[keep].tolist(),
        ),
    )


def by_size(field, boxes, scores, line):
    """The share of pads found at a line, by the side of their box (m)."""
    place = part("test")
    pads = field.boxes[inside(field.boxes, *place)]
    kept = boxes[inside(boxes, *place) & (scores >= line)]
    got = np.isin(np.arange(len(pads)), matched(kept, pads))
    side = METRE * np.sqrt(np.prod(pads[:, 2:] - pads[:, :2], 1))
    group = np.digitize(side, CONFIG["sides"])
    return [
        dict(pads=int((group == k).sum()), found=int(got[group == k].sum()))
        for k in range(len(CONFIG["sides"]) + 1)
    ]


def misses(field, boxes, scores, line):
    """How far the finds lie from their pads (m), and how wrong the boxes' sides are."""
    place = part("test")
    pads = field.boxes[inside(field.boxes, *place)]
    kept = boxes[inside(boxes, *place) & (scores >= line)]
    got = matched(kept, pads)
    a, b = kept[got >= 0], pads[got[got >= 0]]
    middle = lambda x: (x[:, :2] + x[:, 2:]) / 2
    far = np.hypot(*(middle(a) - middle(b)).T) * METRE
    sides = np.abs(np.log((a[:, 2:] - a[:, :2]) / (b[:, 2:] - b[:, :2])))
    return dict(far=float(np.median(far)), sides=float(np.exp(np.median(sides)) - 1))


def rival(field):
    """The bright patches with the settings that are best on practice."""
    c, pads = CONFIG["bright"], field.boxes[inside(field.boxes, *part("practice"))]
    tried = []
    for wide in c["wide"]:
        for line in c["line"]:
            boxes, scores = bright(field, part("practice"), wide, line, c["least"])
            tried.append((curve(matched(boxes, pads) >= 0, len(pads))[2], wide, line))
    _, wide, line = max(tried)
    lists = [
        bright(field, part(p), wide, line, c["least"]) for p in ("practice", "test")
    ]
    boxes, scores = (np.concatenate(q) for q in zip(*lists, strict=True))
    order = np.argsort(-scores, kind="stable")
    return boxes[order], scores[order], dict(wide=wide, line=line)


if __name__ == "__main__":
    field, out = Field("delaware"), {}
    lists = {name: found(name) for name in CONFIG["nets"]}
    *lists["bright"], settings = rival(field)
    for name, (boxes, scores) in lists.items():
        one = judged(field, boxes, scores)
        place = part("test")
        pads = field.boxes[inside(field.boxes, *place)]
        kept = boxes[inside(boxes, *place) & (scores >= one["line"])]
        one["overlaps"] = [
            float((matched(kept, pads, q) >= 0).sum() * 2 / (len(kept) + len(pads)))
            for q in CONFIG["overlaps"]
        ]
        one |= dict(
            sizes=by_size(field, boxes, scores, one["line"]),
            **misses(field, boxes, scores, one["line"]),
        )
        out[name] = one
        print(name, {k: v for k, v in one.items() if k != "curve"})
    out["settings"] = settings
    (HERE / "fits/where.json").write_text(json.dumps(out))
