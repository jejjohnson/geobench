"""The numbers of 22.2: how far the outlines of the open map lie from the pads, how many
are missing, how old they are, and what a hole in the map does to an empty tile."""

import json

import numpy as np
import shapely
from fields import CONFIG as FIELDS, FETCH, HERE, Field
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import binary_dilation

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
METRE = FIELDS["unit"]


def moves(field):
    """For each pad, the move (down, right) that puts its outline on the brightest
    ground against a ring round it, and how much brighter that is, in the scatter of
    the ring. NaN where the picture ends too early."""
    c, out = CONFIG, []
    far, ring = c["far"], c["ring"]
    bright = field.seen[:3].mean(0)
    for pad, (top, left, bottom, right) in zip(field.pads, field.boxes, strict=True):
        r0, c0 = int(np.floor(top)) - ring, int(np.floor(left)) - ring
        high, wide = int(np.ceil(bottom)) + ring - r0, int(np.ceil(right)) + ring - c0
        if min(r0, c0) < far or max(r0 + high, c0 + wide) > field.side - far:
            out.append([np.nan] * 3)
            continue
        on = np.zeros((high, wide), bool)
        rows, columns = np.mgrid[:high, :wide] + 0.5
        on = shapely.contains_xy(pad, columns + c0, rows + r0)
        near = binary_dilation(on, iterations=ring) & ~binary_dilation(on)
        if on.sum() < c["least"]:
            out.append([np.nan] * 3)
            continue
        part = bright[r0 - far : r0 + high + far, c0 - far : c0 + wide + far]
        looks = sliding_window_view(part, (high, wide))
        gain = looks[..., on].mean(-1) - looks[..., near].mean(-1)
        down, across = np.unravel_index(gain.argmax(), gain.shape)
        scatter = looks[down, across][near].std()
        out.append([down - far, across - far, gain.max() / max(scatter, 1e-6)])
    return np.array(out)


def covered(boxes, shapes):
    """For each box, the share of it that the outlines cover."""
    whole = shapely.union_all(shapes) if len(shapes) else shapely.Point()
    flat = shapely.box(boxes[:, 1], boxes[:, 0], boxes[:, 3], boxes[:, 2])
    shapely.prepare(whole)
    return shapely.area(shapely.intersection(flat, whole)) / shapely.area(flat)


def missing(name, seen):
    """How many pads of the experts and of their network the map has, in one field."""
    field, least = Field(name), CONFIG["covered"]
    drawn = field.shapes[field.kind == "industrial"]
    out = {}
    people = np.array([b for p in seen["pictures"] for b in p["pads"]])
    machine = np.array(seen["found"])
    for who, boxes in (("people", people), ("network", machine[:, :4])):
        on = covered(boxes, drawn) >= least
        out[who] = dict(pads=len(on), on_map=int(on.sum()))
    # and the other way round: pads of the map that lie in a labelled picture, which
    # shows enough of them
    frames = np.array([p["box"] for p in seen["pictures"]])
    frame = shapely.box(frames[:, 1], frames[:, 0], frames[:, 3], frames[:, 2])
    tree, rows = shapely.STRtree(field.pads), []
    for f, p in zip(frame, seen["pictures"], strict=True):
        for k in tree.query(f):
            part = shapely.intersection(field.pads[k], f)
            if part.area < CONFIG["half"] * field.pads[k].area:
                continue
            marks = np.array(p["pads"]).reshape(-1, 4)
            boxes = shapely.box(marks[:, 1], marks[:, 0], marks[:, 3], marks[:, 2])
            rows.append(
                part.intersection(shapely.union_all(boxes)).area / part.area >= least
            )
    return out | dict(pictures=len(frame), on_map=len(rows), seen=int(sum(rows)))


def holes(field):
    """Empty tiles of a map that has lost pads: how many of them hold one, against the
    equation of the page. A tile holds a pad if the middle of one lies in it."""
    c, rng = CONFIG, np.random.default_rng(CONFIG["seed"])
    n = field.side // c["tile"]
    at = (field.middles // c["tile"]).astype(int)
    at = at[((at >= 0) & (at < n)).all(1)] @ [n, 1]
    true = np.bincount(at, minlength=n * n) > 0
    p, rows = true.mean(), []
    for kept in c["kept"]:
        got = []
        for _ in range(c["redraws"]):
            some = np.bincount(at[rng.random(len(at)) < kept], minlength=n * n) > 0
            tile = true & (
                rng.random(n * n) < kept
            )  # whole tiles lost, as in the equation
            got.append(
                [
                    (true & ~some).sum() / (~some).sum(),
                    (true & ~tile).sum() / (~tile).sum(),
                    some.sum() / true.sum(),
                ]
            )
        by_pad, by_tile, left = np.mean(got, 0)
        rows.append(
            dict(
                kept=kept,
                by_pad=by_pad,
                by_tile=by_tile,
                left=left,
                equation=(1 - kept) * p / (1 - kept * p),
                again=(1 - left) * p / (1 - left * p),
            )
        )
    return dict(tiles=n * n, share=float(p), pads=len(at), rows=rows)


if __name__ == "__main__":
    seen, out = json.loads((HERE / "experts.json").read_text()), {}
    for name, place in FETCH["fields"].items():
        field = Field(name)
        step = moves(field)
        clear = step[:, 2] >= CONFIG["clear"]
        some = step[clear, :2]
        length = np.hypot(*some.T) * METRE
        common = np.median(some, 0)
        years = np.array([d[:4] for d in field.edited[field.is_pad]])
        out[name] = dict(
            where=place["where"],
            pads=len(field.pads),
            clear=int(clear.sum()),
            judged=int(np.isfinite(step[:, 2]).sum()),
            common=(common * METRE).tolist(),
            moves=(some * METRE).astype(int).tolist(),
            median=float(np.median(length)),
            far=float((length > CONFIG["astray"]).mean()),
            left=float(np.median(np.hypot(*(some - common).T)) * METRE),
            years={y: int((years == y).sum()) for y in sorted(set(years))},
            edited=field.edited[field.is_pad][0],
        )
        if name in seen:
            out[name]["experts"] = missing(name, seen[name])
        print(name, {k: v for k, v in out[name].items() if k not in ("moves", "where")})
    result = dict(fields=out, holes=holes(Field("delaware")))
    print(result["holes"])
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/maps.json").write_text(json.dumps(result))
