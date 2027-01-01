"""The numbers of 22.5: outlines of pads, and how many tanks stand on each."""

import json

import numpy as np
import shapely
from fields import HERE, Field
from finder import CONFIG as NET
from fit_where import found, part
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import label
from scores import at_line, inside, tells

from geobench.tutorials.kernels import solve_ridge
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def told(name):
    """What a network says of the test and practice ground: how likely each pixel is a
    pad, and how many tanks it expects there. Both on the pixels of the whole piece."""
    with np.load(HERE / f"maps/{name}-delaware.npz") as file:
        return file["pad"] / 255, np.exp(
            np.clip(file["tanks"].astype(float), *NET["clip"])
        )


def iou(a, b):
    """The pixels that both masks have over those that either has."""
    return float((a & b).sum() / (a | b).sum())


def pieces(mask, seeds):
    """Each pixel of a mask goes to the nearest of its seeds in the same touching piece;
    a piece without a seed keeps a number of its own."""
    names, many = label(mask)
    out = np.zeros_like(names)
    at = np.floor(seeds).astype(int)
    inside_mask = names[at[:, 0], at[:, 1]]
    at, owner = at[inside_mask > 0], inside_mask[inside_mask > 0]
    for k in range(1, many + 1):
        mine = at[owner == k]
        here = names == k if len(mine) > 1 else None
        if here is None:
            continue
        rows, columns = np.nonzero(here)
        far = (rows[:, None] - mine[:, 0]) ** 2 + (columns[:, None] - mine[:, 1]) ** 2
        out[rows, columns] = many + 1 + np.flatnonzero(owner == k)[far.argmin(1)]
    return np.where(out > 0, out, names)


def boxes_of(names):
    """The box of each numbered piece of at least `least` pixels."""
    rows, columns = np.nonzero(names)
    which, size = np.unique(names[rows, columns], return_counts=True)
    at = np.searchsorted(which, names[rows, columns])
    low, high = np.full((len(which), 2), 1e9), np.zeros((len(which), 2))
    np.minimum.at(low, at, np.stack([rows, columns], 1))
    np.maximum.at(high, at, np.stack([rows, columns], 1) + 1)
    return np.concatenate([low, high], 1)[size >= CONFIG["least"]]


def each_pad(field, place):
    """The pads of a piece of the field: outlines, their number on each pixel (0 for
    none), and how many tanks the map has on each."""
    top, left, bottom, right = place
    pads = field.pads[inside(field.boxes, *place)]
    wide = shapely.buffer(pads, CONFIG["round"])
    shape = field.side, field.side
    names = rasterize(
        [(s, k) for k, s in enumerate(wide, 1)],
        shape,
        transform=from_origin(0, 0, 1, -1),
        dtype="int32",
    )
    tree = shapely.STRtree(shapely.points(field.tanks[:, ::-1]))
    pad, _ = tree.query(wide, predicate="contains")
    return pads, names[top:bottom, left:right], np.bincount(pad, minlength=len(pads))


def summed(names, values, many):
    """The sum of a map over each numbered piece."""
    return np.bincount(names.ravel(), values.ravel(), many + 1)[1:]


def numbers(field, names, many):
    """A few numbers of each pad, by the kind of picture they come from: its size, what
    its colours are like, and what the radar says. Each is (pad, number)."""
    c, out = CONFIG, dict(size=[], colour=[], radar=[])
    order = np.argsort(names.ravel(), kind="stable")
    start = np.searchsorted(names.ravel()[order], np.arange(1, many + 2))
    light, echo = field.seen.reshape(len(field.seen), -1), field.radar.reshape(2, -1)
    for k in range(many):
        here = order[start[k] : start[k + 1]]
        if len(here) < c["few"]:
            here = np.resize(here if len(here) else order[:1], c["few"])
        see, hear = light[:, here], echo[:, here]
        grey = see[:3].mean(0)
        darker = np.median(grey) - grey
        out["size"].append([start[k + 1] - start[k]])
        out["colour"].append(
            [*((darker > q).sum() for q in c["dark"]), *see.mean(1), *see.std(1)]
        )
        loud = [(hear > q).sum(1) for q in c["loud"]]
        most = np.sort(hear)[:, -c["few"] :].ravel()
        out["radar"].append(np.concatenate([hear.mean(1), hear.std(1), most, *loud]))
    return {k: np.array(v, float) for k, v in out.items()}


def linear(x, tanks, learn):
    """Tanks from a few numbers of a pad and their roots: a sum with weights, which are
    fitted to the pads to learn from and kept small (ridge)."""
    x = np.concatenate([x, np.sqrt(np.abs(x))], 1)
    x = (x - x[learn].mean(0)) / (x[learn].std(0) + 1e-9)
    x0, mean = x[learn], tanks[learn].mean()
    weights = solve_ridge(x0.T @ x0, x0.T @ (tanks[learn] - mean), CONFIG["ridge"])
    return np.maximum(mean + x @ weights, 0)


def off(guess, tanks):
    """How far a guess is from the map, pad by pad and in total, and how well it tells
    pads with tanks from pads without."""
    yes, no = guess[tanks > 0], guess[tanks == 0]
    return dict(
        pad=float(np.abs(guess - tanks).mean()),
        busy=float(np.abs(guess - tanks)[tanks > 0].mean()),
        total=float(guess.sum() / tanks.sum()),
        tells=tells(yes, no),
        link=float(np.corrcoef(guess, tanks)[0, 1]) if np.ptp(guess) > 0 else 0.0,
    )


def as_finds(names, pads):
    """Scores of numbered pieces, each taken for a find, against the boxes of pads."""
    boxes = boxes_of(names)
    return at_line(boxes, np.ones(len(boxes)), pads, 0)


if __name__ == "__main__":
    field = Field("delaware")
    places = {p: part(p) for p in ("practice", "test")}
    whole = part("test")[:2]  # the maps begin where the test ground begins
    cut = lambda m, p: m[
        places[p][0] - whole[0] : places[p][2] - whole[0],
        places[p][1] - whole[1] : places[p][3] - whole[1],
    ]
    truth = field.drawn(field.pads)
    true = {p: truth[slice(*places[p][::2]), slice(*places[p][1::2])] for p in places}
    pads, names, tanks = each_pad(field, (0, 0, field.side, field.side))
    boxes = field.boxes[inside(field.boxes, 0, 0, field.side, field.side)]
    test = inside(boxes, *places["test"])
    learn = ~test & ~inside(boxes, *places["practice"])
    new, parts = tanks[test], numbers(field, names, len(pads))
    out = dict(
        masks={},
        counts={},
        pads=int(test.sum()),
        tanks=int(new.sum()),
        with_tanks=int((new > 0).sum()),
        learned=int(learn.sum()),
    )
    guesses = {"none": np.zeros(len(new))}
    guesses["mean"] = np.full(len(new), tanks[learn].mean())
    for name, which in CONFIG["numbers"].items():
        guesses[name] = linear(
            np.concatenate([parts[k] for k in which], 1), tanks, learn
        )[test]
    here = names[slice(*places["test"][::2]), slice(*places["test"][1::2])]

    for name in CONFIG["nets"]:
        pad, rate = told(name)
        lines = CONFIG["lines"]
        line = max(lines, key=lambda q: iou(cut(pad, "practice") > q, true["practice"]))
        mask = cut(pad, "test") > line
        mine, scores = found(name)
        keep = inside(mine, *places["test"]) & (scores >= CONFIG["seed"])
        seeds = (mine[keep][:, :2] + mine[keep][:, 2:]) / 2 - whole
        side = np.array(mask.shape) - 1
        there = boxes[test] - [*whole, *whole]
        out["masks"][name] = dict(
            line=line,
            iou=iou(mask, true["test"]),
            touching=as_finds(label(mask)[0], there),
            shared=as_finds(pieces(mask, np.clip(seeds, 0, side)), there),
        )
        guesses[name] = summed(here, cut(rate, "test"), len(pads))[test]
        print(name, out["masks"][name])
    out["counts"] = {k: off(v, new) for k, v in guesses.items()}
    for name, one in out["counts"].items():
        print(name, one)
    out["each"] = dict(
        tanks=new.tolist(), **{k: np.round(v, 2).tolist() for k, v in guesses.items()}
    )
    (HERE / "fits/count.json").write_text(json.dumps(out))
