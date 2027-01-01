"""How good a list of finds is: which find is which pad, and the scores that follow."""

import numpy as np
import shapely

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def inside(boxes, top, left, bottom, right):
    """Which boxes have their middle in a piece of the field."""
    row, column = (boxes[:, :2] + boxes[:, 2:]).T / 2
    return (row >= top) & (row < bottom) & (column >= left) & (column < right)


def shared(a, b):
    """The overlap of boxes (top, left, bottom, right), each of `a` with each of `b`:
    the area that both cover over the area that either covers."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    both = np.prod(np.clip(high - low, 0, None), -1)
    size = lambda x: np.prod(x[:, 2:] - x[:, :2], -1)
    return both / (size(a)[:, None] + size(b)[None] - both)


def matched(boxes, pads, overlap=None):
    """The pad that each find has found, the strongest find first; -1 for none. A pad is
    found once, by a box that overlaps its own by at least `overlap`."""
    overlap = CONFIG["overlap"] if overlap is None else overlap
    flat = lambda b: shapely.box(b[:, 1], b[:, 0], b[:, 3], b[:, 2])
    tree, out = shapely.STRtree(flat(pads)), np.full(len(boxes), -1)
    free = np.ones(len(pads), bool)
    for k, one in enumerate(flat(boxes)):
        near = tree.query(one)
        near = near[free[near]]
        if len(near) == 0:
            continue
        both = shared(boxes[[k]], pads[near])[0]
        if both.max() >= overlap:
            out[k] = near[both.argmax()]
            free[out[k]] = False
    return out


def curve(hit, pads):
    """Precision and recall after each find, and the average precision: the mean over
    all pads of the precision at the find that got it, zero for a pad nobody found."""
    found = np.cumsum(hit)
    precision, recall = found / np.arange(1, len(hit) + 1), found / pads
    return precision, recall, float(precision[hit].sum() / pads)


def both(precision, recall):
    """F1, the harmonic mean of precision and recall."""
    return 2 * precision * recall / np.maximum(precision + recall, 1e-9)


def at_line(boxes, scores, pads, line):
    """What a list is worth when finds with a lower score than `line` are dropped."""
    kept = matched(boxes[scores >= line], pads) >= 0
    precision, recall = kept.mean() if len(kept) else 0.0, kept.sum() / len(pads)
    return dict(
        finds=len(kept),
        right=int(kept.sum()),
        pads=len(pads),
        precision=float(precision),
        recall=float(recall),
        f1=float(both(precision, recall)),
    )


def tells(yes, no):
    """How often a number ranks one of `yes` above one of `no`; a tie counts half."""
    gap = np.asarray(yes)[:, None] - np.asarray(no)[None]
    return float((gap > 0).mean() + 0.5 * (gap == 0).mean())


def best_line(boxes, scores, pads):
    """The line on the score with the best F1, for a practice ground. A list without any
    finds has no such line, and gets the top of the scale."""
    if len(scores) == 0:
        return 1.0
    precision, recall, _ = curve(matched(boxes, pads) >= 0, len(pads))
    return float(scores[both(precision, recall).argmax()])
