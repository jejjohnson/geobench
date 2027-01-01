"""How well drawn pieces match true plumes: overlap, pairs, and what follows from them."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def overlaps(truth, drawn):
    """The overlap (IoU) of each true plume with each drawn piece, (plumes, pieces). Both
    are maps of numbers from 1, with 0 for the rest."""
    t, d = truth.max() + 1, drawn.max() + 1
    both = np.bincount(truth.ravel() * d + drawn.ravel(), None, t * d).reshape(t, d)
    either = both.sum(1, keepdims=True) + both.sum(0, keepdims=True) - both
    return (both / np.maximum(either, 1))[1:, 1:]


def pairs(table, least):
    """Each plume with at most one piece and the other way round, so that the overlaps
    add up to the most; pairs that overlap by less than `least` don't count."""
    a, b = linear_sum_assignment(-np.where(table >= least, table, 0))
    good = table[a, b] >= least
    return a[good], b[good]


def report(truth, drawn, least):
    """Counts for one picture at one overlap: pairs, plumes, pieces, and the sum of the
    overlaps of the pairs."""
    table = overlaps(truth, drawn)
    a, b = pairs(table, least)
    return np.array([len(a), *table.shape, table[a, b].sum()])


def rates(counts):
    """From summed counts: the share of plumes found, the share of pieces that are
    plumes, their harmonic mean (F1), the overlap of the pairs, and panoptic quality."""
    n, plumes, drawn, total = counts
    f1 = 2 * n / max(plumes + drawn, 1)
    return dict(
        found=n / max(plumes, 1),
        right=n / max(drawn, 1),
        f1=f1,
        overlap=total / max(n, 1),
        panoptic=f1 * total / max(n, 1),
    )
