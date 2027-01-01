"""Masks in which neighbours tend to agree: the best one (a cut through a network of
pixels), and samples of many."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


def reward(map_, mean, spread):
    """How much more likely a reading is in a plume than on empty ground, in nats: two
    bell curves, the ground's with mean 0 and spread 1."""
    return 0.5 * map_**2 - 0.5 * ((map_ - mean) / spread) ** 2 - np.log(spread)


def best_mask(gain, beta, fine=1000):
    """The mask with the largest sum of `gain` over its pixels, less `beta` for each pair
    of neighbours (4 a pixel) that disagree: a minimum cut. Gains are rounded to
    1 / `fine`, since the flow is counted in whole numbers."""
    shape, n = gain.shape, gain.size
    if beta == 0:
        return gain > 0
    name = np.arange(n).reshape(shape)
    a = np.concatenate([name[:, :-1].ravel(), name[:-1].ravel()])
    b = np.concatenate([name[:, 1:].ravel(), name[1:].ravel()])
    price = np.full(a.size, round(beta * fine))
    g = np.round(np.clip(gain, -99, 99) * fine).astype(int).ravel()
    source, sink = n, n + 1
    up, down = np.flatnonzero(g > 0), np.flatnonzero(g < 0)
    rows = np.concatenate([a, b, np.full(up.size, source), down])
    columns = np.concatenate([b, a, up, np.full(down.size, sink)])
    values = np.concatenate([price, price, g[up], -g[down]])
    pipes = coo_matrix((values, (rows, columns)), (n + 2, n + 2)).tocsr().astype("int32")
    left = pipes - maximum_flow(pipes, source, sink).flow
    left.data = np.maximum(left.data, 0)
    left.eliminate_zeros()
    on = np.zeros(n + 2, bool)
    on[breadth_first_order(left, source, return_predecessors=False)] = True
    return on[:n].reshape(shape)


def samples(gain, beta, sweeps, rng, start=None):
    """Masks drawn by Gibbs sampling, one after each sweep: a pixel is drawn anew given
    its neighbours, all the white squares of a chess board at once, then the black."""
    rows, columns = np.indices(gain.shape)
    squares = [(rows + columns) % 2 == k for k in (0, 1)]
    mask = np.zeros(gain.shape) if start is None else start.astype(float)
    for _ in range(sweeps):
        for square in squares:
            on, near = np.zeros((2, *gain.shape))
            on[1:] += mask[:-1]
            on[:-1] += mask[1:]
            on[:, 1:] += mask[:, :-1]
            on[:, :-1] += mask[:, 1:]
            near[1:] += 1
            near[:-1] += 1
            near[:, 1:] += 1
            near[:, :-1] += 1
            odds = gain + beta * (2 * on - near)  # agree minus disagree
            new = rng.random(gain.shape) < 1 / (1 + np.exp(-np.clip(odds, -50, 50)))
            mask = np.where(square, new, mask)
        yield mask > 0


def worth(mask, gain, beta):
    """What `best_mask` makes large."""
    unlike = (mask[1:] != mask[:-1]).sum() + (mask[:, 1:] != mask[:, :-1]).sum()
    return float(gain[mask].sum() - beta * unlike)
