"""The distances against values that we know. `python check.py`"""

import json

import numpy as np
from oceans import FAR, HERE, by_sea, distances, flat, great_circle, maps


if __name__ == "__main__":
    said = json.loads((HERE / "fits/panama.json").read_text())
    places, sea, ocean, graph = maps()
    # a quarter of the equator, over the pole, and across the dateline
    a = np.array([[0.0, 0.0], [0.0, 60.0], [179.0, 10.0]])
    b = np.array([[90.0, 0.0], [180.0, 60.0], [-179.0, 10.0]])
    got = np.diag(great_circle(a, b))
    assert (
        np.allclose(got[:2], 6371 * np.array([np.pi / 2, np.pi / 3])) and got[2] < 220
    )
    assert np.isclose(
        flat(np.array([[0.0, 60.0]]), np.array([[1.0, 60.0]]), 60)[0, 0],
        111.195 / 2,
        atol=0.01,
    )
    # by sea is never shorter than straight, the same both ways, and at most 1.4 % longer in open water
    some = np.random.default_rng(0).choice(len(places), 60, replace=False)
    d = distances(some)
    reached = d["sea"] < FAR
    assert (d["sea"] >= d["round"] - 1e-9).all() and np.allclose(
        d["sea"][some], d["sea"][some].T
    )
    assert np.array_equal(reached, ocean[:, None] == ocean[some][None])
    west = np.flatnonzero((places[:, 0] < -84) & (places[:, 1] < 8))
    open_, straight = by_sea(west)[west], great_circle(places[west], places[west])
    assert (open_[straight > 200] / straight[straight > 200]).max() < 1.014
    print("fine", graph.nnz, "links,", said["cells"], "places")
