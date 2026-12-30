"""The hidden distance and the scaling against their definitions. `python check.py`"""

import json

import numpy as np
from hidden import HERE, coordinates, departures, maps, squared, straight, turned
from oceans import great_circle


if __name__ == "__main__":
    rng, said = (
        np.random.default_rng(0),
        json.loads((HERE / "fits/hidden.json").read_text()),
    )
    # points in space come back from their distances
    X = rng.normal(size=(40, 3))
    values, Y = coordinates(straight(X) ** 2)
    assert np.allclose(values[3:], 0, atol=1e-9) and np.allclose(
        straight(Y[:, :3]), straight(X)
    )
    assert np.allclose(turned(X @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + 5, X), X)
    # the distance hidden in the linear kernel is the straight one
    assert np.allclose(squared(X @ X.T), straight(X) ** 2)
    # the kernel matrix of the data has the mean squared differences inside
    places, ocean, warmer, _ = departures()
    D2 = squared(warmer.T @ warmer / len(warmer))
    assert (
        np.isclose(D2[3, 40], np.mean((warmer[:, 3] - warmer[:, 40]) ** 2))
        and coordinates(D2)[0].min() > -1e-10
    )
    # the repaired map: straight lines between the new coordinates, one ocean at a time
    cells, _, which, _ = maps()
    new = np.array(said["repair"]["unfolded"])
    pacific = which == 0
    d, e = straight(new[pacific]), great_circle(cells[pacific], cells[pacific])
    assert np.corrcoef(d.ravel(), e.ravel())[0, 1] > 0.99
    print(
        "fine",
        len(places),
        "places,",
        said["dates"],
        "dates,",
        int((ocean == 1).sum()),
        "in the Caribbean",
    )
