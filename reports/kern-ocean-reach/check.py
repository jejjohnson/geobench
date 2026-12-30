"""The scores against their definitions. `python check.py`"""

import numpy as np
from reach import (
    NOISE,
    area,
    between,
    crowded,
    december,
    of_distance,
    points,
    readings,
    rules,
    scores,
)


if __name__ == "__main__":
    places, _, seen, y = readings(2015, 60)
    X = points(places[seen])
    K = of_distance("matern32", between(X, X), 1.5)
    score, _ = scores(K, y)
    # leave each reading out by hand, with the mean and the size of all
    size2, wrong = y.var() - NOISE**2, []
    for i in range(60):
        o = np.delete(np.arange(60), i)
        wrong.append(
            y[i]
            - y.mean()
            - size2
            * K[i, o]
            @ np.linalg.solve(
                size2 * K[np.ix_(o, o)] + NOISE**2 * np.eye(59), y[o] - y.mean()
            )
        )
    assert np.isclose(score["left_out"], np.sqrt(np.mean(np.square(wrong))))
    # a kernel that is the readings themselves is aligned perfectly
    z = y - y.mean()
    assert np.isclose(scores(np.outer(z, z), y)[0]["align"], 1) and np.isclose(
        scores(np.outer(z, z), y)[0]["centred"], 1
    )
    # the rules on a line of 5 places
    line = np.c_[np.arange(5.0), np.zeros((5, 2))]
    assert np.isclose(rules(line)["median"], 2) and np.isclose(rules(line)["mean"], 2)
    # most of the crowded places are in the corner, and none comes twice
    cells, _, busy, _ = crowded(2015)
    north = (cells[busy][:, 0] >= 20) & (cells[busy][:, 1] >= 280)
    assert (
        len(np.unique(busy)) == 1000
        and north.sum() > 300
        and np.isclose(area(december(2015)[0]).sum(), 1)
    )
    print("fine", int(north.sum()), "of 1,000 crowded places in the North Atlantic")
