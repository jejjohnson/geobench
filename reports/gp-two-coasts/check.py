"""Compare both ways with the full covariance on a small sea. Prints the largest differences; run it after a change in
`model.py`.

    pixi run python reports/gp-two-coasts/check.py
"""

import numpy as np

import model


H, SETTINGS = 100.0, (300.0, 2.0, 0.5)
rng = np.random.default_rng(0)
night = model.nights()
sea = model.sea(night.land, night.x, night.y, H)
count = len(sea.cell)
seen, at = np.sort(rng.choice(count, count // 2, replace=False)), np.arange(count)
y = rng.normal(size=len(seen))
Q, log_det = model.precision(sea, *SETTINGS[:2])
C = np.linalg.inv(Q.toarray())
V = C[np.ix_(seen, seen)] + SETTINGS[2] ** 2 * np.eye(len(seen))
gain = np.linalg.solve(V, C[seen]).T
truth = model.Seen(
    -0.5 * (y @ np.linalg.solve(V, y) + np.linalg.slogdet(2 * np.pi * V)[1]), gain @ y, np.sqrt(np.diag(C - gain @ C[seen]))
)  # fmt: skip
lam, U = np.linalg.eigh(sea.L.toarray())
ways = {
    "neighbours": model.neighbours(sea, seen, y, SETTINGS, at),
    "patterns": model.patterns(lam, U, H, seen, y, SETTINGS, at),
}
assert abs(log_det - np.linalg.slogdet(Q.toarray())[1]) < 1e-9
for name, way in ways.items():
    worst = [float(np.abs(a - b).max()) for a, b in zip(way, truth, strict=True)]
    print(count, "nodes,", name, "score, mean, bar:", worst)
    assert max(worst) < 1e-9
