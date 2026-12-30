"""The sparse score, map and error bars of `model.py` against dense algebra, on 400 casts and the 40 km mesh.

pixi run python reports/gp-baltic-mesh/check.py
"""

import model
import numpy as np
from scipy.stats import multivariate_normal


places, salt, _ = model.casts()
rows = np.random.default_rng(0).permutation(len(salt))[:400]
x, y = places[rows], salt[rows] - salt[rows].mean()
restless = model.restless(model.cells(places), salt, np.ones(len(salt), bool))[rows]
mesh, noise = model.mesh("40"), 1.3
H = model.reads(mesh, x)
assert (
    np.allclose(H.sum(1), 1) and np.abs(H @ mesh.nodes - x).max() < 15
)  # a place outside reads the nearest node
said = model.listen(H, y, restless)
for even in (False, True):
    Q = model.prior(mesh, 200.0, 3.0, even)
    S = np.linalg.inv(Q.toarray())
    K = H @ S @ H.T
    A = K + np.diag((noise * restless) ** 2)
    assert np.isclose(
        model.score(Q, model.logdet(model.factor(Q)), said, noise),
        multivariate_normal(cov=A).logpdf(y),
        rtol=1e-9,
    )
    lu, mean = model.posterior(Q, said, noise)
    across = S @ H.T
    assert np.allclose(mean, across @ np.linalg.solve(A, y), atol=1e-7)
    assert np.allclose(
        model.spread(lu) ** 2,
        np.diag(S) - np.einsum("ij,ji->i", across, np.linalg.solve(A, across.T)),
        atol=1e-7,
    )
    assert not even or np.allclose(np.diag(S), 9.0)
print("all agree")
