"""Valid and invalid kernels on the globe against what theory says. `python check.py`"""

import numpy as np
from globe import RADIUS, arc, chord, december, draw_places, of_distance, spectrum


if __name__ == "__main__":
    places, _ = december(2015)
    X = places[draw_places(places, 2015)]
    # London to Paris, and half around the globe
    towns = np.array([[51.5074, -0.1278], [48.8566, 2.3522], [-51.5074, 179.8722]])
    assert np.isclose(arc(towns, towns)[0, 1], 0.3436, atol=1e-4) and np.isclose(
        arc(towns, towns)[0, 2], np.pi * RADIUS
    )
    # the weights add up to the kernel at distance zero, and give back the matrix
    k = lambda d: of_distance("rbf", d, 5)
    a = spectrum(k, 60)
    cosine = np.cos(arc(X, X) / RADIUS)
    assert np.isclose(a.sum(), 1) and np.allclose(
        np.polynomial.legendre.legval(cosine, a), k(arc(X, X)), atol=1e-3
    )
    # through the Earth: always valid. Along the surface: only Matérn 1/2, whatever the length
    for ell in (1, 3, 8, 20):
        for name in ("rbf", "matern32", "matern12"):
            K = of_distance(name, chord(X, X), ell)
            assert np.linalg.eigvalsh(K)[0] > -1e-11
        assert spectrum(lambda d: of_distance("matern12", d, ell)).min() > 0
    for name in ("rbf", "matern32"):
        assert (
            spectrum(lambda d: of_distance(name, d, 8)).min() < -1e-4
            and np.linalg.eigvalsh(of_distance(name, arc(X, X), 8))[0] < -1e-3
        )
    print("fine")
