"""The kernels against another way to compute them, and the shortcut for the leave-one-out errors. `python check.py`"""

import numpy as np
from model import CENTRE, cruises

from geobench.tutorials.kernels import KERNELS, KernelRidge


if __name__ == "__main__":
    year, value, mine = cruises()
    assert (mine.sum(), (~mine).sum()) == (43, 54)
    x, y = year[mine] - CENTRE, value[mine]
    # the shortcut against really leaving each cruise out
    for name, ell in (("rbf", 0.2), ("periodic", 0.5), ("cubic", 2.0)):
        k = lambda a, b, name=name, ell=ell: KERNELS[name](a, b, ell)
        slow = [
            y[n] - KernelRidge(k, np.delete(x, n), np.delete(y, n), 0.1)(x[[n]])[0]
            for n in range(len(x))
        ]
        assert np.allclose(KernelRidge(k, x, y, 0.1).left_out, slow)
    # the rational quadratic is a mean of RBFs whose squared lengths differ
    r = np.linspace(-3, 3, 61)
    weight = np.random.default_rng(0).gamma(3, 1 / 3, 200_000)
    mean = np.array([np.exp(-0.5 * weight * d**2).mean() for d in r])
    assert abs(mean - KERNELS["rq"](r, np.zeros(1), 1.0, alpha=3)[:, 0]).max() < 5e-3
    # the periodic kernel is the RBF of two coordinates on a circle
    circle = np.column_stack([np.cos(2 * np.pi * r), np.sin(2 * np.pi * r)])
    apart = ((circle[:, None] - circle) ** 2).sum(-1)
    assert np.allclose(np.exp(-0.5 * apart / 0.5**2), KERNELS["periodic"](r, r, 0.5))
    # the linear and the cubic kernel are straight lines and cubics
    powers = np.column_stack([r**0, np.sqrt(3) * r, np.sqrt(3) * r**2, r**3])
    assert np.allclose(powers @ powers.T, KERNELS["cubic"](r, r, 1.0))
    print("fine")
