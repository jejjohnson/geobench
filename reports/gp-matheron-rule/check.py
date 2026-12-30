"""Compare `model.py` with dense formulas. Prints the largest differences.

pixi run python reports/gp-matheron-rule/check.py
"""

import numpy as np
from model import NX, NY, SEEN, START, Rule, between, score, sill, steps

from geobench.tutorials.kernels import matern


STEP, THETA = steps(-9.6), dict(START)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    y = 300 * rng.normal(size=len(SEEN))
    r = between(SEEN, SEEN, STEP)
    some = np.arange(0, NX * NY, 37)  # 312 places spread over the map
    for nu in (0.5, 1.5, 2.5):
        theta = np.array(list(THETA.values()))
        A = THETA["size"] ** 2 * matern(r, THETA["reach"], nu) + THETA[
            "noise"
        ] ** 2 * np.eye(len(y))
        rule = Rule(THETA, STEP, nu)
        value, slope = score(theta, y, r, nu)
        dense = -0.5 * (
            y @ np.linalg.solve(A, y)
            + np.linalg.slogdet(A)[1]
            + len(y) * np.log(2 * np.pi)
        )
        by_hand = [
            (
                score(theta * np.exp(h), y, r, nu)[0]
                - score(theta * np.exp(-h), y, r, nu)[0]
            )
            / 2e-4
            for h in 1e-4 * np.eye(3)
        ]
        C, K = (
            rule.cross(some),
            THETA["size"] ** 2 * matern(between(some, some, STEP), THETA["reach"], nu),
        )
        G = np.linalg.solve(A, C.T).T
        after = K - G @ C.T
        # f = [I, -G] [f₀, y₀] + G y: the covariance of f from the one of the pair
        pair, take = np.block([[K, C], [C.T, A]]), np.hstack([np.eye(len(some)), -G])
        out = dict(
            score=abs(value - dense) / abs(dense),
            slope=np.abs(slope / by_hand - 1).max(),
            best=np.abs(rule.best(y).ravel()[some] - G @ y).max() / THETA["size"],
            bars=np.abs(rule.bars().ravel()[some] ** 2 - np.diag(after)).max()
            / THETA["size"] ** 2,
            covariance=np.abs(take @ pair @ take.T - after).max() / THETA["size"] ** 2,
            torus=np.abs(
                rule.first[:NY, :NX].ravel()
                - THETA["size"] ** 2
                * matern(
                    between(np.arange(NX * NY), np.array([0]), STEP), THETA["reach"], nu
                )[:, 0]
            ).max()
            / THETA["size"] ** 2,
            lost=rule.lost,
        )
        print(f"Matérn-{2 * nu:.0f}/2", {k: f"{v:.1e}" for k, v in out.items()})
        assert (
            max(v for k, v in out.items() if k not in ("slope", "best", "lost")) < 1e-9
            and out["slope"] < 1e-5
        )
        assert (
            out["best"] < 1e-3 and out["lost"] < 1e-3
        )  # both from the waves with a negative variance
        f = np.stack([rule.sample(y, rng).ravel()[some] for _ in range(4000)])
        ratio = f.std(axis=0) / np.sqrt(np.diag(after))
        print(
            "   4,000 samples: spread over the exact one",
            ratio.mean().round(4),
            "largest error of the mean",
            (np.abs(f.mean(axis=0) - G @ y) / np.sqrt(np.diag(after) / 4000))
            .max()
            .round(2),
            "of its standard errors",
        )
        assert abs(ratio.mean() - 1) < 0.01
    # the sill of a valley with a known pass
    rows, columns = np.mgrid[:NY, :NX]
    valley = (
        5000.0 - 19.7 * np.abs(columns - 40.1) - 300 * np.exp(-((rows - 60) ** 2) / 50)
    )
    depth, place = sill(valley)
    assert abs(depth - 4698.03) < 1e-9 and place == (60, 40), (depth, place)
