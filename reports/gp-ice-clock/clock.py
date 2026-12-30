"""Is there a clock in the ice? Red noise with and without a wave of a fixed period, asked with the evidence and with
leave-one-out.

A wave is a cos(2πt/P) + b sin(2πt/P), with a, b ~ N(0, w²). It adds two columns to the covariance, so its evidence and its
leave-one-out predictions come from the inverse without the wave and a 2 × 2 matrix, for each period P and width w.
"""

import json

import jax.numpy as jnp
import numpy as np
from ice import HERE, SPAN, readings
from model import covariance, evidence, fit, left_out, log_density
from scipy.optimize import minimize
from scipy.special import logsumexp

from geobench.tutorials.kernels import yearly_waves
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PERIODS = np.geomspace(*CONFIG["periods"])


def wave(t, period):
    """Its cosine and its sine."""
    return yearly_waves(np.asarray(t) / period, pairs=1)[:, 1:]


class Gains:
    """What a wave adds to both scores, for records of the same places and settings: `Y` has a record in each column."""

    def __init__(self, A, Y):
        self.P = np.linalg.inv(A)
        self.a, self.p = self.P @ Y, np.diag(self.P)[:, None]
        self.without = self.left_out(self.a, self.p)

    @staticmethod
    def left_out(a, p):
        """Σ_n log N(y_n | all others), from a = A⁻¹ y and p = diag A⁻¹."""
        return 0.5 * (np.log(p / (2 * np.pi)) - a**2 / p).sum(0)

    def __call__(self, H, width):
        PH, b = self.P @ H, H.T @ self.a
        small = np.eye(2) + width**2 * H.T @ PH
        M = width**2 * np.linalg.inv(small)
        with_evidence = 0.5 * (b * (M @ b)).sum(0) - 0.5 * np.linalg.slogdet(small)[1]
        a, p = (
            self.a - PH @ (M @ b),
            self.p - np.einsum("ij,jk,ik->i", PH, M, PH)[:, None],
        )
        return with_evidence, self.left_out(a, p) - self.without


def scan(first, last):
    """Red noise is fitted, then each period and width is tried with these settings."""
    t, y = readings(first, last)
    y = y - y.mean()
    s, total = fit("evidence", "rough", t, y)
    A = covariance("rough", s, jnp.asarray(t))
    gains = Gains(np.asarray(A), y[:, None])
    table = np.array(
        [
            [[g[0] for g in gains(wave(t, p), w)] for p in PERIODS]
            for w in CONFIG["widths"]
        ]
    )  # width, period, score
    # HᵀA⁻¹H (three numbers) and HᵀA⁻¹y (two): the evidence for any width follows from them
    products = [
        [*(H.T @ gains.P @ H)[[0, 0, 1], [0, 1, 1]], *(H.T @ gains.a)[:, 0]]
        for H in (wave(t, p) for p in (*PERIODS, CONFIG["claimed"]))
    ]
    claimed = np.array(
        [[g[0] for g in gains(wave(t, CONFIG["claimed"]), w)] for w in CONFIG["widths"]]
    )
    off, var = left_out(A, jnp.asarray(y))
    return dict(
        settings=dict(zip(("size", "reach", "noise"), np.exp(s).tolist(), strict=True)), readings=len(t), evidence=total,
        one=float(log_density(off, var).sum()), periods=PERIODS.tolist(), widths=CONFIG["widths"], gains=table.round(4).tolist(),
        products=np.round(products[:-1], 5).tolist(), claimed_product=np.round(products[-1], 5).tolist(), claimed=claimed.round(4).tolist(), any_period=(logsumexp(table[..., 0], axis=1) - np.log(len(PERIODS))).round(4).tolist(),
    )  # fmt: skip


def refitted(period):
    """The gain of the evidence if the settings of the red noise are fitted again, together with the wave."""
    t, y = readings()
    y, H = jnp.asarray(y - y.mean()), jnp.asarray(CONFIG["width"] * wave(t, period))
    s, total = fit("evidence", "rough", t, y)
    loss = lambda s: (
        -float(
            evidence(covariance("rough", jnp.asarray(s), jnp.asarray(t)) + H @ H.T, y)
        )
    )
    return -minimize(loss, s, method="Nelder-Mead", options=CONFIG["again"]).fun - total


if __name__ == "__main__":
    main, whole = scan(*SPAN), scan(*CONFIG["whole"])
    k = CONFIG["widths"].index(CONFIG["width"])
    best = main["periods"][int(np.argmax(np.array(main["gains"])[k, :, 0]))]
    again = {
        "claimed": float(refitted(CONFIG["claimed"])),
        "best": float(refitted(best)),
    }
    for name, r in (("the span", main), ("the whole ice age", whole)):
        G = np.array(r["gains"])[k]
        print(
            name,
            r["readings"],
            {n: round(v, 3) for n, v in r["settings"].items()},
            "evidence",
            round(r["evidence"], 1),
            "leave-one-out",
            round(r["one"], 1),
        )
        print(
            "  claimed",
            r["claimed"][k],
            "| best evidence",
            G[:, 0].max(),
            "at",
            PERIODS[G[:, 0].argmax()].round(3),
            "| best leave-one-out",
            G[:, 1].max(),
            "at",
            PERIODS[G[:, 1].argmax()].round(3),
            "| any period",
            r["any_period"][k],
        )
    print(
        "claimed, by width",
        dict(zip(CONFIG["widths"], main["claimed"], strict=True)),
        "settings fitted again",
        again,
    )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/clock.json").write_text(
        json.dumps(dict(span=main, whole=whole, best=best, refitted=again))
    )
