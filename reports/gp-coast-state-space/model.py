"""A sea on a coast that steps through the days: three Gaussian processes as one Kalman filter.

The state of a day is the height of three seas, one below the other. The waves w travel up the coast by c km a day and
forget with memory τ_w; the second sea b stands still and forgets with τ_b:

    w(s, t + 1) = ρ_w w(s − c, t) + news,    A_w = ρ_w K_up K⁻¹,    Q_w = K − A_w K A_wᵀ.

Both have a Matérn-3/2 kernel along the coast and a height at every place. The third sea, u, is the water of each gauge
alone (its bay, its river): one number per gauge, that no other gauge sees. A gauge reads the sum of the three at its own
place, plus noise.
Sizes and noise are in cm, ranges in km, memories in days, the speed in km a day.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.linalg import block_diag, cho_factor, cho_solve

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
# NOAA's number of each gauge and its distance up the coast, from gauge to gauge, km
GAUGES = CONFIG["gauges"]
KM = np.array([km for _, km in GAUGES.values()], float)
WIDEST = CONFIG["widest"]  # km between two places of the state
FIRST_GUESS = CONFIG["first_guess"]  # fmt: skip
LAST_FIT_DAY = CONFIG["last_fit_day"]
SETTLED = CONFIG[
    "settled"
]  # cm², the change from a day to the next at which the covariance counts as settled


class Sea(NamedTuple):
    """The three seas as a state-space model: the first S numbers travel, all others only fade."""

    A: np.ndarray  # (S, S), the copy of the waves
    fade: np.ndarray  # (D - S,), what is left of the others after a day
    Q: np.ndarray  # (D, D)
    K: np.ndarray  # (D, D), the covariance of a day of which nothing is known
    at: np.ndarray  # (3, G) or (4, G), the numbers that each gauge reads the sum of
    noise: float


class Run(NamedTuple):
    """What the filter leaves behind; the covariances are stored once, as `P[which[t]]` for day t."""

    score: float
    means: np.ndarray  # (T, D), what was expected in the morning
    evenings: np.ndarray  # (T, D), after the readings
    P: list  # of the mornings
    P_evening: list
    V_inverse: list  # of the gauges that called in
    which: np.ndarray  # (T,)


def anomalies():
    """(days, gauges) in cm, NaN where a gauge was silent."""
    return pd.read_csv(HERE / "fits/anomalies.csv", index_col="date", parse_dates=True)


def places(gauges=KM):
    """The gauges, and enough places between them."""
    gaps = [
        np.linspace(a, b, int(np.ceil((b - a) / WIDEST)), endpoint=False)
        for a, b in zip(gauges, gauges[1:], strict=False)
    ]
    return np.append(np.concatenate(gaps), gauges[-1]) if gaps else gauges


def alike(here, there, reach):
    d = np.sqrt(3) * np.abs(here[:, None] - there[None, :]) / reach
    return (1 + d) * np.exp(-d)


def coast(theta, gauges=KM):
    s = places(gauges)
    K_w, K_b = (
        theta[f"{k}_size"] ** 2 * (alike(s, s, theta[f"{k}_range"]) + 1e-8 * np.eye(len(s)))
        for k in ("wave", "still")
    )  # fmt: skip
    upstream = theta["wave_size"] ** 2 * alike(
        s - theta["speed"], s, theta["wave_range"]
    )
    A = np.exp(-1 / theta["wave_memory"]) * np.linalg.solve(K_w, upstream.T).T
    if theta["speed"] == 0:
        A = np.exp(-1 / theta["wave_memory"]) * np.eye(len(s))
    S, G, place, still = (
        len(s),
        len(gauges),
        np.searchsorted(s, gauges),
        np.exp(-1 / theta["still_memory"]),
    )
    # one number per gauge for its own water, and one more if the gauges may drift
    alone = [k for k in ("own", "drift") if f"{k}_size" in theta]
    fades = np.concatenate(
        [
            np.full(S, still),
            *(np.full(G, np.exp(-1 / theta[f"{k}_memory"])) for k in alone),
        ]
    )
    K_rest = block_diag(K_b, *(theta[f"{k}_size"] ** 2 * np.eye(G) for k in alone))
    Q = block_diag(K_w - A @ K_w @ A.T, (1 - fades**2) * K_rest)
    return Sea(
        A=A,
        fade=fades,
        Q=(Q + Q.T) / 2,
        K=block_diag(K_w, K_rest),
        at=np.stack(
            [
                place,
                S + place,
                *(2 * S + G * i + np.arange(G) for i in range(len(alone))),
            ]
        ),
        noise=theta["noise"],
    )


def reading(sea):
    """(G, D): every gauge reads the sum of the seas."""
    return np.eye(len(sea.K))[sea.at].sum(axis=0)


def copy(sea, m):
    """The state one day later; m is (..., D)."""
    S = len(sea.A)
    return np.concatenate([m[..., :S] @ sea.A.T, sea.fade * m[..., S:]], axis=-1)


def copy_covariance(sea, P):
    S, half = len(sea.A), copy(sea, P)
    return np.concatenate([sea.A @ half[:S], sea.fade[:, None] * half[S:]]) + sea.Q


def filter(sea, y):
    """One walk through the days. Once the covariance has settled, it is not computed again until a gauge falls silent."""
    D, T = len(sea.K), len(y)
    seen = np.isfinite(y)
    m, P = np.zeros(D), sea.K
    mornings, evenings, which = np.empty((T, D)), np.empty((T, D)), np.empty(T, int)
    Ps, Ps_evening, Vs = [], [], []
    score, before, settled = 0.0, None, False
    for t in range(T):
        now = seen[t].tobytes()
        if not (settled and now == before):
            at = sea.at[:, seen[t]]
            PH = P[:, at].sum(axis=1)
            V = PH[at].sum(axis=0) + sea.noise**2 * np.eye(at.shape[1])
            factor = cho_factor(V)
            inverse = cho_solve(factor, np.eye(at.shape[1]))
            log_det = 2 * np.log(np.diag(factor[0])).sum() + at.shape[1] * np.log(
                2 * np.pi
            )
            gain = PH @ inverse
            after = P - gain @ PH.T
            Ps.append(P)
            Ps_evening.append(after)
            Vs.append(inverse)
            new = copy_covariance(sea, after)
            settled = now == before and np.abs(new - P).max() < SETTLED
            P, before = new, now
        surprise = y[t, seen[t]] - m[at].sum(axis=0)
        score -= 0.5 * (surprise @ inverse @ surprise + log_det)
        mornings[t], which[t] = m, len(Ps) - 1
        evenings[t] = m + gain @ surprise
        m = copy(sea, evenings[t])
    return Run(score, mornings, evenings, Ps, Ps_evening, Vs, which)


def slopes(sea, run, y):
    """What the score gains for a small change of A (all of the copy), Q and K, from one walk back over the surprises.

    With r and N the push of all later days on tomorrow's state, the three are Σ (r mᵀ − N A P), Σ (r rᵀ − N) / 2 over
    the days, m the smoothed state and P its covariance in the evening, and (r rᵀ − N) / 2 on the first morning.
    """
    D, S, H = len(sea.K), len(sea.A), reading(sea)
    A = block_diag(sea.A, np.diag(sea.fade))
    r, N, before, settled = np.zeros(D), np.zeros((D, D)), None, False
    rs, by_A, all_N, some_N = (
        np.empty((len(y), D)),
        np.zeros((D, D)),
        np.zeros((D, D)),
        np.zeros((D, D)),
    )
    for t in range(len(y) - 1, -1, -1):
        k, seen = run.which[t], np.isfinite(y[t])
        if k != before:
            if before is not None:
                by_A -= some_N @ A @ run.P_evening[before]
                all_N += some_N
            some_N = np.zeros((D, D))
            weigh = run.V_inverse[k] @ H[seen]
            more, L = (
                H[seen].T @ weigh,
                A - copy(sea, (run.P[k] @ H[seen].T @ weigh).T).T,
            )
            before, settled = k, False
        rs[t] = r
        some_N += N
        r = weigh.T @ (y[t, seen] - H[seen] @ run.means[t]) + L.T @ r
        if not settled:
            new = more + L.T @ N @ L
            settled, N = np.abs(new - N).max() < SETTLED * 1e-2, new
    by_A -= some_N @ A @ run.P_evening[before]
    all_N += some_N
    # smoothed evenings, m + P Aᵀ r
    push, m = rs @ A, run.evenings.copy()
    for k in np.unique(run.which):
        m[run.which == k] += push[run.which == k] @ run.P_evening[k]
    return by_A + rs.T @ m, (rs.T @ rs - all_N) / 2, (np.outer(r, r) - N) / 2


def ahead(sea, run, days, lead):
    """Forecasts for the readings 1 to `lead` days after each of `days`, with their error bars: twice (lead, days, G)."""
    m, H = run.evenings[days], reading(sea)
    said, bars, news = [], [], np.zeros_like(sea.K)
    for _ in range(lead):
        m, H, news = copy(sea, m), copy_rows(sea, H), copy_covariance(sea, news)
        known = np.stack([np.einsum("gd,de,ge->g", H, P, H) for P in run.P_evening])
        said.append(m[:, sea.at].sum(axis=1))
        fresh = news[sea.at, sea.at].sum(axis=0)
        bars.append(np.sqrt(known[run.which[days]] + fresh + sea.noise**2))
    return np.stack(said), np.stack(bars)


def copy_rows(sea, H):
    """H times the copy of one day."""
    S = len(sea.A)
    return np.concatenate([H[:, :S] @ sea.A, sea.fade * H[:, S:]], axis=1)


def surprises(sea, run, y):
    """For every day: v V⁻¹ v of the surprise v, the log-determinant of V, and the number of readings; (T, 3)."""
    out = np.empty((len(y), 3))
    for t, k in enumerate(run.which):
        seen = np.isfinite(y[t])
        v = y[t, seen] - run.means[t][sea.at[:, seen]].sum(axis=0)
        out[t] = (
            v @ run.V_inverse[k] @ v,
            -np.linalg.slogdet(run.V_inverse[k])[1],
            seen.sum(),
        )
    return out


def one_by_one(settings, y, job, axis):
    """`job(sea, run, y)` for each gauge with the settings that were fitted to it alone, put together along `axis`."""
    each = []
    for g, km in enumerate(KM):
        sea = coast(settings[f"alone{g}"]["settings"], np.array([km]))
        each.append(job(sea, filter(sea, y[:, [g]]), y[:, [g]]))
    return tuple(np.concatenate(part, axis=axis) for part in zip(*each, strict=True))


def walk_back(sea, run, y):
    """One walk back over the surprises (de Jong and Penzer, 1998). Every gauge has an offset of zero as an extra state.

    r[t] and N[t] say how much, and how surely, the readings from day t on would like to push the state of day t.
    They give the smoother, r[t][:D], and the gain of a jump, r[t][D:]. Returns r (T, D + G), the diagonal of N for the
    offsets (T, G), and the error bar of the two shared seas together at each place (T, S).
    """
    S, G, D, T = len(sea.A), sea.at.shape[1], len(sea.K), len(y)
    A = block_diag(sea.A, np.diag(sea.fade), np.eye(G))
    H = np.concatenate([reading(sea), np.eye(G)], axis=1)
    both = np.eye(D)[:S] + np.eye(D)[S : 2 * S]
    r, N = np.zeros(D + G), np.zeros((D + G, D + G))
    rs, ns, bars = np.empty((T, D + G)), np.empty((T, G)), np.empty((T, S))
    kept = {}
    for t in range(T - 1, -1, -1):
        seen, k = np.isfinite(y[t]), run.which[t]
        if k not in kept:
            weigh = run.V_inverse[k] @ H[seen]
            PH = np.concatenate([run.P[k] @ H[seen, :D].T, np.zeros((G, seen.sum()))])
            kept = {k: (weigh, H[seen].T @ weigh, A @ (np.eye(D + G) - PH @ weigh))}
        weigh, more, L = kept[k]
        r = weigh.T @ (y[t, seen] - H[seen, :D] @ run.means[t]) + L.T @ r
        N = more + L.T @ N @ L
        rs[t], ns[t] = r, np.diag(N)[D:]
        P = both @ run.P[k]
        bars[t] = np.sqrt(
            np.maximum(
                np.einsum("sd,sd->s", P, both)
                - np.einsum("sd,de,se->s", P, N[:D, :D], P),
                0,
            )
        )
    return rs, ns, bars


def smooth(sea, run, y):
    """The height of the two shared seas at every place and day, from all readings, and its error bar: twice (T, S)."""
    r, _, bars = walk_back(sea, run, y)
    S, D = len(sea.A), len(sea.K)
    m = run.means + np.stack(
        [run.P[k] @ v for k, v in zip(run.which, r[:, :D], strict=True)]
    )
    return m[:, :S] + m[:, S : 2 * S], bars


def jumps(sea, run, y, size=5.0):
    """The nats that a jump of N(0, size²) cm would gain, for every day and gauge, and how large it would be, cm."""
    r, n, _ = walk_back(sea, run, y)
    r = r[:, len(sea.K) :]
    return 0.5 * (r**2 / (n + size**-2) - np.log1p(size**2 * n)), r / (n + size**-2)
