"""The sea at a deep-ocean recorder as a short state: the model, the filter, the way back and the alarm.

Every reading is 15 s after the last one. Heights are in cm, times in hours. The error bars of the filter do not
depend on the readings, so `sweep` runs once for all the recorders that hear the same readings.
"""

import os

from geobench.tutorials.settings import read_settings


os.environ.setdefault(
    "OMP_NUM_THREADS", "1"
)  # the matrices are 28 x 28: threads only get in the way
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve, expm


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
STEP = CONFIG["step"]  # hours
HOUR = CONFIG["hour"]  # readings
QUIET = (
    CONFIG["quiet_hours"] * HOUR
)  # 1 to 10 March 2011, for the settings and the false alarms
MISSING = np.iinfo(np.int32).min
PERIODS = CONFIG["periods"]  # M2, S2, N2, K1, O1, P1
WAVE_CM = CONFIG[
    "wave_cm"
]  # the usual size of a tide and of the level: only the first hours feel it
STATION = "46411"  # the recorder of the page: the settings are fitted here, and tested on the others
FIRST_GUESS = CONFIG["first_guess"]
FIRST_WAVE = CONFIG["first_wave"]
SHOCK, BIG = (
    CONFIG["shock"],
    CONFIG["big"],
)  # hours: 9 March 02:45:20, magnitude 7.3, and 11 March 05:46:24, magnitude 9.1
LOOK_BACK, SIZE, SIDED = (
    CONFIG["look_back"],
    CONFIG["size"],
    CONFIG["sided"],
)  # the alarm: readings (5 minutes), error bars, one-sidedness
OLDER = CONFIG["older"]  # after an alarm, start from the note of 10 minutes before


def readings():
    """The recorders and their readings: height in cm above the mean of the first ten days, NaN where missing."""
    file = np.load(HERE / "data/dart.npz")
    height = np.where(file["tenth_mm"] == MISSING, np.nan, file["tenth_mm"] / 100.0)
    return (
        list(file["station"]),
        height - np.nanmean(height[:, :QUIET], 1, keepdims=True),
        file["detided_cm"],
    )


def matern(size, memory):
    """Matern-3/2 as (height, speed): the drift matrix, what the kicks add, and the covariance at rest."""
    rate = np.sqrt(3) / memory
    drift = np.array([[0.0, 1.0], [-(rate**2), -2 * rate]])
    return (
        drift,
        np.diag([0.0, 4 * rate**3 * size**2]),
        np.diag([size**2, (rate * size) ** 2]),
    )


def sea(
    slow, memory, drift, noise, ripple=0.0, ripple_memory=0.0, wave=0.0, wave_memory=0.0
):
    """The sea as a state: six tides whose size and phase drift (4 numbers each), a level that drifts the same
    way (2) and a slow part (2); then, if they have a size, the ripples (2) and a tsunami (2).

    `H` reads the height off the state, and `tide` the height without the ripples and the tsunami."""
    F1, L1, P1 = matern(WAVE_CM, drift)
    turns = [
        2 * np.pi / period * np.array([[0.0, -1.0], [1.0, 0.0]]) for period in PERIODS
    ]
    hands = [
        (
            np.kron(F1, np.eye(2)) + np.kron(np.eye(2), turn),
            np.kron(L1, np.eye(2)),
            np.kron(P1, np.eye(2)),
        )
        for turn in turns
    ]
    fast = [
        matern(size, time)
        for size, time in ((ripple, ripple_memory), (wave, wave_memory))
        if size
    ]
    F, L, P = (
        block_diag(*parts)
        for parts in zip(*hands, (F1, L1, P1), matern(slow, memory), *fast, strict=True)
    )
    tide = np.array(
        [1.0, 0.0, 0.0, 0.0] * len(PERIODS) + [1.0, 0.0] * 2 + [0.0, 0.0] * len(fast)
    )
    H = np.array([1.0, 0.0, 0.0, 0.0] * len(PERIODS) + [1.0, 0.0] * (2 + len(fast)))
    return {"F": F, "L": L, "P": P, "H": H, "tide": tide, "R": noise**2}


def move(model, hours):
    """The rule and the kicks for any length of time."""
    D, F, P = len(model["H"]), model["F"], model["P"]
    A = expm(F * hours)
    if hours > 10 * STEP:
        return A, P - A @ P @ A.T
    # the kicks of one step are smaller than the rounding of P - A P Aᵀ, so get them on their own (Van Loan)
    Q = A @ expm(np.block([[-F, model["L"]], [np.zeros((D, D)), F.T]]) * hours)[:D, D:]
    return A, (Q + Q.T) / 2


def sweep(model, use, note=None, keep=False):
    """The part of the filter without readings: the gain and the variance of each surprise.

    `use` says where there is a reading. `note` is the covariance after the reading before the first one here."""
    A, Q = move(model, STEP)
    H, P = model["H"], note
    gains, S, notes = np.zeros((len(use), len(H))), np.zeros(len(use)), []
    for k, there in enumerate(use):
        before = P = model["P"] if P is None else A @ P @ A.T + Q
        PH = P @ H
        S[k] = H @ PH + model["R"]
        if there:
            gains[k] = PH / S[k]
            P = P - np.outer(gains[k], PH)
            P = (P + P.T) / 2
        if keep:
            notes.append((before, P))
    return {"gains": gains, "S": S, "P": P, "notes": notes}


def listen(model, plan, y, note=None):
    """The part with readings, for one recorder or many: the notes after each reading and the surprises before it.

    `note` is the mean after the reading before the first one here."""
    A, _ = move(model, STEP)
    y = np.nan_to_num(np.atleast_2d(y))
    means, surprise = np.zeros((*y.shape, len(model["H"]))), np.zeros(y.shape)
    m = None if note is None else np.atleast_2d(note)
    for k, gain in enumerate(plan["gains"]):
        m = np.zeros((len(y), len(gain))) if m is None else m @ A.T
        if gain.any():
            surprise[:, k] = y[:, k] - m @ model["H"]
            m = m + surprise[:, k, None] * gain
        means[:, k] = m
    return means, surprise


def score(model, plan, surprise, use):
    """The log evidence, from the surprises."""
    S = plan["S"][use]
    return -0.5 * (surprise[:, use] ** 2 / S + np.log(2 * np.pi * S)).sum(1)


def back(model, means, notes):
    """The way back (Rauch, Tung and Striebel): the tide and its error bar given all the readings."""
    A, _ = move(model, STEP)
    H = model["tide"]
    m, P = means[-1], notes[-1][1]
    out = [(H @ m, H @ P @ H)]
    for k in range(len(means) - 2, -1, -1):
        note, ahead = notes[k][1], notes[k + 1][0]
        J = cho_solve(cho_factor(ahead), A @ note).T
        m, P = means[k] + J @ (m - A @ means[k]), note + J @ (P - ahead) @ J.T
        P = (P + P.T) / 2
        out.append((H @ m, H @ P @ H))
    height, variance = np.array(out[::-1]).T
    return height, np.sqrt(np.maximum(variance, 0))


def alarm(e):
    """How large and how one-sided the last surprises are, and where it rings: (stations, N), in error bars."""

    def last(values):
        """The sum of the last LOOK_BACK values, and zero before there are enough."""
        total = np.cumsum(np.pad(values, ((0, 0), (1, 0))), 1)
        return np.pad(
            total[:, LOOK_BACK:] - total[:, :-LOOK_BACK], ((0, 0), (LOOK_BACK - 1, 0))
        )

    e = np.atleast_2d(e)
    total, squares = np.abs(last(e)), np.maximum(last(e**2), 1e-12)
    large, sided = total / np.sqrt(LOOK_BACK), total / np.sqrt(LOOK_BACK * squares)
    return large, sided, (large > SIZE) & (sided > SIDED)
