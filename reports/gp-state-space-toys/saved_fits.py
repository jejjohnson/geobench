"""Predict from the saved fits with numpy and scipy alone: no JAX, no pyrox and no refit.

    from saved_fits import load, predict_latent
    fit = load("fits/transport.all.0.npz")
    mean, variance = predict_latent(fit, times)  # any sorted times, in the unit of fit["times"]

`mean` and `variance` are of the latent function f. The likelihood turns f into a
prediction: exp(f) is a rate, 1 / (1 + exp(-f)) a probability, and f the location of the
GEV, whose settings are fit["scale"] and fit["shape"]. On the series' own time axis the
answer is already stored, as fit["latent_mean"] and fit["latent_variance"].
"""

import numpy as np
from scipy.linalg import expm


def load(path):
    with np.load(path) as stored:
        return {name: stored[name] for name in stored.files}


def predict_latent(fit, times, output=None):
    """A Kalman filter and a Rauch-Tung-Striebel smoother over the readings and `times`.

    Each reading enters as its Gaussian site: a value `site_value` with noise variance
    1 / `site_precision`. A precision of zero is a day that was hidden or not measured.
    `output` picks a part of a kernel that is a sum: a row of weights on the state, in
    place of fit["H"].
    """
    F, H, P_inf, level = fit["F"], fit["H"][0], fit["P_inf"], float(fit["mean_level"])
    seen_as = H if output is None else np.asarray(output, float)
    kept = fit["site_precision"] > 0
    t = np.concatenate([fit["times"][kept], times])
    value = np.concatenate([fit["site_value"][kept] - level, np.zeros(len(times))])
    precision = np.concatenate([fit["site_precision"][kept], np.zeros(len(times))])
    order = np.argsort(t, kind="stable")
    t, value, precision = t[order], value[order], precision[order]

    step = {}  # one transition per distinct gap
    m, P = np.zeros(len(F)), P_inf
    before, after, moves = [], [], []
    for k, gap in enumerate(np.diff(t, prepend=t[0]).round(9)):
        if gap not in step:
            A = expm(F * gap)
            step[gap] = A, P_inf - A @ P_inf @ A.T
        A, Q = step[gap]
        m, P = A @ m, A @ P @ A.T + Q
        before.append((m, P)), moves.append(A)
        if precision[k] > 0:
            gain = P @ H / (H @ P @ H + 1.0 / precision[k])
            m, P = m + gain * (value[k] - H @ m), P - np.outer(gain, H @ P)
        after.append((m, P))
    mean, variance = np.empty(len(t)), np.empty(len(t))
    for k in reversed(range(len(t))):
        if k < len(t) - 1:
            (m0, P0), (m1, P1) = after[k], before[k + 1]
            back = np.linalg.lstsq(P1, moves[k + 1] @ P0, rcond=1e-12)[0].T
            m, P = m0 + back @ (m - m1), P0 + back @ (P - P1) @ back.T
        mean[k], variance[k] = level + seen_as @ m, seen_as @ P @ seen_as
    back_to_input = np.argsort(order, kind="stable")[kept.sum() :]
    return mean[back_to_input], np.maximum(variance[back_to_input], 0.0)
