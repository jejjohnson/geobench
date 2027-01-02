"""The update of an ensemble Kalman filter in the space of its members: no covariance
of the state is ever written down."""

import numpy as np


def member_weights(
    members: np.ndarray, gap: np.ndarray, trust: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How to mix the members of an ensemble for the new mean and the new members.

    With Y the members' readings and R⁻¹ = diag(trust), for N members,

        P̃ = (Y R⁻¹ Yᵀ + (N − 1) I)⁻¹,   w = P̃ Y R⁻¹ d,   W = √(N − 1) P̃^(1/2)

    and for departures X of the state (one row a member) the mean moves by Xᵀ w and the
    departures become W X. This is the ensemble transform Kalman filter. For a local
    filter, call it once a place with the trust in far readings turned down.

    Args:
        members: what each member would read, less the members' mean, shape (N, M).
        gap: the readings less the forecast's mean, a row for each set of readings that
            the same ensemble serves, shape (S, M).
        trust: one over the variance of each reading's error, shape (M,).

    Returns:
        The weights w of the mean, shape (N, S), and W, shape (N, N).
    """
    count = len(members)
    side = members * trust
    value, vector = np.linalg.eigh(side @ members.T + (count - 1) * np.eye(count))
    inverse = (vector / value) @ vector.T
    root = (vector * np.sqrt((count - 1) / value)) @ vector.T
    return inverse @ (side @ gap.T), root


__all__ = ["member_weights"]
