"""Arrays as the apps of the docs read them: ``unpack`` in
``docs/apps/shared/engine.js`` undoes ``pack_field``."""

from __future__ import annotations

import base64
import zlib
from collections.abc import Sequence
from typing import Any

import numpy as np
from jaxtyping import Float


def pack_field(
    values: Float[np.ndarray, "*axes"], step: float, along: Sequence[int]
) -> dict[str, Any]:
    """An array as whole numbers of a step, compressed, 0 where a value is missing.

    q = round((v − low) / step) + 1, then differences along the axes, modulo 2¹⁶.

    Args:
        values: v, with NaN for a missing value.
        step: What one unit of q is worth. A value comes back right to half of it.
        along: How often to take differences along each axis; it changes the size only.

    Returns:
        A dict for JSON, with the numbers under ``packed`` in base64.

    Raises:
        ValueError: If the range of the values has more steps than 16 bits hold.

    Examples:
        >>> packed = pack_field(np.array([1.0, np.nan, 2.0]), 0.5, (0,))
        >>> packed["shape"], packed["low"]
        ([3], 1.0)
    """
    known = np.isfinite(values)
    low = float(np.floor(np.min(values[known]) / step) * step) if known.any() else 0.0
    whole = np.where(
        known, np.round((np.where(known, values, low) - low) / step) + 1, 0
    )
    if whole.max() > 65535:
        raise ValueError(f"a step of {step} is too small for 16 bits")
    whole = whole.astype(np.int64)
    for axis, times in enumerate(along):
        for _ in range(times):
            whole = np.diff(whole, axis=axis, prepend=0)
    whole = (whole + 32768) % 65536 - 32768
    # small whole numbers of either sign become small positive ones
    zigzag = np.where(whole < 0, -2 * whole - 1, 2 * whole).astype(np.uint16)
    # the low bytes first and then the high ones, which are nearly all 0
    halves = (zigzag & 255, zigzag >> 8)
    raw = b"".join(half.astype(np.uint8).tobytes() for half in halves)
    deflate = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    packed = deflate.compress(raw) + deflate.flush()
    return {
        "shape": list(values.shape),
        "step": step,
        "low": round(low, 10),
        "along": list(along),
        "packed": base64.b64encode(packed).decode(),
    }
