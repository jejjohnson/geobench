"""Numbers for a page, no longer than they need to be."""

from __future__ import annotations

from typing import Any

import numpy as np


def thin(values: Any, digits: int = 4) -> Any:
    """Nested numbers with so many digits that count.

    Dictionaries stay dictionaries, and lists, tuples and arrays become lists. A float
    that isn't finite becomes None, because JSON has no word for it. Integers, text and
    the like stay as they are.
    """
    if isinstance(values, dict):
        return {k: thin(v, digits) for k, v in values.items()}
    if isinstance(values, list | tuple | np.ndarray):
        return [thin(v, digits) for v in values]
    if isinstance(values, float | np.floating):
        return float(f"{values:.{digits}g}") if np.isfinite(values) else None
    return values
