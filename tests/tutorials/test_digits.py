"""Numbers for a page, with as many digits as count."""

from __future__ import annotations

import json

import numpy as np

from geobench.tutorials.digits import thin


def test_digits_are_counted_from_the_first_that_is_not_zero() -> None:
    assert thin([0.000123456, 123456.0], 3) == [0.000123, 123000.0]


def test_the_shape_stays_and_what_is_not_a_float_too() -> None:
    values = {"a": np.array([[1.23456, 2.0]]), "b": (7, "text", None, True)}
    assert thin(values) == {"a": [[1.235, 2.0]], "b": [7, "text", None, True]}


def test_what_is_not_finite_becomes_null() -> None:
    values = thin(np.array([np.nan, np.inf, np.float32(0.5)]))
    assert values == [None, None, 0.5]
    assert json.dumps(values, allow_nan=False) == "[null, null, 0.5]"
