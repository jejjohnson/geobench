"""The bench needs the knowledge base's entries, which live in geostack."""

from __future__ import annotations

import os

import pytest

from kbbench._src import loading


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if "GEOKB_ROOT" in os.environ:
        return
    skip = pytest.mark.skip(reason="set GEOKB_ROOT to geostack's knowledge/kb")
    for item in items:
        item.add_marker(skip)


@pytest.fixture(scope="module")
def knowledge_base() -> dict:
    return loading.load()
