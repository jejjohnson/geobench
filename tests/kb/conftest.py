"""The bench reads the knowledge base from the geostack submodule."""

from __future__ import annotations

from pathlib import Path

import pytest

from geobench.experiment import knowledge


REPOSITORY = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = REPOSITORY / "references" / "geostack" / "knowledge" / "kb"
SCENARIOS = REPOSITORY / "configs" / "scenarios"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if KNOWLEDGE_BASE.is_dir():
        return
    skip = pytest.mark.skip(
        reason="run git submodule update --init references/geostack"
    )
    for item in items:
        if "tests/kb/" in str(item.path):
            item.add_marker(skip)


@pytest.fixture(scope="module")
def knowledge_base() -> dict:
    return knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
