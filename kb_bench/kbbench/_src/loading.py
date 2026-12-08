"""Loading the knowledge base together with the scenarios kept in this folder."""

from __future__ import annotations

import os
from pathlib import Path

from geokb._src import entries
from geokb._src.errors import EntryError


SCENARIOS = Path(__file__).resolve().parent.parent.parent / "scenarios"


def knowledge_base_root(root: Path | None = None) -> Path:
    """Where the knowledge base's entries are: ``root``, else ``$GEOKB_ROOT``.

    Raises:
        EntryError: If neither is given.
    """
    if root is not None:
        return root
    if "GEOKB_ROOT" not in os.environ:
        raise EntryError("set GEOKB_ROOT to the knowledge/kb folder of geostack")
    return Path(os.environ["GEOKB_ROOT"])


def load(root: Path | None = None) -> entries.KnowledgeBase:
    """Read the knowledge base and add this folder's scenarios to it.

    Args:
        root: The ``knowledge/kb`` folder of a geostack checkout. Read from the
            environment variable ``GEOKB_ROOT`` when not given.

    Returns:
        Entries keyed by their ``id``, scenarios included.

    Raises:
        EntryError: If a scenario has the id of an entry of the knowledge base.
    """
    knowledge_base = entries.load(knowledge_base_root(root))
    scenarios = entries.load(SCENARIOS)
    shared = sorted(set(knowledge_base) & set(scenarios))
    if shared:
        raise EntryError(f"scenario ids already in the knowledge base: {shared}")
    return {**knowledge_base, **scenarios}
