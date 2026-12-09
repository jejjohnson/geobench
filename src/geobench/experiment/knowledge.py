"""The one module that reads the knowledge base: its entries and the scenarios beside
them.
"""

from __future__ import annotations

from pathlib import Path

from geokb._src import entries
from geokb._src.entries import KnowledgeBase
from geokb._src.errors import EntryError


def load(root: str | Path, scenarios: str | Path) -> KnowledgeBase:
    """Read the knowledge base and add the scenarios to it.

    Args:
        root: The ``knowledge/kb`` folder of a geostack checkout, such as the
            submodule at ``references/geostack/knowledge/kb``.
        scenarios: The folder of scenario files, ``configs/scenarios``.

    Returns:
        Entries keyed by their ``id``, scenarios included.

    Raises:
        EntryError: If a scenario has the id of an entry of the knowledge base.

    Examples:
        >>> from pathlib import Path
        >>> repository = Path(__file__).resolve().parents[3]
        >>> knowledge_base = load(
        ...     repository / "references/geostack/knowledge/kb",
        ...     repository / "configs/scenarios",
        ... )  # doctest: +SKIP
        >>> knowledge_base["permian_point_source_v1"]["part"]  # doctest: +SKIP
        'scenario'
    """
    knowledge_base = entries.load(Path(root))
    found = entries.load(Path(scenarios))
    shared = sorted(set(knowledge_base) & set(found))
    if shared:
        raise EntryError(f"scenario ids already in the knowledge base: {shared}")
    return {**knowledge_base, **found}
