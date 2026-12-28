"""The settings of a report's scripts, from its file in `configs/reports/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def read_settings(script: str | Path) -> dict[str, Any]:
    """The settings of one script of a report.

    ``reports/<report>/<script>.py`` has its settings in the section ``<script>`` of
    ``configs/reports/<report>.yaml``. A list comes back as a tuple, since nothing
    changes a setting while a report runs.

    Args:
        script: The path of the script, its ``__file__``.

    Returns:
        The settings, by name.

    Raises:
        FileNotFoundError: If the report has no file of settings.
        KeyError: If the file has no section for the script.

    Examples:
        >>> read_settings(__file__)["seed"]  # doctest: +SKIP
        0
    """
    path = Path(script).resolve()
    report = path.parent
    root = report.parent.parent
    file = root / "configs" / "reports" / f"{report.name}.yaml"
    sections = yaml.safe_load(file.read_text(encoding="utf-8"))
    if path.stem not in sections:
        raise KeyError(f"{file} has no section {path.stem!r}")
    return _as_tuples(sections[path.stem])


def _as_tuples(value: Any) -> Any:
    """The same value with every list as a tuple."""
    if isinstance(value, dict):
        return {key: _as_tuples(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return tuple(_as_tuples(inner) for inner in value)
    return value
