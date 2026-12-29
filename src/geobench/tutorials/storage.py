"""A file of the project's storage, for a report whose record is not public."""

from __future__ import annotations

import os

from geobench.core.download import download
from geobench.core.store import VARIABLES


def read_stored(path: str) -> bytes:
    """A file of the Azure folder that the environment names.

    Args:
        path: Where the file is, below ``AZURE_STORAGE_FOLDER``.

    Raises:
        ValueError: If a variable is missing or empty; the message names each one.
    """
    names = [f"AZURE_STORAGE_{part}" for part in VARIABLES]
    values = [os.environ.get(name, "").strip("/ ") for name in names]
    missing = [
        name for name, value in zip(names, values, strict=True) if not value.strip("?")
    ]
    if missing:
        raise ValueError(f"set {', '.join(missing)} to read the project's storage")
    account, container, folder, token = values
    host = f"https://{account}.blob.core.windows.net"
    return download(f"{host}/{container}/{folder}/{path}?{token.lstrip('?')}")
