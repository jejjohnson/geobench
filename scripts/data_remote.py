"""Point DVC at the Azure folder that the environment names.

This repository is public, so the names of the storage account, the container and the
folder stay out of it, as the token does. The container and the folder go into
``.dvc/config.local``, which git ignores; DVC reads the account and the token from the
environment by itself. ``pixi run data-push`` and ``pixi run data-pull`` run this first.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import cyclopts
from loguru import logger


REPOSITORY = Path(__file__).resolve().parent.parent
REMOTE = "azure"
CONTAINER = "AZURE_STORAGE_CONTAINER"
FOLDER = "AZURE_STORAGE_FOLDER"
# Without a token DVC tries every other Azure login in turn, for minutes.
REQUIRED = ("AZURE_STORAGE_ACCOUNT", "AZURE_STORAGE_SAS_TOKEN", CONTAINER, FOLDER)

app = cyclopts.App()


def remote_url(environment: Mapping[str, str]) -> str:
    """The address of this repository's data, ``geobench/dvc`` in the folder named.

    Raises:
        ValueError: If a variable is missing or empty; the message names each one.
    """
    missing = [name for name in REQUIRED if not environment.get(name, "").strip("/ ")]
    if missing:
        raise ValueError(f"set {', '.join(missing)} to reach the data on Azure")
    container, folder = (environment[name].strip("/ ") for name in (CONTAINER, FOLDER))
    return f"azure://{container}/{folder}/geobench/dvc"


@app.default
def write(repository: Path = REPOSITORY) -> None:
    """Write the remote into ``.dvc/config.local`` as DVC's default."""
    try:
        url = remote_url(os.environ)
    except ValueError as error:
        logger.error(error)
        raise SystemExit(1) from None
    command = ["dvc", "remote", "add", "--quiet", "--local", "--force", "--default"]
    subprocess.run([*command, REMOTE, url], cwd=repository, check=True)


if __name__ == "__main__":
    app()
