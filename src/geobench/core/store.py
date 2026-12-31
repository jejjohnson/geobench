"""Copies of a run on Azure, in the folder that the environment names."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


#: The variables that name the folder. This repository is public: their values stay out.
VARIABLES = ("ACCOUNT", "CONTAINER", "FOLDER", "SAS_TOKEN")


def _study_folder(study: str) -> tuple[Any, str]:
    """The file system of Azure, and the path of a study in it."""
    # only the environments that store results have it
    import adlfs

    names = {name: os.environ.get(f"AZURE_STORAGE_{name}", "") for name in VARIABLES}
    names = {name: value.strip("/ ") for name, value in names.items()}
    missing = [f"AZURE_STORAGE_{name}" for name, value in names.items() if not value]
    if missing:
        raise ValueError(f"set {', '.join(missing)} to store results on Azure")
    parts = study.split("/")
    if not all(parts) or ".." in parts:
        raise ValueError(f"not a folder of geobench/browse: {study!r}")
    azure = adlfs.AzureBlobFileSystem(
        account_name=names["ACCOUNT"], sas_token=names["SAS_TOKEN"]
    )
    root = f"{names['CONTAINER']}/{names['FOLDER']}/geobench/browse/{study}"
    return azure, root


def store_folder(folder: str | Path, study: str) -> list[str]:
    """Copy the files of a folder that are new or have changed to ``geobench/browse``.

    A file counts as changed when it has another size, or was changed here after it was
    stored. Nothing is deleted.

    Args:
        folder: The folder, with its subfolders. Files that end in ``.partial`` are
            still being written and are left out.
        study: Where it goes under ``geobench/browse``, such as ``study/runs/run``.

    Returns:
        The names of the files that were copied, relative to the folder.

    Raises:
        ValueError: If a variable is missing, or the study leaves its folder.
        OSError: If a copy does not have the size of its file.
    """
    azure, root = _study_folder(study)
    # several processes may store at once, so the listing is never an old one
    azure.invalidate_cache()
    stored = azure.find(root, detail=True)
    copied = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        if path.suffix == ".partial":
            continue
        name = path.relative_to(folder).as_posix()
        held = stored.get(f"{root}/{name}")
        state = path.stat()
        if (
            held is not None
            and held["size"] == state.st_size
            and held["last_modified"].timestamp() >= state.st_mtime
        ):
            continue
        azure.put_file(str(path), f"{root}/{name}", overwrite=True)
        if azure.info(f"{root}/{name}", refresh=True)["size"] != state.st_size:
            raise OSError(f"{name} was not stored in full")
        copied.append(name)
    return copied


def fetch_folder(study: str, folder: str | Path) -> list[str]:
    """Copy the files of a study that are not here yet from ``geobench/browse``.

    A file that is here already is kept as it is, also when the stored one differs.

    Args:
        study: Where the files are under ``geobench/browse``, as in `store_folder`.
        folder: Where they go. It is made if there is something to fetch.

    Returns:
        The names of the files that were copied, relative to the folder.

    Raises:
        ValueError: If a variable is missing, or the study leaves its folder.
        OSError: If a copy does not have the size of its file.
    """
    azure, root = _study_folder(study)
    azure.invalidate_cache()
    copied = []
    for path, stored in sorted(azure.find(root, detail=True).items()):
        name = path.removeprefix(f"{root}/")
        here = Path(folder) / name
        if here.exists():
            continue
        here.parent.mkdir(parents=True, exist_ok=True)
        # a copy that is stopped leaves no half file behind
        partial = here.with_name(f"{here.name}.partial")
        azure.get_file(path, str(partial))
        if partial.stat().st_size != stored["size"]:
            raise OSError(f"{name} was not fetched in full")
        partial.replace(here)
        copied.append(name)
    return copied
