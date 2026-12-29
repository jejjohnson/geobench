"""A file of the project's storage: where it is asked for, and what is missing."""

from __future__ import annotations

import pytest

from geobench.tutorials import storage


def test_a_file_is_asked_for_in_the_folder_of_the_environment(monkeypatch) -> None:
    for name, value in dict(
        ACCOUNT="one", CONTAINER="two/", FOLDER="/three/four", SAS_TOKEN="?key=5"
    ).items():
        monkeypatch.setenv(f"AZURE_STORAGE_{name}", value)
    monkeypatch.setattr(storage, "download", lambda url: url.encode())
    asked = b"https://one.blob.core.windows.net/two/three/four/a/b.parquet?key=5"
    assert storage.read_stored("a/b.parquet") == asked
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "?")
    monkeypatch.delenv("AZURE_STORAGE_FOLDER")
    with pytest.raises(ValueError, match="AZURE_STORAGE_FOLDER, AZURE_STORAGE_SAS"):
        storage.read_stored("a/b.parquet")
