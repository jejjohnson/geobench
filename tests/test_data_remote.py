"""The DVC remote is built from the environment, and a missing name is an error."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "data_remote.py"
if not SCRIPT.is_file():
    # A built distribution ships tests/ without the repository root.
    pytest.skip("scripts/data_remote.py is not present", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("data_remote", SCRIPT)
assert _spec is not None and _spec.loader is not None
data_remote = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data_remote)

ENVIRONMENT = {
    "AZURE_STORAGE_ACCOUNT": "account",
    "AZURE_STORAGE_SAS_TOKEN": "sp=rwl",
    "AZURE_STORAGE_CONTAINER": "box",
    "AZURE_STORAGE_FOLDER": "someone/personal",
}


@pytest.mark.parametrize("folder", ["someone/personal", "/someone/personal/"])
def test_the_data_sits_in_its_own_folder(folder: str) -> None:
    environment = ENVIRONMENT | {"AZURE_STORAGE_FOLDER": folder}
    url = data_remote.remote_url(environment)
    assert url == "azure://box/someone/personal/geobench/dvc"


@pytest.mark.parametrize("name", sorted(ENVIRONMENT))
@pytest.mark.parametrize("value", [None, "", "/"])
def test_a_missing_name_is_an_error(name: str, value: str | None) -> None:
    environment = {key: text for key, text in ENVIRONMENT.items() if key != name}
    if value is not None:
        environment[name] = value
    with pytest.raises(ValueError, match=name):
        data_remote.remote_url(environment)


def test_the_remote_stays_out_of_the_committed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".dvc").mkdir()
    (tmp_path / ".dvc" / "config").write_text("[core]\n    no_scm = true\n")
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    data_remote.write(tmp_path)
    local = (tmp_path / ".dvc" / "config.local").read_text()
    assert "azure://box/someone/personal/geobench/dvc" in local
    assert "sp=rwl" not in local
    assert "azure" not in (tmp_path / ".dvc" / "config").read_text()
