"""Download a real record the bench reads into ``data/raw/<record>/``.

The DVC stage ``record@<record>`` runs this. Each file is pinned by its sha256 in
``configs/records/<record>.yaml``, so a file changed at its source stops the run. A
file that grows every day at its source says which rows to ``keep``, and the pin is of
those rows, so that a new day changes nothing and a revised one stops the run.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import cyclopts
import yaml
from loguru import logger

from geobench.worlds.observers.station import kept_rows


REPOSITORY = Path(__file__).resolve().parent.parent
RECORDS = REPOSITORY / "configs" / "records"
RAW = REPOSITORY / "data" / "raw"

app = cyclopts.App(help="Download a real record and check it against its config.")


@app.default
def fetch(record: str) -> None:
    """Download every file of a record.

    Args:
        record: The record's id, the name of its file in ``configs/records``.

    Raises:
        ValueError: If a file is not the one the config pins.
    """
    entry = yaml.safe_load((RECORDS / f"{record}.yaml").read_text())
    folder = RAW / record
    folder.mkdir(parents=True, exist_ok=True)
    for file in entry["files"]:
        with urllib.request.urlopen(file["url"], timeout=60) as answer:
            content = answer.read()
        name = Path(file["url"]).name
        if "keep" in file:
            keep = file["keep"]
            content = kept_rows(content, keep["elements"], keep["until"])
            name = name.removesuffix(".gz")
        found = hashlib.sha256(content).hexdigest()
        if found != file["sha256"]:
            raise ValueError(f"{file['url']} has changed: its sha256 is {found}")
        (folder / name).write_bytes(content)
    logger.info(f"{len(entry['files'])} files in {folder.relative_to(REPOSITORY)}")


if __name__ == "__main__":
    app()
