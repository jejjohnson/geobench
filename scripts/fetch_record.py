"""Download a real record the bench reads into ``data/raw/<record>/``.

The DVC stage ``record@<record>`` runs this. Each file is pinned by its sha256 in
``configs/records/<record>.yaml``, so a file changed at its source stops the run. A
file that grows every day at its source says which rows to ``keep``, and the pin is of
those rows, so that a new day changes nothing and a revised one stops the run.
A network of stations is one entry, whose address names the ``{station}`` to fill in.
"""

from __future__ import annotations

import datetime
import hashlib
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cyclopts
import yaml
from loguru import logger

from geobench.worlds.observers.drifters import kept_fixes
from geobench.worlds.observers.indices import kept_years
from geobench.worlds.observers.plumes import kept_sheet
from geobench.worlds.observers.station import kept_rows, kept_stations


REPOSITORY = Path(__file__).resolve().parent.parent
RECORDS = REPOSITORY / "configs" / "records"
RAW = REPOSITORY / "data" / "raw"

app = cyclopts.App(help="Download a real record and check it against its config.")


def download(url: str, tries: int = 4) -> bytes:
    """What an address answers, asked again when its server is busy."""
    for left in reversed(range(tries)):
        try:
            with urllib.request.urlopen(url, timeout=300) as answer:
                return answer.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            # a server that cuts out what is asked is busy now and then (5xx, or
            # silence); an address that is wrong (4xx) stays wrong
            wrong = isinstance(error, urllib.error.HTTPError) and error.code < 500
            if wrong or not left:
                raise
            time.sleep(5.0)
    raise AssertionError("unreachable: the last try returns or raises")


def _kept(content: bytes, keep: dict) -> bytes:
    if "years" in keep:
        return kept_years(content, *keep["years"])
    if "sheet" in keep:
        return kept_sheet(content, **keep)
    since = keep.get("since", datetime.date.min)
    return kept_rows(content, keep["elements"], keep["until"], since)


def _file(file: dict) -> tuple[str, bytes]:
    # what one entry of the config keeps, and the name to keep it under
    name = file.get("name") or Path(file["url"]).name
    keep = file.get("keep", {})
    if "{station}" in file["url"]:
        # one file per station: their kept rows go into one, in the config's order
        urls = [file["url"].format(station=name) for name in keep["stations"]]
        with ThreadPoolExecutor(max_workers=8) as pool:
            parts = list(pool.map(download, urls))
        content = b"".join(_kept(part, keep) for part in parts)
        name = "stations.csv"
    elif "chunks" in keep:
        # a store of many small files: the rows kept from the chunks named go into one
        content = kept_fixes(download, file["url"], **keep)
    elif "stations" in keep:
        content = kept_stations(download(file["url"]), keep["stations"])
    else:
        content = download(file["url"])
        if keep:
            content = _kept(content, keep)
            name = name.removesuffix(".gz")
    found = hashlib.sha256(content).hexdigest()
    if found != file["sha256"]:
        raise ValueError(f"{file['url']} has changed: its sha256 is {found}")
    return name, content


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
    # two at a time, since a server that cuts out a box takes its time over each
    with ThreadPoolExecutor(max_workers=2) as pool:
        for name, content in pool.map(_file, entry["files"]):
            (folder / name).write_bytes(content)
    logger.info(f"{len(entry['files'])} files in {folder.relative_to(REPOSITORY)}")


if __name__ == "__main__":
    app()
