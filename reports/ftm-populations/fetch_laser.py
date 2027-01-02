"""Downloads the laser survey of the Permian Basin, `data/laser_facilities.csv` and
`data/laser_sources.csv`: the rate of every facility and of every source that leaked. They are
in the supplement of Kunkel et al. (2023), CC BY 4.0. Not a stage: `data.dvc` holds them.
"""

import csv
import io
import zipfile

from machine import HERE

from geobench.core.download import download
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def inside(archive, name):
    """One file of an archive, by the end of its name."""
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        return files.read(next(n for n in files.namelist() if n.endswith(name)))


if __name__ == "__main__":
    tables = inside(download(CONFIG["supplement"]), CONFIG["archive"])
    (HERE / "data").mkdir(exist_ok=True)
    for name, file in CONFIG["tables"].items():
        rows = csv.DictReader(io.StringIO(inside(tables, file).decode()))
        rates = sorted((float(r[CONFIG["column"]]) for r in rows), reverse=True)
        with (HERE / f"data/laser_{name}.csv").open("w") as out:
            out.write("kg_per_hour\n" + "".join(f"{q}\n" for q in rates))
