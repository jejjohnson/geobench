"""The bench reads the knowledge base from the geostack submodule."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from geobench.kb import knowledge


REPOSITORY = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = REPOSITORY / "references" / "geoknowledge" / "kb"
SCENARIOS = REPOSITORY / "configs" / "scenarios"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if KNOWLEDGE_BASE.is_dir():
        return
    skip = pytest.mark.skip(
        reason="run git submodule update --init references/geoknowledge"
    )
    for item in items:
        if "tests/kb/" in str(item.path):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def knowledge_base() -> dict:
    """The entries, read once for the whole run: copy an entry before changing it."""
    return knowledge.load(KNOWLEDGE_BASE, SCENARIOS)


class MadeUpOcean:
    """`map_altimeters.py` in a folder of its own, with satellites over a made-up sea.

    The sea level anomaly is a wave of 4° that moves west, 10 cm high, over a mean
    topography that rises to the north. It needs the `mapping` environment.
    """

    #: The passes of `one` and `two` make maps; `judge` and `other` do not.
    MISSIONS = ("one", "two", "judge", "other")

    def __init__(self, folder: Path) -> None:
        path = REPOSITORY / "scripts" / "map_altimeters.py"
        spec = importlib.util.spec_from_file_location("map_altimeters", path)
        self.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.script)
        self.folder = folder
        self.script.RAW = self.script.MAPS = self.script.METRICS = folder
        # so that a test does not depend on what is committed
        self.script.commit = lambda: "made up"

    @staticmethod
    def level(time: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        days = (time - np.datetime64("2020-01-10", "ns")) / np.timedelta64(1, "D")
        west = np.radians(90.0) * (lon + 0.05 * days)
        return 0.1 * np.sin(west) * np.cos(np.radians(60.0) * lat)

    def fly(
        self, lon: list[float], lat: list[float], count: int, unseen=lambda lat: False
    ) -> None:
        """Write the passes of each satellite, and the mean topography."""
        rng = np.random.default_rng(0)
        for mission in self.MISSIONS:
            days = np.sort(rng.uniform(0.0, 20.0, count))
            time = np.datetime64("2020-01-01", "ns") + (8.64e13 * days).astype("m8[ns]")
            y, x = rng.uniform(*lat, count), rng.uniform(*lon, count)
            seen = ~np.broadcast_to(unseen(y), y.shape)
            xr.Dataset(
                {
                    "sla": ("time", self.level(time, y, x)[seen]),
                    "mdt": ("time", (0.01 * y)[seen]),
                    # files count from 0°
                    "longitude": ("time", (x % 360.0)[seen]),
                    "latitude": ("time", y[seen]),
                },
                {"time": time[seen]},
            ).to_netcdf(self.folder / f"{mission}.nc")
        rows = np.arange(np.floor(lat[0]) - 5, np.ceil(lat[1]) + 5.1, 0.5)
        columns = np.arange(np.floor(lon[0]) - 5, np.ceil(lon[1]) + 5.1, 0.5)
        mean = 0.01 * np.repeat(rows[:, None], columns.size, axis=1)
        places = {"lat": rows, "lon": columns}
        xr.Dataset({"mdt": (("lat", "lon"), mean)}, places).to_netcdf(
            self.folder / "mdt.nc"
        )
        self.settings = {
            "record": ".",
            "task": "reanalysis",
            "days": ["2020-01-10", "2020-01-11"],
            "box": {"lon": lon, "lat": lat},
            "passes": "{mission}.nc",
            "missions": ["one", "two"],
            "topography": {"file": "mdt.nc", "level": {"mdt": 1}},
            "score": {
                "mission": "judge",
                "box": {"lon": lon, "lat": lat},
                "level": {"sla": 1, "mdt": 1},
            },
        }

    def true_maps(self, settings: dict, run: dict, days) -> xr.DataArray:
        """What a method without an error maps, in place of `anomaly_maps`."""
        first, last = (np.datetime64(day, "D") for day in days)
        time = np.arange(first, last + 1).astype("M8[ns]")
        axes = {}
        for name in ("lat", "lon"):
            low, high, step = settings["grid"][name]
            axes[name] = low + step * np.arange(round((high - low) / step) + 1)
        level = self.level(time[:, None, None], axes["lat"][:, None], axes["lon"])
        return xr.DataArray(level, {"time": time, **axes}, ("time", "lat", "lon"))

    def make(self, settings: dict, run: str) -> xr.Dataset:
        """The maps of a run."""
        folder = self.folder / run
        self.script.make_maps(settings, run, folder)
        return self.script.read_maps(folder)


@pytest.fixture
def ocean(tmp_path: Path) -> MadeUpOcean:
    """A made-up sea, over which `fly` sends the satellites."""
    return MadeUpOcean(tmp_path)
