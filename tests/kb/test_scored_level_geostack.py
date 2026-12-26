"""What the scores read of a folder of maps."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("xrops.ocn")
pytest.importorskip("jax")


@pytest.fixture
def maps(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import map_altimeters

    yield map_altimeters
    sys.modules.pop("map_altimeters", None)


def test_the_judge_sees_the_variable_the_experiment_names(maps, tmp_path) -> None:
    days = np.array(["2017-01-01"], "M8[ns]")
    level = (("time", "lat", "lon"), np.full((1, 2, 2), 0.1))
    coords = {"time": days, "lat": [30.0, 31.0], "lon": [0.0, 1.0]}
    made = xr.Dataset({"sla": level, "ssh": (level[0], level[1] + 0.4)}, coords)
    made.to_netcdf(tmp_path / "2017-01.nc")

    assert float(maps.scored_level({"score": {"of": "sla"}}, tmp_path).max()) == 0.1
    assert float(maps.scored_level({}, tmp_path).max()) == 0.5


def test_an_experiment_without_a_topography_has_a_mean_of_zero(maps) -> None:
    like = xr.DataArray(np.ones((1, 2, 2)), dims=("time", "lat", "lon"))
    mean = maps.topography({"topography": None}, like)
    assert mean.dims == ("lat", "lon")
    assert not mean.any()
