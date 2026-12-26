"""The experiments of `configs/mapping` that take their settings from another one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml


CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "mapping"


def _experiment(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))


NEW, KEPT = _experiment("gulf_stream_2019"), _experiment("gulf_stream_2017")


@pytest.mark.parametrize("run", sorted(NEW["runs"]))
def test_2019_is_mapped_with_the_settings_of_2017(run: str) -> None:
    new, kept = (
        {key: value for key, value in each["runs"][run].items() if key != "wide"}
        for each in (NEW, KEPT)
    )
    assert new == kept
    wide, before = (each["runs"][run].get("wide", {}) for each in (NEW, KEPT))
    assert {k: v for k, v in wide.items() if k != "topography"} == {
        k: v for k, v in before.items() if k != "topography"
    }


def test_the_judge_of_2019_makes_no_map() -> None:
    judge = NEW["score"]["mission"]
    assert judge not in NEW["missions"]
    assert all("missions" not in run for run in NEW["runs"].values())
