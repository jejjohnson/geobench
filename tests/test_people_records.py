"""The readers of the influenza cases and of the blood samples, on a few rows."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.worlds.observers.influenza import read_weekly_cases
from geobench.worlds.observers.theophylline import read_blood_levels


CASES = """\ufeffMeldewoche\tRegion\tRegion_Id\tAltersgruppe\tFallzahl\tInzidenz
2022-W51\tDeutschland\t00\t00+\t30\t3.0
2022-W52\tDeutschland\t00\t00+\t9\t0.9
2023-W01\tDeutschland\t00\t00+\t5\t0.5
2022-W51\tBremen\t04\t00+\t20\t4.0
2022-W51\tBremen\t04\t60+\t15\t9.0
2023-W01\tBremen\t04\t00+\t5\t1.0
"""


def test_a_week_without_a_row_has_no_cases(tmp_path):
    path = tmp_path / "cases.tsv"
    path.write_text(CASES, encoding="utf-8")
    states = read_weekly_cases(path)
    assert list(states) == ["Bremen"]
    np.testing.assert_array_equal(states["Bremen"].cases, [20, 0, 5])
    assert states["Bremen"].people == pytest.approx(500_000)
    # from week 52 of one year to week 20 of the next
    np.testing.assert_array_equal(states["Bremen"].winter(2022, 52, 20), [0, 5])


def test_each_person_has_a_dose_and_samples_in_order(tmp_path):
    path = tmp_path / "theoph.csv"
    rows = ["2,2,72.4,4.4,1,8.3", "1,2,72.4,4.4,0,0", "3,1,80,4.0,0.5,2.5"]
    path.write_text("\n".join(["rownames,Subject,Wt,Dose,Time,conc", *rows]))
    first, second = read_blood_levels(path)
    assert (first.person, first.dose, second.person) == (1, 4.0, 2)
    np.testing.assert_array_equal(second.hours, [0, 1])
    np.testing.assert_array_equal(second.levels, [0, 8.3])
