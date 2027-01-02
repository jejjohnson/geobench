"""The blind answer of tutorial 35.5 stays what it was before anyone read the meter."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
ANSWER = (
    "ddacffe0614235f62885993ce83fb290"  # md5 of fits/answer.json of commit d5f390eb
)


def test_the_blind_answer_is_frozen():
    lock = yaml.safe_load((ROOT / "reports/ftm-capstones/dvc.lock").read_text())
    outs = lock["stages"]["answer_scene"]["outs"]
    assert [o["md5"] for o in outs if o["path"] == "fits/answer.json"] == [ANSWER]
