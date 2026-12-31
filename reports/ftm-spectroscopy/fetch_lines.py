"""The lines of five gases from HITRAN, as HITRAN writes them, 160 characters a line, and the continuum of water from MT_CKD.

PYTHONPATH=../../src uv run python fetch_lines.py
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import hapi
from radtrax.spectroscopy.hitran import GasConfig, fetch_hitran_data
from radtrax.spectroscopy.hitran.config import ATMOSPHERIC_GASES

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
ASKED = read_settings(__file__)


def fetch_continuum(repository, tag, files):
    """MT_CKD's coefficients with their licence, which has to stay beside them."""
    into = HERE / "continuum"
    into.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        clone = ["git", "clone", "-q", "--depth", "1", "--branch", tag]
        subprocess.run([*clone, repository, "code"], cwd=folder, check=True)
        for file in files:
            path = Path(folder) / "code" / file
            shutil.copy(path, into / path.name)


if __name__ == "__main__":
    hapi.VARIABLES["GLOBAL_HOST"] = ASKED["server"]
    low, high = ASKED["range"]
    for gas in ASKED["gases"]:
        number = ATMOSPHERIC_GASES[gas].molecule_id
        fetch_hitran_data(GasConfig(gas, number, low, high), HERE / "lines")
        records = (HERE / "lines" / f"{gas}.data").read_text().splitlines()
        print(gas, len(records), "lines")
    fetch_continuum(**ASKED["continuum"])
