"""The oxygen isotopes of the ice core NGRIP. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

One public file, no login: the Greenland Ice Core Chronology 2005 over 60,000 years, with NGRIP's δ¹⁸O averaged over 20
years (Svensson et al. 2008), from NOAA's World Data Service for Paleoclimatology.
"""

from pathlib import Path

import numpy as np

from geobench.core.download import download


HERE = Path(__file__).parent
FILE = "https://www.ncei.noaa.gov/pub/data/paleo/icecore/greenland/summit/ngrip/gicc05-60ka-20yr.txt"


if __name__ == "__main__":
    text = download(FILE).decode("latin-1")
    table = np.array(
        [
            row.split()
            for row in text[text.index("Column 4") :].splitlines()[1:]
            if row.strip()
        ],
        float,
    )
    age, depth, isotopes, error = table.T
    assert np.all(np.diff(age) == 20) and age[-1] == 60_000
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(
        HERE / "data/ngrip.npz",
        age=age,
        depth=depth,
        isotopes=isotopes,
        counting_error=error,
    )
    print(len(age), "readings, each an average over 20 years")
