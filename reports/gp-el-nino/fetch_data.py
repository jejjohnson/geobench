"""The monthly Niño 3.4 index. Run by hand: the result is `data/`, kept by DVC.

    PYTHONPATH=../../src uvx --python 3.13 --with numpy,pyyaml python fetch_data.py

One public file, no login: NOAA's El Niño indices from the Extended Reconstructed Sea Surface Temperature, version 5 (Huang et
al. 2017), as anomalies from the average of 1991 to 2020. The file has no header. Its columns are the year, the month and
the regions Niño 3, 4, 3.4 and 1+2: the third one has the known peaks of Niño 3.4 (2.3 °C in December 1997, 2.6 °C in December 2015).
The file grows every month, and the newest values are still revised.
"""

from pathlib import Path

import numpy as np

from geobench.core.download import download


HERE = Path(__file__).parent
FILE = "https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.el_nino.dat"


if __name__ == "__main__":
    table = np.array(
        [row.split() for row in download(FILE).decode().splitlines()], float
    )
    year, month, index = table[:, 0].astype(int), table[:, 1].astype(int), table[:, 4]
    assert np.all(np.diff(12 * year + month) == 1) and np.isfinite(index).all()
    assert (
        index[(year == 1997) & (month == 12)] > 2
        and index[(year == 2015) & (month == 12)] > 2
    )
    (HERE / "data").mkdir(exist_ok=True)
    np.savez_compressed(HERE / "data/nino34.npz", year=year, month=month, index=index)
    print(len(index), "months, the last one", year[-1], month[-1], index[-1])
