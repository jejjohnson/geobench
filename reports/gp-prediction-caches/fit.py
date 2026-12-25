"""The settings, from January 2020: with and without an offset for every float. Nobody's corrections are used."""

import json
from multiprocessing import Pool

from model import FIT_MONTH, HERE, fit, load


def one(own):
    theta, value, tries = fit(load(FIT_MONTH), own)
    return dict(settings=theta, score=value, tries=tries)


if __name__ == "__main__":
    with Pool(2) as pool:
        out = dict(zip(("plain", "offset"), pool.map(one, (False, True)), strict=True))
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
