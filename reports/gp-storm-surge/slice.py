"""One point of the coast and one storm that moves along it: the settings for the figure with two simulators."""

import json

import numpy as np
from model import fit_alone, fit_two
from storms import CONFIG as STORMS
from surge import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)

if __name__ == "__main__":
    with np.load(HERE / "fits/line.npz") as file:
        line = {k: file[k] for k in file.files if k.endswith(("place", "level"))}
    low, high = STORMS["place"]
    x = {
        k: (line[f"{k}_place"][:, None] - low) / (high - low)
        for k in ("fine", "coarse")
    }
    y = {k: line[f"{k}_level"][:, [CONFIG["point"]]] for k in x}
    few = np.linspace(0, len(x["fine"]) - 1, CONFIG["fine"]).round().astype(int)
    middle, spread = y["coarse"].mean(), y["coarse"].std()
    X, Y = (np.concatenate([a["coarse"], a["fine"][few]]) for a in (x, y))
    both = fit_two(
        X, (Y - middle) / spread, np.r_[np.zeros(len(x["coarse"])), np.ones(len(few))]
    )
    alone = fit_alone(
        x["fine"], (y["fine"] - middle) / spread
    )  # with every run, so that its lengths are the right ones
    km = lambda v: float(np.exp(v[0]) * (high - low))
    said = dict(
        middle=float(middle), spread=float(spread), noise=float(np.exp(both["noise"])), ratio=float(both["ratio"][0]), shift=[float(both["shift"][0]), float(both["rest_shift"][0])],
        length=km(both["length"]), size=float(np.exp(both["size"])), rest_length=km(both["rest_length"]), rest_size=float(np.exp(both["rest_size"])),
        alone=dict(length=km(alone["length"]), size=float(np.exp(alone["size"])), shift=float(alone["shift"][0])),
    )  # fmt: skip
    print(said)
    (HERE / "fits/slice.json").write_text(json.dumps(said))
