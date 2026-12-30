"""The figures of tutorial 14.4, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:draw_hot_and_dry
"""

import json

import numpy as np
from boards import draw, network
from fit_hot_and_dry import both_chance
from scipy.stats import norm
from together import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "summers": "Hot, dry, and both",
    "periods": "Both, or at least one",
    "map": "Where dry summers are hot",
    "warming": "The same lines in a warmer climate",
    "shares": "Spain, summer by summer",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/hot_and_dry.json").read_text())
    rho = np.round(np.arange(0, 0.991, 0.03), 2)
    ends = norm.ppf(1 - 1 / np.array(CONFIG["periods"]))
    joint = dict(
        rho=rho.tolist(),
        periods=CONFIG["periods"],
        both=[[round(both_chance(a, a, r), 5) for r in rho] for a in ends],
    )
    draw(
        "hot_and_dry",
        "iberia-hot-and-dry",
        FIGURES,
        network() | fit | dict(joint=joint),
    )
