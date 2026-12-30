"""The figures of tutorial 14.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:draw_gaussian_copula
"""

import json

import numpy as np
from boards import draw, network
from fit_gaussian_copula import CONFIG as FIT
from together import HERE, gaussian_too, gumbel_too

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "dial": "Two ways to be alike",
    "against": "Above the level where they agree",
    "apart": "Not only the distance",
    "crowds": "Many stations on one day",
    "tell": "One pair can't tell you",
}


def toy():
    """Both copulas at a row of correlations, with the same Kendall rank correlation."""
    q = np.array(FIT["toy"]["levels"])
    rho = np.round(np.arange(0.0, 0.99, 0.05), 2)
    theta = 2 ** (1 - 2 / np.pi * np.arcsin(rho))
    return dict(
        rho=rho.tolist(),
        levels=q.tolist(),
        gaussian=[np.round(gaussian_too(q, r), 4).tolist() for r in rho],
        gumbel=[np.round(gumbel_too(q, t), 4).tolist() for t in theta],
    )


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/gaussian_copula.json").read_text())
    data = (
        network()
        | fit
        | dict(
            toy=toy(), counted=FIT["counted"], many=FIT["many"], start=CONFIG["start"]
        )
    )
    draw("gaussian_copula", "iberia-gaussian-copula", FIGURES, data)
