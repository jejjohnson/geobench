"""The figures of tutorial 14.5, from the saved numbers and the library of surfaces."""

import numpy as np
from figures import draw, fit
from ground import load
from light import HERE
from surfaces import Simulator

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "mixer": "Make a pixel that never was",
    "curves": "How many real pixels do you need?",
    "starts": "Before the city, and after a corner of it",
}


if __name__ == "__main__":
    f = fit("pretrain")
    c = read_settings(HERE / "fit_pretrain.py")
    g = load(c["scene"])
    model = Simulator(g)
    s = np.load(HERE / "data/surfaces.npz")
    shown = {n: np.interp(model.nm, s["nm"], s["spectra"][i]) for n, i in CONFIG["surfaces"].items()}
    real = np.exp(np.quantile(g.ln[g.good][:, model.bands], [0.05, 0.5, 0.95], axis=0))
    water = np.linspace(*c["water"], 7)
    draw(
        "pretrain",
        "methane-pretrain",
        FIGURES,
        dict(
            nm=thin(model.nm, 5),
            feels=model.feels.tolist(),
            sun=thin(np.exp(model.sun)),
            air=thin(np.exp(model.air(water))),
            water=thin(water),
            shade=c["shade"],
            surfaces={n: thin(v, 3) for n, v in shown.items()},
            real=thin(real),
            rows=thin(f["rows"]),
            untouched=thin(f["untouched"]),
            made=c["made"],
        ),
    )
