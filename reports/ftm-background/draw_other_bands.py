"""The figures of tutorial 14.2, from the saved numbers."""

import numpy as np
from figures import draw, fit, full, gas_map, grid, picture
from ground import linear, load

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "cloud": "A methane band, guessed from the other bands",
    "sweep": "More patterns, less left over",
    "sure": "The fields, the false gas and the error bar",
    "honest": "What the error bar says, and what is true",
    "eaten": "Patterns of all bands draw the plume too",
}


if __name__ == "__main__":
    f, m = fit("bands"), grid("bands")
    g = load(read_settings(__file__.replace("draw_other_bands", "fit_bands"))["scene"])
    band = int(np.argmin(np.abs(g.nm[g.feels] - CONFIG["band"])))
    some = np.random.default_rng(CONFIG["seed"]).permutation(np.flatnonzero(g.good.ravel()))[: CONFIG["dots"]]
    take = lambda a: a.reshape(-1, a.shape[-1])[some, band]
    truth = take(g.y)
    middle = np.median(truth)
    one = int(np.argmin(np.abs(g.nm[g.free] - CONFIG["one"])))
    single = lambda x, y, new: np.polynomial.Polynomial.fit(x[:, one], y[:, band], 1)(new[:, one])[:, None].repeat(y.shape[1], 1)
    guesses = {"one band": g.hide(single), **{f"{k} patterns": g.hide(linear(k)) for k in CONFIG["patterns"]}}
    strengths = np.linspace(0, 5000, 11)
    draw(
        "other_bands",
        "methane-other-bands",
        FIGURES,
        dict(
            size=[g.good.shape[1], g.good.shape[0]],
            band=float(g.nm[g.feels][band]),
            one=float(g.nm[g.free][one]),
            truth=thin(100 * (truth - middle), 4),
            guess={n: thin(100 * (take(v) - middle), 4) for n, v in guesses.items()},
            strengths=strengths.tolist(),
            shadow=thin(100 * g.shadow(strengths)[:, band]),
            sweep=thin(f["sweep"], 5),
            ways={n: thin({k: v for k, v in w.items() if k != "by_band"}) for n, w in f["ways"].items()},
            noise=float(np.sqrt(np.mean(np.square(f["noise"])))),
            rgb=picture(g.rgb),
            gas=gas_map(full(g.good, m["gas"])),
            sure=gas_map(full(g.good, m["sure"])),
            bins=thin(f["bins"]),
            flat=thin(f["flat"]),
            inside=[f["inside"], f["flat_inside"]],
            eaten=thin(f["eaten"]),
            dirty=read_settings(__file__.replace("draw_other_bands", "fit_bands"))["dirty"],
        ),
    )
