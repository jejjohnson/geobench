"""The figures of tutorial 10.1, from the saved numbers of `fit_bands.py`."""

import json
from pathlib import Path

import numpy as np
from bands import instruments, light, window
from panels import draw, thin
from satellites import CONFIG as SKY

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(HERE / "fit_bands.py")
FIGURES = {
    "windows": "Eight satellites, and the light that they look at",
    "tune": "Build your own band",
    "order": "Which average comes first?",
    "signals": "How much of a band's light a plume takes",
    "widths": "Wide channels, narrow channels",
}

if __name__ == "__main__":
    fit = json.loads((HERE / "fits/bands.json").read_text())
    bins = np.load(HERE / "fits/bands.npz")
    windows = {}
    for w, (low, high, step) in CONFIG["binned"].items():
        windows[w] = dict(low=low, step=step, count=bins[w].shape[1], light=pack(bins[w], "u2", scale=60000), gases={g: pack(bins[f"{w}_{g}"], "u1", scale=250) for g in ("CH4", "H2O", "CO2")})
    fine = {}  # close up, for the narrow channels
    for name, v in fit["satellites"].items():
        if v["wide"] < 1:
            x = np.arange(v["middle"] - CONFIG["close"], v["middle"] + CONFIG["close"], 0.01)
            back = {k: np.interp(x, window(v["window"]), light(v["window"], gases=g)) for k, g in dict(CH4=("CH4",), all=("CH4", "H2O", "CO2")).items()}
            fine[name] = dict(low=float(x[0]), step=0.01, **{k: pack(b, "u1", scale=250) for k, b in back.items()})
    responses = {}
    for name, (w, row) in instruments().items():
        if fit["satellites"][name]["wide"] < 50:
            continue
        per = row / np.gradient(window(w))  # the response at a wavelength, without the step of the grid
        x = np.arange(np.floor(window(w)[0]) + 1, window(w)[-1], 2.0)
        responses[name] = dict(low=float(x[0]), step=2.0, value=pack(np.interp(x, window(w), per / per.max()).clip(0, 1), "u1", scale=250))
    keep = ("window", "middle", "wide", "clear", "signal", "wrong", "curve", "wrongs")
    draw(
        "spectral_response",
        "methane-bands",
        FIGURES,
        dict(
            windows=windows,
            levels=CONFIG["levels"],
            responses=responses,
            fine=fine,
            satellites={k: {n: thin(v[n], 5) for n in keep} for k, v in fit["satellites"].items()},
            amounts=thin(fit["amounts"], 5),
            widths=thin(fit["widths"]),
            plume=CONFIG["plume"],
            ppb=SKY["ppb"],
        ),
    )
