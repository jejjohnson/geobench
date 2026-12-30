"""The figures of the page on kernels with many outputs. The browser computes every fit.

    pixi run dvc repro reports/kern-salt-from-heat/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/output.mjs`.
"""

import json
import sys

import numpy as np
from output import HERE, MODELS, series


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


FIGURES = {
    "together": "Temperature and salinity of the same water",
    "blocks": "One kernel for two outputs",
    "share": "Guess the salinity",
    "parts": "Coarse and fine",
}


def matrices(name, settings):
    B0, ell0, B1, ell1, C = MODELS[name][1](**settings)
    few = lambda M: [[float(f"{v:.6g}") for v in row] for row in M]
    return dict(B0=few(B0), ell0=ell0, B1=few(B1), ell1=ell1, C=few(C))


def figure_data():
    said, out = json.loads((HERE / "fits/output.json").read_text()), {}
    for z, s in said.items():
        x, T, S = series(int(z))
        models = {
            k: dict(
                error=m["error"],
                offsets=[dict(parts=matrices(k, f["settings"])) for f in m["offsets"]],
            )
            for k, m in s["models"].items()
        }
        out[z] = dict(
            x=np.round(x, 5).tolist(),
            T=np.round(T, 4).tolist(),
            S=np.round(S, 4).tolist(),
            correlation=s["simple"]["correlation"],
            line=s["simple"]["line"],
            models=models,
        )
    return dict(depths=out)


if __name__ == "__main__":
    write(HERE, "output", FIGURES, figure_data())
