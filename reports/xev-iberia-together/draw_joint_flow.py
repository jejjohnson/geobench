"""The figures of tutorial 14.5, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:draw_joint_flow
"""

import json

import numpy as np
from boards import draw
from fit_joint_flow import CONFIG as FIT, gaussian
from together import CONFIG as TOGETHER, HERE, gaussian_too


FIGURES = {
    "bend": "Bending two bell curves",
    "learned": "What it learned",
    "years": "How many years does it take?",
    "hidden": "Years that nobody saw",
    "alone": "One pair at a time",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/joint_flow.json").read_text())
    axis = np.array(fit["heat"]["look"]["axis"])
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    formula = {}
    for kind in ("heat", "rain"):
        rho = fit[kind]["rho_shown"]
        formula[kind] = [np.round(gaussian(grid, r), 2).tolist() for r in rho]
        formula[f"{kind}_too"] = [
            gaussian_too(np.array(FIT["levels"]), r).tolist() for r in rho
        ]
        look = fit[kind]["look"]
        look["density"] = np.round(np.clip(look["density"], -9, 9), 2).tolist()
    data = fit | dict(
        made=json.loads((HERE / "fits/joint_flow_tests.json").read_text()),
        formula=formula,
        axis=axis.tolist(),
        edge=FIT["edge"],
        shown=FIT["shown"],
        levels=FIT["levels"],
        bins=TOGETHER["bins"],
    )
    draw("joint_flow", "iberia-joint-flow", FIGURES, data, mapped=False)
