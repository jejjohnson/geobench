"""The eighth satellite, which no fit has seen, against the best map and its error bars, into `fits/hidden.json`."""

import json

import numpy as np
from model import HERE, TEST, by_factor, data, factor, matern, readings, squares


if __name__ == "__main__":
    theta = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    X, y, mean = data(readings())
    hidden = readings((TEST,))
    P = hidden[["east", "north", "day"]].to_numpy()
    K, solve = matern(squares(P, X, theta), theta["size"]), by_factor(factor(X, theta))
    miss = (hidden["height_cm"] - mean).to_numpy() - K @ solve(y)
    bar = np.sqrt(
        np.maximum(theta["size"] ** 2 - (K * solve(K.T).T).sum(axis=1), 0)
        + theta["noise"] ** 2
    )
    rms = lambda v: float(np.sqrt(np.mean(v**2)))
    about = lambda k: dict(
        readings=int(k.sum()),
        miss=rms(miss[k]),
        bar=rms(bar[k]),
        inside=float((np.abs(miss[k]) < 2 * bar[k]).mean()),
        spread=float(hidden["height_cm"][k].std()),
    )
    out = dict(
        all=about(np.ones(len(miss), bool)),
        coast=about((hidden["lon"] < 153).to_numpy()),
        open=about((hidden["lon"] >= 153).to_numpy()),
    )
    (HERE / "fits/hidden.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
