"""Made sources for tutorial 20.2: three ways to say how often a source is on, and the truth.

pixi run dvc repro reports/xev-permian-looks/dvc.yaml:fit_on_off_study
"""

import json

import jax
import numpy as np
from chain import described, fitted, made
from looks import HERE, all_looks, between, panel

from geobench.tutorials.settings import read_settings

CONFIG = read_settings(__file__)


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    looks = panel(all_looks())
    real = json.loads((HERE / "fits/on_off.json").read_text())["fits"]["listed"]["best"]
    truth = {k: np.asarray(v) for k, v in real.items()}
    known = {k: float(v[0]) for k, v in described(truth).items()}
    found = {k: [] for k in ("counted", "any", "listed", "spell")}
    for _ in range(CONFIG["made"]):
        copy, _ = made(truth, looks, rng)
        found["counted"].append(copy.seen.sum() / copy.real.sum())
        for name, listed in (("any", False), ("listed", True)):
            q = described(fitted(copy, 1, listed=listed)[0])
            found[name].append(float(q["on"][0]))
        found["spell"].append(float(q["spell"][0]))
    fit = dict(
        truth=known,
        found={k: between(v) for k, v in found.items()},
        made=CONFIG["made"],
    )
    (HERE / "fits/on_off_study.json").write_text(json.dumps(fit))
    print(fit)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    main()
