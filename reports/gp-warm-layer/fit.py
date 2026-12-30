"""The settings: the median of eight exact fits, each on 160 random visits at every third depth (3,520 numbers), and four with a rougher kernel."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from model import GUESS, HERE, NAMES, Visits, exact_score
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SUBSETS, VISITS, EVERY = CONFIG["subsets"], CONFIG["visits"], CONFIG["every"]


def fit(place, z, g, nu):
    def loss(log):
        return -exact_score(dict(zip(NAMES, np.exp(log), strict=True)), place, z, g, nu)

    start = np.log([GUESS[name] for name in NAMES])
    best = minimize(
        loss,
        start,
        method="L-BFGS-B",
        options=dict(maxiter=30, ftol=1e-7),
        bounds=[(v - 2.5, v + 2.5) for v in start],
    )
    return dict(zip(NAMES, np.exp(best.x), strict=True)) | {"score": -best.fun}


if __name__ == "__main__":
    visits, rng = Visits(), np.random.default_rng(CONFIG["seed"])
    subsets = [rng.choice(len(visits.g), VISITS, replace=False) for _ in range(SUBSETS)]
    out = {}
    with ProcessPoolExecutor(4) as pool:
        for nu, tries in ((2.5, SUBSETS), (1.5, SUBSETS // 2)):
            jobs = [
                pool.submit(
                    fit,
                    visits.place[some],
                    visits.z[::EVERY],
                    visits.g[some][:, ::EVERY],
                    nu,
                )
                for some in subsets[:tries]
            ]
            out[str(nu)] = [job.result() for job in jobs]
            print(
                nu,
                *({k: round(v, 3) for k, v in one.items()} for one in out[str(nu)]),
                sep="\n",
                flush=True,
            )
    out["settings"] = {
        name: float(np.median([one[name] for one in out["2.5"]])) for name in NAMES
    }
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1))
