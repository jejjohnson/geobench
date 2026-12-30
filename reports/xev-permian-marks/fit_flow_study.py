"""The study of tutorial 19.3: how many marks a flow needs. All marks here are made.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:fit_flow_study
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from flows import flow_laws, simple_laws
from plumes import HERE, windy_flights
from scipy import stats

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def main():
    """What each law loses against the true one, in nats a mark."""
    rng = np.random.default_rng(CONFIG["seed"])
    spring, _ = windy_flights()
    mass = np.log(spring.mass.to_numpy())
    # a smooth law with the shape of the masses: every mass gets a small normal round it
    kernel = stats.gaussian_kde(mass)
    M = CONFIG["pool"] + CONFIG["test"]
    truths = {
        "normal": (rng.normal(size=M), stats.norm.logpdf),
        "mass": (kernel.resample(M, seed=rng)[0], kernel.logpdf),
    }
    out = {}
    for name, (made, logpdf) in truths.items():
        middle, wide = made.mean(), made.std()
        x = jnp.asarray((made - middle) / wide, jnp.float32)[:, None]
        truth = logpdf(made) + np.log(wide)
        rows = []
        for size in CONFIG["sizes"]:
            for _ in range(CONFIG["copies"]):
                use = np.zeros(M)
                use[rng.choice(CONFIG["pool"], size, replace=False)] = 1
                rows.append(use)
        use = np.array(rows)
        # at least one mark is in the check, or nothing says when to stop
        lot = np.where(use == 1, rng.random(use.shape), 1.0)
        check = (lot < CONFIG["check"]) | (lot == lot.min(1, keepdims=True))
        check = check.astype(float)
        data = (
            x,
            jnp.asarray(use - check, jnp.float32),
            jnp.asarray(check, jnp.float32),
            jax.random.split(jax.random.key(int(rng.integers(2**31))), len(use)),
        )
        laws, _ = simple_laws(*data, CONFIG["parts"])
        laws = laws | {"flow": flow_laws(*data)[2]}
        out[name] = {
            k: (truth - np.asarray(v))[:, CONFIG["pool"] :]
            .mean(1)
            .reshape(-1, CONFIG["copies"])
            .tolist()
            for k, v in laws.items()
        }
        for k, v in out[name].items():
            print(name, k, np.median(v, 1).round(4), np.max(v, 1).round(3))
    out["sizes"] = CONFIG["sizes"]
    (HERE / "fits/flow_study.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
