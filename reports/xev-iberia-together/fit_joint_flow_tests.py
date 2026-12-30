"""How many years a flow needs, in tutorial 14.5: made-up records from two formulas, and how far a flow and each formula stay from the truth.

pixi run dvc repro reports/xev-iberia-together/dvc.yaml:fit_joint_flow_tests
"""

import json

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from fit_joint_flow import FAMILIES, best, learned
from scipy.stats import norm
from storms import brown_resnick, uniform
from together import HERE

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def made(name, many, rng):
    """Normal scores of pairs from a formula, with the strength of a close pair."""
    v = CONFIG["truth"][name]
    if name == "gaussian":
        e = rng.standard_normal((many, 2))
        return np.stack([e[:, 0], v * e[:, 0] + np.sqrt(1 - v**2) * e[:, 1]], 1)
    return norm.ppf(uniform(brown_resnick(np.array([[0, v], [v, 0.0]]), many, rng)))


def made_up():
    """How far each copula is from the truth, in nats a year, for records of growing length."""
    rows = []
    for t, truth in enumerate(FAMILIES):
        rng = np.random.default_rng([CONFIG["seed"], t])
        test = jnp.asarray(made(truth, CONFIG["test"], rng))
        right = FAMILIES[truth][0](test, CONFIG["truth"][truth])
        for years in CONFIG["years"]:
            lost = {k: [] for k in ("flow", *FAMILIES)}
            z = jnp.asarray(
                np.stack([made(truth, years, rng) for _ in range(CONFIG["repeats"])])
            )
            stop = np.arange(years) % CONFIG["folds"] == 0
            weight = jnp.asarray(np.stack([~stop, stop]).astype(float))
            keys = jr.split(
                jr.fold_in(jr.key(CONFIG["seed"]), t * 100_000 + years),
                CONFIG["repeats"],
            )
            flow = jax.lax.map(lambda a: learned(*a, weight, test), (keys, z))
            lost["flow"] = np.asarray((right - flow).mean(1))
            for name, (law, _) in FAMILIES.items():
                lost[name] = np.array(
                    [float((right - law(test, best(name, r))).mean()) for r in z]
                )
            rows.append(
                dict(
                    truth=truth,
                    years=years,
                    alone=float(right.mean()),
                    **{
                        k: [float(v.mean()), float(v.min()), float(v.max())]
                        for k, v in lost.items()
                    },
                )
            )
            print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    (HERE / "fits/joint_flow_tests.json").write_text(json.dumps(made_up()))
