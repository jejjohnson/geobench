"""Would the two scores see a clock if there were one? Made-up cores with a wave of a known height in red noise."""

import json

import jax.numpy as jnp
import numpy as np
from clock import PERIODS, Gains, wave
from ice import HERE, readings
from model import covariance
from scipy.special import logsumexp

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
CLOCK = read_settings(HERE / "clock.py")


if __name__ == "__main__":
    s = np.log(
        list(
            json.loads((HERE / "fits/clock.json").read_text())["span"][
                "settings"
            ].values()
        )
    )
    t = readings()[0]
    A = np.asarray(covariance("rough", s, jnp.asarray(t)))
    rng, L, H = (
        np.random.default_rng(CONFIG["seed"]),
        np.linalg.cholesky(A),
        wave(t, CLOCK["claimed"]),
    )
    noise = L @ rng.normal(size=(len(t), CONFIG["records"]))
    phase = rng.uniform(0, 2 * np.pi, CONFIG["records"])
    tried = PERIODS[:: CONFIG["every"]]
    out = dict(heights=CONFIG["heights"], evidence=[], one=[], any_period=[], median=[])
    for height in CONFIG["heights"]:
        gains = Gains(A, noise + height * H @ np.stack([np.cos(phase), np.sin(phase)]))
        known, one = gains(H, CLOCK["width"])
        unknown = logsumexp(
            [gains(wave(t, p), CLOCK["width"])[0] for p in tried], axis=0
        ) - np.log(len(tried))
        for name, gain in (("evidence", known), ("one", one), ("any_period", unknown)):
            out[name].append(float((gain > 0).mean()))
        out["median"].append(
            [float(np.median(known)), float(np.median(one)), float(np.median(unknown))]
        )
        print(
            height,
            {k: round(out[k][-1], 3) for k in ("evidence", "one", "any_period")},
            np.round(out["median"][-1], 2),
            flush=True,
        )
    (HERE / "fits/planted.json").write_text(json.dumps(out))
