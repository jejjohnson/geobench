"""What happens to chains that start where NumPyro puts them, and not at the data. Writes `fits/starts.json`."""

import json

import numpy as np
from numpyro.infer import init_to_uniform
from seville import HERE, load, nuts

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


if __name__ == "__main__":
    y = load()[1].highest.to_numpy()
    draws, _ = nuts(
        y,
        start=init_to_uniform(),
        **{k: CONFIG[k] for k in ("warmup", "draws", "chains", "accept", "seed")},
    )
    ended = {k: np.median(v, 1) for k, v in draws.items()}
    lost = ended["shape"] < CONFIG["lost_below"]
    out = dict(
        chains=len(lost),
        lost=int(lost.sum()),
        **{k: v.round(3).tolist() for k, v in ended.items()},
    )
    (HERE / "fits/starts.json").write_text(json.dumps(out))
    print(out)
