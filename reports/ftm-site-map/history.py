"""What each site looked like in nine years, and when a pad appeared there: two states,
bare and pad, that are seen through the noise of a network."""

from pathlib import Path

import numpy as np
from merging import gather, gathered, rows, scenes_of
from read_dates import CONFIG as DATES, piece
from scipy.ndimage import maximum_filter
from scipy.special import logit, logsumexp

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
YEARS = tuple(DATES["scenes"])


def candidates():
    """Every place that the network ever called a pad: one list from the pictures of
    all years, a row for each site."""
    scenes = [s for y in YEARS for s in scenes_of(y)]
    finds = gathered(scenes, CONFIG["line"])
    return rows(*finds, gather(*finds, CONFIG["near"]), len(scenes))


def asked(at):
    """What the network says at some places in every picture, found or not: the highest
    hill within `around` pixels, as a logit, (place, year, picture)."""
    top, left, *_ = piece(DATES["field"])
    r, c = np.floor(at - [top, left]).astype(int).T
    c_ = CONFIG
    out = []
    for year in YEARS:
        three = []
        for scene in scenes_of(year):
            with np.load(HERE / f"dates/{scene}.npz") as file:
                hill = maximum_filter(file["hill"], 2 * c_["around"] + 1)
            r_, k_ = (
                np.clip(x, 0, n - 1) for x, n in zip((r, c), hill.shape, strict=True)
            )
            three.append(hill[r_, k_] / 255)
        out.append(np.stack(three, 1))
    return logit(np.clip(np.stack(out, 1), c_["floor"], 1 - c_["floor"]))


def forward_backward(seen, law):
    """The chance that a pad is there in each year, and the chance that it appeared or
    went between two years, given all years.

    Args:
        seen: (site, year), one number a year.
        law: `mean` and `sd` of that number on bare ground and on a pad, `first`, the
            chance of a pad in the first year, and `up` and `down`, the chances that one
            appears or goes in a year.

    Returns:
        pad (site, year), up and down (site, year - 1), and ln of the chance of
        everything that was seen, (site,).
    """
    mean, sd = np.array(law["mean"]), np.array(law["sd"])
    light = -0.5 * ((seen[..., None] - mean) / sd) ** 2 - np.log(sd)
    step = np.log(
        [[1 - law["up"], law["up"]], [law["down"], 1 - law["down"]]]
    )  # from, to
    years = seen.shape[1]
    ahead, back = np.zeros_like(light), np.zeros_like(light)
    ahead[:, 0] = np.log([1 - law["first"], law["first"]]) + light[:, 0]
    for t in range(1, years):
        ahead[:, t] = light[:, t] + logsumexp(ahead[:, t - 1, :, None] + step, 1)
    for t in range(years - 2, -1, -1):
        back[:, t] = logsumexp(step + (light[:, t + 1] + back[:, t + 1])[:, None], 2)
    whole = logsumexp(ahead[:, -1], 1)
    pad = np.exp((ahead + back)[..., 1] - whole[:, None])
    move = lambda a, b: np.exp(
        ahead[:, :-1, a]
        + step[a, b]
        + light[:, 1:, b]
        + back[:, 1:, b]
        - whole[:, None]
    )
    return pad, move(0, 1), move(1, 0), whole


def learn(seen, turns):
    """The law from the sites alone, without any label (Baum and Welch's steps)."""
    begin = CONFIG["begin"]
    law = begin | dict(mean=np.quantile(seen, begin["mean"]).tolist())
    for _ in range(turns):
        pad, up, down, _ = forward_backward(seen, law)
        w = np.stack([1 - pad, pad], -1)
        mean = (w * seen[..., None]).sum((0, 1)) / w.sum((0, 1))
        var = (w * (seen[..., None] - mean) ** 2).sum((0, 1)) / w.sum((0, 1))
        law = dict(
            mean=mean.tolist(),
            sd=np.sqrt(var).tolist(),
            first=float(pad[:, 0].mean()),
            up=float(up.sum() / (1 - pad[:, :-1]).sum()),
            down=float(down.sum() / pad[:, :-1].sum()),
        )
    return law
