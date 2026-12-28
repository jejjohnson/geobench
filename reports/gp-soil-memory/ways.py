"""One season of soil moisture: three forms, five depths, and six later seasons as the judge.

Writes `fits/ways.json` (what each run cost and what it found) and `fits/ways.npz` (draws and forecasts).
"""

import json

import numpy as np
from model import HERE, KNOWN, SETTINGS, sample, soil

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


AHEAD = CONFIG["ahead"]  # days


def forecast(draws, seasons, every=CONFIG["every"]):
    """From the reading of today to `h` days ahead, for all later seasons. The draws are averaged."""
    mean, size, memory, noise = (draws[k].reshape(-1)[::every, None] for k in SETTINGS)
    out = {}
    for h in AHEAD:
        now, then = seasons[:, :-h].ravel(), seasons[:, h:].ravel()
        both = ~np.isnan(now + then)
        now, then = now[both], then[both]
        share = (
            size**2 / (size**2 + noise**2) * np.exp(-h / memory)
        )  # how much of today is left
        m = mean + share * (now - mean)
        v = size**2 * (1 - share * np.exp(-h / memory)) + noise**2
        middle, sd = m.mean(0), np.sqrt(v.mean(0) + m.var(0))
        out[h] = dict(
            days=len(now),
            error=rms(then - middle),
            same=rms(then - now),
            never=rms(then - mean.mean()),
            sd=float(sd.mean()),
            inside=float((abs(then - middle) < 2 * sd).mean()),
            left=float(share.mean()),
            measured=float(np.corrcoef(now, then)[0, 1]),
        )
    return out


if __name__ == "__main__":
    moisture, _ = soil()
    said, kept = {}, {}

    def fit(name, *args, **more):
        draws, said[name] = sample(*args, **more)
        kept.update({f"{name}_{k}": v.astype(np.float32) for k, v in draws.items()})
        return draws

    ten = moisture[10][0]
    for way in ("walk", "centred", "white"):
        fit(f"{way}_known", way, ten, KNOWN)
    fit("centred_free", "centred", ten, **CONFIG["free"])
    for depth, seasons in moisture.items():
        draws = fit(f"depth_{depth}", "walk", seasons[0], **CONFIG["depths"])
        said[f"depth_{depth}"]["ahead"] = forecast(draws, seasons[1:])
        print(
            depth,
            {
                h: {k: round(v, 2) for k, v in q.items()}
                for h, q in said[f"depth_{depth}"]["ahead"].items()
                if h in (1, 10, 30)
            },
            flush=True,
        )
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/ways.json").write_text(json.dumps(said, indent=1))
    np.savez_compressed(HERE / "fits/ways.npz", **kept)
