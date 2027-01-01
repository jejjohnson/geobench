"""Tutorial 16.3: simulated or published labels. What the networks that learned from each
say about the same leaks, and how good the published labels are."""

import json

import numpy as np
from fit_nets import CONFIG as NETS
from grounds import HERE, Ground, look
from hunt import Scene, finds
from net import read, restore
from scipy.ndimage import distance_transform_edt
from scipy.special import expit
from trials import layouts, upside_down

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def rim(name):
    """The mean score of the filter by the distance from a published outline, in pixels:
    below zero is inside. The ground around it and its error come from `far`."""
    c, ground = CONFIG["rim"], Ground(name)
    pictures, _ = look(ground.ln, ground)
    score, mask, sees = pictures[0], ground.mask, ground.sees
    away = distance_transform_edt(~mask) - distance_transform_edt(mask)
    away = np.where(away > 0, away - 0.5, away + 0.5)
    edges = np.arange(c["from"], c["to"] + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        on = (away >= a) & (away < b) & sees
        if on.sum() >= c["least"]:
            rows.append([float(a + 0.5), float(score[on].mean()), int(on.sum())])
    clean = ground.sees & (away > c["clear"])
    count = lambda m: int(finds(m, c["line"], clean)[1])
    # the light that the gas takes, in and around the outlines
    near = (away < c["clear"]) & sees & ~mask
    told, lost = (float((score[on] - score[clean].mean()).sum()) for on in (mask, near))
    return dict(
        rows=rows,
        outside=lost / (told + lost),
        far=float(score[clean].mean()),
        finds=count(score),
        under=count(upside_down(pictures)[0]),
        plumes=len(ground.plumes),
        pixels=int((mask & sees).sum()),
        square=float(clean.sum() * ground.size**2 / 1e6),
    )


if __name__ == "__main__":
    c = CONFIG["same"]
    s = Scene(c["scene"])
    one = layouts(s, "ragged", 1)[0]
    gas = c["rate"] * one.gas
    pictures, noise = look(s.ln + s.darker(gas), s)
    true = gas > c["seen"] * noise
    maps, said = {}, {}
    k = c["leak"]
    r, q = np.argwhere(one.names == k).mean(0).round().astype(int)
    half = c["side"] // 2
    r, q = (np.clip(v, half, n - half) for v, n in zip((r, q), s.shape, strict=True))
    box = slice(r - half, r + half), slice(q - half, q + half)
    for n in c["nets"]:
        uses = (NETS["usual"] | NETS["nets"][n])["uses"]
        p = expit(read(restore(n, uses), pictures))
        yes = (p > 0.5) & s.clean
        maps[n] = p[box].round(3).tolist()
        said[n] = dict(
            pixels=int((yes & true).sum()),
            false=int((yes & ~true).sum()),
            gas=float(gas[yes].sum() / gas[s.clean].sum()),
        )
    values = dict(
        maps=maps,
        filter=pictures[0][box].round(2).tolist(),
        gas=gas[box].round(1).tolist(),
        noise=noise,
        said=said,
        true=int((true & s.clean).sum()),
        leaks=one.count,
        rims={n: rim(n) for n in CONFIG["rim"]["scenes"]},
    )
    (HERE / "fits/labels.json").write_text(json.dumps(values, allow_nan=False))
