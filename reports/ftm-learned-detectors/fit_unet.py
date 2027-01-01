"""Tutorial 16.2: what the network was shown, what it says about a desert that it has
never seen, and how far its probabilities can be trusted."""

import json

import equinox as eqx
import jax
import numpy as np
from fit_trials import fat
from grounds import HERE, HUNT, Ground, look
from hunt import Scene, finds, touching_groups
from net import implanted, read, restore, tile
from published import beside
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.special import expit
from trials import upside_down

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def shown():
    """Tiles as in training, with an interesting amount of plume."""
    c = CONFIG["tiles"]
    rng = np.random.default_rng(c["seed"])
    scenes = [implanted(Ground(n), rng) for n in c["scenes"]]
    out = []
    while len(out) < c["count"]:
        pictures, mask = tile(rng, scenes[len(out) % len(scenes)])
        if c["share"][0] < mask.mean() < c["share"][1]:
            out.append([v.round(2).tolist() for v in (*pictures, 1.0 * mask)])
    return out


def trust(detector, scene, where):
    """In the pixels where the network says p, how often is there gas? In all clean
    pixels, and in those `where` it marks nothing without our leaks."""
    c, rng = CONFIG["sure"], np.random.default_rng(CONFIG["sure"]["seed"])
    said, was = [], []
    for _ in range(c["copies"]):
        pictures, mask = implanted(scene, rng, each=c["each"])
        said.append(expit(read(detector, pictures)))
        was.append(mask)
    said, was = np.stack(said), np.stack(was)
    edges = np.linspace(0, 1, c["bins"] + 1)
    out = {}
    for name, here in dict(all=scene.clean, empty=scene.clean & where).items():
        s, w = said[:, here], was[:, here]
        box = np.minimum(np.digitize(s, edges) - 1, c["bins"] - 1)
        out[name] = [
            dict(
                said=float(s[box == b].mean()),
                was=float(w[box == b].mean()),
                pixels=int((box == b).sum()),
            )
            for b in range(c["bins"])
        ]
    return out


def clouds(logits, score, scene, mask):
    """What the network marks outside the published outlines, the largest first, and how
    far that is from the nearest outline."""
    names, _ = touching_groups((logits > 0) & scene.clean, HUNT["touch"])
    away = distance_transform_edt(~mask)
    out = [
        dict(
            sure=float(expit(np.sort(logits[on])[-HUNT["touch"]])),
            pixels=int(on.sum()),
            score=float(score[on].mean()),
            together=float(score[on].sum() / np.sqrt(on.sum())),
            away=float(away[on].min()),
            at=np.argwhere(on).mean(0).round().astype(int).tolist(),
        )
        for k in np.unique(names)[1:]
        for on in [names == k]
    ]
    return sorted(out, key=lambda e: -e["pixels"])


if __name__ == "__main__":
    s = Scene("desert")
    s.sees = np.ones(s.shape, bool)
    detector = restore("desert")
    pictures, noise = look(s.ln, s)
    logits = read(detector, pictures)
    p = expit(logits)
    mask, plumes = beside()
    trials = json.loads((HERE / "fits/trials_desert_ragged.json").read_text())["ways"]
    line = trials["desert"]["falses"]["10"]["line"]

    rows, columns = np.indices(s.shape)
    close = lambda q: np.hypot(rows - q["row"], columns - q["column"]) < CONFIG["near"]
    maps = dict(
        filter=(pictures[0], trials["filter"]["falses"]["10"]["line"]),
        fat=(fat(pictures, s.bands), trials["t law"]["falses"]["10"]["line"]),
        network=(logits, line),
        filter_half=(pictures[0], trials["filter"]["falses"]["30"]["line"]),
        network_half=(logits, 0.0),
    )
    lit = {n: finds(m, z, True)[0] for n, (m, z) in maps.items()}
    checks = [q | {n: bool((lit[n] & close(q)).any()) for n in maps} for q in plumes]

    extra = clouds(logits, pictures[0], s, mask)
    flipped = upside_down(pictures)
    turned = clouds(read(detector, flipped), flipped[0], s, mask)
    yes = p > 0.5
    near_marks = binary_dilation(p > CONFIG["sure"]["marked"], iterations=CONFIG["sure"]["margin"])
    box = CONFIG["piece"]
    piece = lambda m: m[slice(*box["rows"]), slice(*box["columns"])]
    values = dict(
        tiles=shown(),
        loss=json.loads((HERE / "nets/desert.json").read_text())["loss"],
        maps=dict(
            filter=piece(pictures[0]).round(2).tolist(),
            network=piece(p).round(3).tolist(),
            mask=piece(mask).astype(int).tolist(),
            light=piece(s.light.mean(-1)).round(3).tolist(),
        ),
        sources=[
            dict(name=q["name"], row=q["row"] - box["rows"][0])
            | dict(column=q["column"] - box["columns"][0])
            for q in plumes
            if box["rows"][0] <= q["row"] < box["rows"][1]
            and box["columns"][0] <= q["column"] < box["columns"][1]
        ],
        trust=trust(detector, s, ~near_marks),
        checks=checks,
        line=line,
        overlap=dict(
            both=int((yes & mask).sum()),
            said=int(yes.sum()),
            published=int(mask.sum()),
            score_in=float(pictures[0][yes & ~mask].mean()),
            score_out=float(pictures[0][~yes & mask].mean()),
        ),
        extra=extra[: CONFIG["listed"]],
        extras=len(extra),
        turned=turned[: CONFIG["listed"]],
        noise=noise,
        weights=int(
            sum(a.size for a in jax.tree.leaves(eqx.filter(detector, eqx.is_array)))
        ),
    )
    (HERE / "fits/unet.json").write_text(json.dumps(values, allow_nan=False))
