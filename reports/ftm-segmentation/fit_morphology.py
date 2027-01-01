"""Tutorial 17.5: clean a mask with small shapes, and measure a huge plume's length."""

import numpy as np
from fit_two_thresholds import grown
from geoops.mask import close_mask, open_mask, remove_small_holes
from geoops.measure import skeleton_length
from grounds import look
from puffs import ragged
from scipy.ndimage import label
from skimage.morphology import skeletonize
from smoothers import smooth
from worlds import CONFIG as RULE
from worlds import World, begin, judge, line_of, save, summary

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = {
    "nothing": lambda m: m,
    "open": open_mask,
    "close": close_mask,
    "open, then close": lambda m: close_mask(open_mask(m)),
    "close, then open": lambda m: open_mask(close_mask(m)),
    "close, then fill": lambda m: remove_small_holes(close_mask(m), CONFIG["holes"]),
}


def largest(mask):
    names, _ = label(mask, np.ones((3, 3)))
    size = np.bincount(names.ravel())
    size[0] = 0
    return names == size.argmax()


def blowout(scene):
    """One huge leak in the desert: its gas in noises, and the filter's map."""
    b = CONFIG["blowout"]
    rng = np.random.default_rng(b["seed"])
    gas = b["rate"] * ragged(rng, scene.unit, scene.size, b["wind"], b["reach"])
    r, c = b["reach"] // 2 - b["row"], b["reach"] // 2 - b["column"]
    gas = gas[r : r + scene.shape[0], c : c + scene.shape[1]]
    maps, noise = look(scene.ln + scene.darker(gas), scene)
    return gas / noise, maps[0]


if __name__ == "__main__":
    c, world, out = CONFIG, World("desert"), dict(ways={}, blowout={})
    views = dict(
        raw=lambda maps: np.where(world.clean, maps[0], -9),
        calm=lambda maps: np.where(world.clean, smooth(maps[0], "gaussian", c["width"]), -9),
    )  # fmt: skip
    grid = np.arange(*c["grid"])
    for source, view in views.items():
        still = view(world.empty)
        for name, way in WAYS.items():
            draw = lambda maps, line, view=view, way=way: way(view(maps) > line)
            on_still = lambda _, line, way=way, still=still: way(still > line)
            line = line_of(on_still, still, world.clean, grid)
            s = summary(judge(world, draw, line))
            out["ways"][f"{source}: {name}"] = dict(line=line, **s)
            print(source, name, round(line, 2), round(s["half"] or 0), np.round(s["all"], 2))

    b, (scene, _, _) = c["blowout"], begin("desert")
    gas, map_ = blowout(scene)
    truth = gas > RULE["seen"]
    raw, step = map_ > b["line"], (scene.pixel[0] / 1000, scene.pixel[1] / 1000)
    masks = {
        "the line alone": raw,
        "open": open_mask(raw),
        "close": close_mask(raw),
        "close, then fill": remove_small_holes(close_mask(raw), b["holes"]),
        "open, then close": close_mask(open_mask(raw)),
        "blur and two lines": grown(smooth(map_, "gaussian", c["width"]), *c["lines"]),
    }
    size = scene.pixel[0] * scene.pixel[1]  # m2
    for name, mask in dict(truth=truth, **masks).items():
        on = largest(mask)
        out["blowout"][name] = dict(
            pixels=int(on.sum()),
            overlap=float((on & truth).sum() / (on | truth).sum()),
            long=float(skeleton_length(on, step=step)),
            root=float(np.sqrt(on.sum() * size) / 1000),
            mass=float(map_[on].sum() / gas.sum()),
            mask=on.astype(int).tolist(),
            spine=skeletonize(on).astype(int).tolist(),
        )
        print(name, {k: round(v, 2) for k, v in out["blowout"][name].items() if k not in ("mask", "spine")})
    out["map"], out["step"] = map_.round(1).tolist(), step
    save("morphology", out)
