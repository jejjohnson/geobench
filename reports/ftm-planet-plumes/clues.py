"""What the second model looks at: numbers about the brightest patch of a tile, and about
how the methane goes along with the ground, the haze, the air pressure and the misfit of
the retrieval. The twelve of the second kind have no unit, so that a new version of the
data is less likely to break them."""

import numpy as np
from eye import CONFIG as EYE, blurred
from scipy import ndimage

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
GROUPS = {
    "the gas itself": ("loud", "peak", "size", "long", "patchy", "holes", "readings"),
    "the ground": (
        "like_bright",
        "near_bright",
        "step_bright",
        "bright",
        "like_press",
        "near_press",
        "step_press",
        "hills",
        "shore",
    ),
    "the haze": ("like_haze", "near_haze", "step_haze"),
    "the misfit": ("like_misfit", "near_misfit", "step_misfit"),
    "the wind": ("along_wind", "down_wind", "wind"),
}
NAMES = [k for g in GROUPS.values() for k in g]
OTHERS = dict(bright="albedo", haze="aerosol", press="pressure", misfit="misfit")
CROSS = np.ones((3, 3))
KM = 111.2  # a degree of latitude


def alike(a, b, where):
    """The correlation of two fields in the pixels `where`, 0 if there are too few."""
    ok = where & np.isfinite(a) & np.isfinite(b)
    if ok.sum() < CONFIG["pixels"]:
        return 0.0
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    size = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / size) if size > 0 else 0.0


def patch(gas):
    """The patch of high methane around the loudest spot, and the ring around it."""
    seen, soft = np.isfinite(gas), blurred(gas[None])[0][0]
    middle = np.nanmedian(gas)
    spread = max(1.4826 * np.nanmedian(np.abs(gas - middle)), EYE["calm"])
    rim = CONFIG["rim"]
    inner = np.zeros_like(seen)
    inner[rim:-rim, rim:-rim] = True
    if not (inner & seen).any():
        inner[:] = True
    spot = np.unravel_index(np.where(seen & inner, soft, -np.inf).argmax(), gas.shape)
    line = middle + CONFIG["line"] * max(spread, CONFIG["line_least"])
    label, _ = ndimage.label(np.nan_to_num(soft, nan=-np.inf) > line, CROSS)
    inside = label == label[spot] if label[spot] else np.zeros_like(seen)
    inside[spot] = True
    near = ndimage.binary_dilation(inside, CROSS, CONFIG["ring"]) & seen
    ring = near & ~ndimage.binary_dilation(inside, CROSS)
    if ring.sum() < CONFIG["ring_least"]:
        ring = seen & ~inside
    return spot, inside, near, ring, middle, spread, soft


def clues(tile):
    """The numbers of one tile, in the order of `NAMES`, and its patch."""
    most = np.finfo("f2").max  # a field that was cut to two bytes has no infinity here
    tile = {k: np.clip(np.asarray(v, float), -most, most) for k, v in tile.items()}
    gas = tile["gas"]
    seen = np.isfinite(gas)
    spot, inside, near, ring, middle, spread, soft = patch(gas)
    lat, lon = tile["latitude"], tile["longitude"]
    x = ((lon - lon[spot] + 180) % 360 - 180) * KM * np.cos(np.radians(lat[spot]))
    y = (lat - lat[spot]) * KM
    weight = np.where(inside & seen, np.clip(gas - middle, 0, None), 0)
    weight = weight / (weight.sum() or 1)
    place = np.array([np.nansum(weight * x), np.nansum(weight * y)])
    off = [np.nan_to_num(x - place[0]), np.nan_to_num(y - place[1])]
    round_ = np.array([[(weight * a * b).sum() for a in off] for b in off])
    wide, axes = np.linalg.eigh(round_ + CONFIG["pixel"] ** 2 * np.eye(2))
    mean = lambda k: np.nan_to_num(np.nanmean(np.where(inside, tile[k], np.nan)))
    wind = np.array([mean("east"), mean("north")])
    speed = max(np.hypot(*wind), 1e-3)
    shore = ndimage.binary_dilation(inside, CROSS, 2) & np.isfinite(tile["land"])
    out = dict(
        loud=(soft[spot] - middle) / spread,
        peak=soft[spot] - middle,
        size=np.log(inside.sum()),
        long=np.sqrt(wide[1] / wide[0]),
        patchy=np.nanmean(gas[inside]) - np.nanmean(gas[ring]),
        holes=(ndimage.binary_dilation(~seen, CROSS) & inside).sum() / inside.sum(),
        readings=seen.mean(),
        bright=mean("albedo"),
        hills=np.nanstd(np.where(near, tile["pressure"], np.nan)),
        shore=np.mean(tile["land"][shore] != 0) if shore.any() else 0.0,
        along_wind=abs(axes[:, 1] @ wind) / speed,
        down_wind=place @ wind / speed / CONFIG["far"],
        wind=speed,
    )
    for name, field in OTHERS.items():
        other = tile[field]
        step = np.nanmean(other[inside]) - np.nanmean(other[ring])
        out |= {
            f"like_{name}": alike(gas, other, seen),
            f"near_{name}": alike(gas, other, near),
            f"step_{name}": step / max(np.nanstd(np.where(seen, other, np.nan)), 1e-6),
        }
    return np.nan_to_num([out[k] for k in NAMES]), inside


def table(tiles):
    """The clues of many tiles, a row each."""
    size = len(tiles["gas"])
    one = lambda k: {n: v[k] for n, v in tiles.items()}
    return np.stack([clues(one(k))[0] for k in range(size)])
