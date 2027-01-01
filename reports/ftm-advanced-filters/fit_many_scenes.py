"""Tutorial 13.8: a background learned from twelve other deserts, a batch at a time, for a
scene that has too few pixels of its own."""

import numpy as np
from hunt import HERE, Scene, even, robust, save, weigh
from radtrax.retrieval.matched_filter import WelfordAccumulator, streaming_background
from scipy.ndimage import gaussian_filter1d

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ARCHIVE = read_settings(HERE / "fetch_archive.py")["scenes"]
NEW = read_settings(HERE.parent / "ftm-matched-filter/cut_scenes.py")["scenes"][
    "desert"
]["id"]


def read(name, nm):
    """ln(light) of a scene in the channels nearest to `nm`, and its clean pixels."""
    with np.load(HERE / f"archive/{name}.npz") as f:
        channels = [int(np.abs(f["nm"] - v).argmin()) for v in nm]
        light = f["counts"][..., channels] * f["step"]
        clean = (f["cloud"] == 0) & (light.min(-1) > CONFIG["darkest"])
        about = dict(
            sun=float(f["sun"]),
            light=float(np.median(light[clean].mean(-1))),
            clean=float(clean.mean()),
            moved=float(np.abs(f["nm"][channels] - nm).max()),
        )
    return np.log(np.maximum(light, CONFIG["darkest"])), clean, about


def flat_pixels(ln, clean):
    """The clean pixels, each less the mean of its detector column."""
    clean = clean & (clean.sum(0) >= CONFIG["least"])
    return even_quietly(ln, clean)[clean]


def even_quietly(ln, clean):
    with np.errstate(invalid="ignore", divide="ignore"):
        count = clean.sum(0)[:, None]
        return ln - np.where(clean[..., None], ln, 0).sum(0) / count


def stripes(ln, clean, weights):
    """The zero of each detector column in ppm m, less what changes slowly across: that
    is ground. A column without enough clean pixels has none."""
    enough = clean.sum(0) >= CONFIG["least"]
    level = (
        np.where(clean[..., None], ln, 0).sum(0) / np.maximum(clean.sum(0), 1)[:, None]
    )
    zero = np.where(enough, level @ weights, np.nan)
    if not enough.all():
        place = np.arange(len(zero))
        zero = np.interp(place, place[enough], zero[enough])
    rough = zero - gaussian_filter1d(zero, CONFIG["smooth"])
    return np.where(enough, rough, np.nan)


if __name__ == "__main__":
    s = Scene("desert")
    flat = even(s.ln, s.clean)
    own = flat[s.clean] - flat[s.clean].mean(0)
    truth = np.cov(own.T)
    best, noise = weigh(truth, s.faint)
    rng = np.random.default_rng(CONFIG["seed"])

    def worth(covariance):
        """The noise of a filter on the new scene, over the least there is."""
        w, _ = weigh(covariance, s.faint)
        return float(np.sqrt(w @ truth @ w) / noise)

    parts, scenes, lines, batches = {}, [], {}, 0
    for name, about in ARCHIVE.items():
        ln, clean, more = read(name, s.nm)
        pixels = flat_pixels(ln, clean)
        part = WelfordAccumulator(n_bands=s.bands)
        for first in range(0, len(pixels), CONFIG["batch"]):
            part.update(pixels[first : first + CONFIG["batch"]])
            batches += 1
        parts[name] = part
        lines[name] = stripes(ln, clean, best)
        w, believes = weigh(part.covariance(), s.faint)
        scenes.append(
            dict(
                name=name,
                where=about["where"],
                day=about["id"][:8],
                pixels=part.count,
                alone=worth(part.covariance()),
                believes=believes / noise,
                real=float((own @ w).std()),
                middle=robust(own @ w),
            )
            | more
        )

    def pooled(names):
        """The covariance of some scenes together, from their running sums."""
        total = WelfordAccumulator(n_bands=s.bands)
        for name in names:
            total = total.merge(parts[name])
        return total.covariance()

    names = list(ARCHIVE)
    grow = []
    for count in CONFIG["counts"]:
        tries = [
            worth(pooled(rng.permutation(names)[:count]))
            for _ in range(CONFIG["orders"] if count < len(names) else 1)
        ]
        grow.append(np.quantile(tries, [0.5, 0.1, 0.9]).tolist())

    # a few clean pixels of the new scene, with the archive and without it
    archive = pooled(names)
    weight, few = CONFIG["weight"], []
    light = s.light[s.clean].mean(0)
    floor = np.diag((s.noise_at(light) / light) ** 2)
    for count in CONFIG["own"]:
        runs = dict(alone=[], repaired=[], both=[])
        for _ in range(CONFIG["repeats"]):
            c = np.cov(own[rng.integers(0, len(own), count)].T)
            if count > s.bands + 1:
                runs["alone"].append(worth(c))
            runs["repaired"].append(worth(c + floor))
            runs["both"].append(
                worth((count * c + weight * archive) / (count + weight))
            )
        few.append(
            {k: np.quantile(v, [0.5, 0.1, 0.9]).tolist() for k, v in runs.items() if v}
        )

    # one pass over everything, in batches of other sizes: the same numbers
    some = lambda size: (
        pixels[first : first + size]
        for name in names[:3]
        for pixels in [flat_pixels(*read(name, s.nm)[:2])]
        for first in range(0, len(pixels), size)
    )
    _, streamed = streaming_background(some(CONFIG["batch"]), n_bands=s.bands)
    at_once = np.cov(np.concatenate(list(some(10**9))).T, bias=True)
    gap = float(np.abs(np.asarray(streamed.as_matrix()) / at_once - 1).max())

    # are the stripes the same in every scene?
    lines["new scene"] = stripes(s.ln, s.clean, best)
    ids = {n: v["id"] for n, v in ARCHIVE.items()} | {"new scene": NEW}
    order = sorted(ids, key=ids.get)
    alike = [
        [
            float(np.corrcoef(lines[a][both], lines[b][both])[0, 1])
            for b in order
            for both in [np.isfinite(lines[a]) & np.isfinite(lines[b])]
        ]
        for a in order
    ]
    count = sum(p.count for p in parts.values())
    save(
        "many_scenes",
        dict(
            bands=s.bands,
            noise=noise,
            scenes=scenes,
            counts=CONFIG["counts"],
            grow=grow,
            archive=worth(archive),
            own=CONFIG["own"],
            few=few,
            pixels=count,
            batches=batches,
            megabytes=dict(
                all=count * s.bands * 8 / 1e6,
                batch=CONFIG["batch"] * s.bands * 8 / 1e6,
                sums=(s.bands**2 + 2 * s.bands + 2) * 8 / 1e6,
            ),
            gap=gap,
            order=order,
            days=[ids[n][:8] for n in order],
            alike=alike,
            stripes={
                n: [None if np.isnan(v) else float(v) for v in lines[n]] for n in order
            },
        ),
    )
