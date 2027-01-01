"""Tutorial 18.1, what fools a filter: `python fit_fools.py <scene>`, or `surfaces`."""

import sys

import numpy as np
from candidates import HERE, TEST, Wide, groups_of, misfit, save
from hunt import Scene, even, weigh
from scipy.ndimage import binary_dilation

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def own_noise(scene, noise):
    """The filter's noise in each pixel from the instrument alone, over the noise of the
    scene: 1 for a pixel that is as quiet as the scene says."""
    flat = even(scene.ln, scene.clean)
    weights, _ = weigh(np.cov(flat[scene.clean].T), scene.faint)
    light = np.exp(scene.ln)
    return np.sqrt(((weights * scene.noise_at(light) / light) ** 2).sum(-1)) / noise


def beside_it(mask):
    """A ring of ground around a candidate."""
    near, far = CONFIG["ring"]
    return binary_dilation(mask, iterations=far) & ~binary_dilation(
        mask, iterations=near
    )


def show(seen, mask, taken, own):
    """What the gallery shows of one candidate."""
    wide, half = seen.wide, CONFIG["half"]
    row, column = np.round(np.argwhere(mask).mean(0)).astype(int)
    r0, c0 = (
        int(np.clip(m - h, 0, n - 2 * h))
        for m, h, n in zip((row, column), half, wide.shape, strict=True)
    )
    box = slice(r0, r0 + 2 * half[0]), slice(c0, c0 + 2 * half[1])
    ring = beside_it(mask) & ~taken
    light, around = wide.light[mask].mean(0), wide.light[ring].mean(0)
    test = seen.quick(mask, taken)
    colour = [int(np.abs(wide.nm - nm).argmin()) for nm in CONFIG["rgb"]]
    top = np.quantile(wide.light[..., colour], CONFIG["white"], axis=(0, 1))
    picture = np.clip(wide.light[box][..., colour] / top, 0, 1) ** CONFIG["gamma"]
    return dict(
        at=[int(row), int(column)],
        pixels=int(mask.sum()),
        top=float(seen.z[mask].max()),
        reads=float(seen.reading[mask].mean()),
        own=float(np.median(own[mask])),
        light=light.tolist(),
        ground=around.tolist(),
        ratio=(test.ratio / test.fit.continuum).tolist(),
        fitted=np.asarray(test.fit.transmittance).tolist(),
        misfit=misfit(test),
        map=seen.z[box].round(2).tolist(),
        picture=picture.round(3).tolist(),
        outline=mask[box].astype(int).tolist(),
    )


def kinds(seen, masks, own):
    """Three plain questions to every false find of a scene."""
    wide = seen.wide
    bright = wide.scene.ln.mean(-1)
    low, high = np.quantile(bright[wide.clean], CONFIG["tails"])
    columns = np.array([np.median(np.nonzero(m)[1]) for m in masks])
    same = np.array([(np.abs(columns - c) <= 1).sum() for c in columns])
    wide_ = np.array([np.ptp(np.nonzero(m)[1]) + 1 for m in masks])
    return [
        dict(
            at=np.argwhere(m).mean(0).round().astype(int).tolist(),
            dark=float((bright[m] < low).mean()),
            bright=float((bright[m] > high).mean()),
            own=float(np.median(own[m])),
            share_column=int(s),
            across=int(w),
            top=float(seen.z[m].max()),
        )
        for m, s, w in zip(masks, same, wide_, strict=True)
    ]


def one_scene(name):
    wide = Wide(name)
    seen = wide.seen()
    line = seen.line()
    found = seen.found(line)
    taken = seen.taken(found)
    own = own_noise(wide.scene, seen.noise)
    false = [m for m in found if wide.clean[m].all()]
    shown = {}
    for words, (row, column) in CONFIG["shown"][name].items():
        near = [np.hypot(*(np.argwhere(m) - [row, column]).T).min() for m in found]
        assert min(near) < 2, words
        shown[words] = show(seen, found[int(np.argmin(near))], taken, own)
    # The same line once every pixel is measured in its own noise as well
    honest = np.where(own > 1, seen.z / own, seen.z)
    still = sum(
        bool(groups_of(m & (honest > line), CONFIG["touch"])) for m in false
    )
    flares = []
    for row, column in CONFIG["flares"][name]:
        edge = CONFIG["around"]
        box = (
            slice(row - edge, row + edge + 1),
            slice(column - edge, column + edge + 1),
        )
        r, c = np.unravel_index(seen.z[box].argmin(), seen.z[box].shape)
        light = wide.light[box][r, c]
        flares.append(
            dict(
                at=[row, column],
                low=float(seen.z[box].min()),
                reads=float(seen.reading[box].min()),
                map=seen.z[box].round(2).tolist(),
                light=light.tolist(),
                ground=np.median(wide.light[box], axis=(0, 1)).tolist(),
            )
        )
    save(
        f"fools_{name}",
        dict(
            line=line,
            noise=seen.noise,
            calm=TEST["calm"],
            nm=wide.nm.tolist(),
            window=wide.scene.nm.tolist(),
            shown=shown,
            kinds=kinds(seen, false, own),
            dark_share=CONFIG["tails"][0],
            still=int(still),
            flares=flares,
        ),
    )


def library(nm, kind):
    """ln of the spectra of one kind in chapter 14's library, (spectra, channels)."""
    with np.load(HERE.parent / "ftm-background/data/surfaces.npz") as f:
        some = f["spectra"][f["kind"] == kind]
        some = some[(some > CONFIG["black"]).all(1)]
        return np.log(np.stack([np.interp(nm, f["nm"], s) for s in some]))


def surfaces():
    """What a filter reads over real surfaces from a laboratory's library, one pixel
    of each in the middle of a scene, in ppm m."""
    out = {}
    for name in CONFIG["shown"]:
        scene = Scene(name)
        flat = even(scene.ln, scene.clean)
        weights, noise = weigh(np.cov(flat[scene.clean].T), scene.faint)
        out[name] = dict(noise=float(noise), kinds={})
        for kind in CONFIG["library"]:
            ln = library(scene.nm, kind)
            # Against the middle surface of its kind: what another ground reads
            reads = (ln - np.median(ln, 0)) @ weights
            out[name]["kinds"][kind] = dict(
                count=len(ln),
                reads=np.sort(reads).tolist(),
                false=float((reads > CONFIG["strong"] * noise).mean()),
            )
    save("fools_surfaces", out)


if __name__ == "__main__":
    surfaces() if sys.argv[1] == "surfaces" else one_scene(sys.argv[1])
