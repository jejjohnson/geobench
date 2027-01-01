"""What the pages of chapter 18 share: a scene with all of its channels, the candidates
that the filter finds in it, and plumax's test of the shape of their absorption."""

import json
import sys
from pathlib import Path

import jax
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "ftm-learned-detectors"))  # chapter 16

from grounds import HUNT, Ground, look  # noqa: E402, F401
from hunt import Scene, line_for  # noqa: E402
from plumax.vetting import null_masks, vet_candidate  # noqa: E402
from published import beside  # noqa: E402, F401
from radtrax import DegenerateInputError  # noqa: E402
from radtrax.retrieval.absorption import (  # noqa: E402
    AbsorptionWindow,
    d_norm,
    fit_transmittance,
    pair_pixels,
)
from scene import read_scene  # noqa: E402


CONFIG = read_settings(__file__)
TEST = CONFIG["test"]
RANGE = HUNT["window"]  # nm, where the filter looks and the test fits


class Wide:
    """A scene of chapter 12 with its other channels. `light` is (row, column, channel)
    at `nm`, `table` the share of the light that a plume of `grid` ppm m leaves in the
    channels that are fitted."""

    def __init__(self, name):
        self.name, self.scene = name, Scene(name)
        self.scene.sees = np.ones(self.scene.shape, bool)
        data = read_scene(name)
        nm = data.wavelength.values
        good = (nm > CONFIG["colours"][0]) & (nm < CONFIG["colours"][1])
        for low, high in CONFIG["water"]:
            good &= ~((nm > low) & (nm < high))
        self.window = AbsorptionWindow(
            "CH4", (tuple(RANGE),), CONFIG["methane"], TEST["calm"]
        )
        self.nm, self.light = self.thinner(nm, data.radiance.values, good)
        self.fit = self.window.fit_bands(self.nm)
        # The filter's channels are the test's channels
        assert np.allclose(self.nm[self.fit], self.scene.nm)
        low, high, count = CONFIG["grid"]
        self.grid = np.r_[0, np.geomspace(low, high, count)]
        self.table = np.vstack(
            [np.ones(self.fit.sum()), self.scene.print.kept(self.grid[1:])]
        )
        self.clean, self.shape = self.scene.clean, self.scene.shape
        self.plumes = getattr(self.scene, "published", [])
        self.gassy = self.gas_known()

    def thinner(self, nm, light, good):
        """The channels of the fit as they are, and the ones that the pairing compares
        in groups of neighbours: a sixth of the work, and less noise."""
        fit = np.flatnonzero(good & self.window.fit_bands(nm))
        pair = np.flatnonzero(good & self.window.pairing_bands(nm))
        runs = np.split(pair, np.flatnonzero(np.diff(pair) > 1) + 1)
        size = CONFIG["together"]
        groups = [
            run[i : i + size]
            for run in runs
            for i in range(0, len(run) - size + 1, size)
        ] + [[b] for b in fit]
        groups.sort(key=lambda g: g[0])
        return (
            np.array([nm[g].mean() for g in groups]),
            np.stack([light[..., g].mean(-1) for g in groups], -1),
        )

    def gas_known(self):
        """The ground under the plumes that we know of. Chapter 13 left out a whole box
        around the landfill of the city: here only the plume in it."""
        away = ~self.clean
        if self.plumes or not away.any():
            return away
        rule = CONFIG["landfill"]
        rich = gaussian_filter(look(self.scene.ln, self.scene)[0][0], rule["blur"])
        return binary_dilation(away & (rich > rule["above"]), iterations=rule["grow"])

    def seen(self, gas=None):
        """The scene, with a map of gas in ppm m put into its light if there is one."""
        return Seen(self, gas)


def groups_of(mask, least=HUNT["touch"]):
    """The groups of at least so many touching pixels, each as a mask."""
    names, _ = touching_groups(mask, least)
    return [names == k for k in np.unique(names)[1:]]


def is_ours(mask, names, old):
    """Is a find one of our leaks? Enough of it lies in one, and nothing of it was found
    before the leak was there."""
    return (names[mask] > 0).mean() >= CONFIG["mine"] and not old[mask].any()


class Seen:
    """What a detector gets: the light, the filter's map `z` in noises and `reading` in
    ppm m, both learned from this light."""

    def __init__(self, wide, gas=None):
        self.wide, scene = wide, wide.scene
        ln, self.light = scene.ln, wide.light
        if gas is not None:
            more = scene.darker(gas)
            ln, self.light = ln + more, self.light.copy()
            self.light[..., wide.fit] *= np.exp(more)
        self.pictures, self.noise = look(ln, scene)
        self.z = self.pictures[0]
        self.reading = self.z * self.noise

    def line(self, falses=CONFIG["falses"]):
        """The line that leaves so many false finds in the clean ground."""
        return line_for(self.z, self.wide.clean, falses)

    def found(self, line):
        """The groups of touching pixels above a line, each as a mask."""
        return groups_of(self.z > line)

    def taken(self, masks):
        """Where no background may come from: every candidate, and the plumes that we
        know of."""
        return np.any([self.wide.gassy, *masks], axis=0)

    def vet(self, mask, taken, **other):
        """plumax's `vet_candidate` on the piece of the scene around a candidate."""
        how = {k: TEST[k] for k in ("degree", "k", "keep", "box")} | other
        box = around(mask, how["box"] + 1)
        w = self.wide
        return vet_candidate(
            self.light[box],
            self.reading[box],
            mask[box],
            w.nm,
            w.table,
            w.grid,
            w.window,
            exclude=taken[box][None],
            **how,
        )

    def seeds(self, mask, k=TEST["k"], grow=1, cap=99.0):
        """`plumax.vetting.select_seeds` in NumPy."""
        spots = np.flatnonzero(mask)
        values = self.reading.ravel()[spots]
        spots = spots[values <= np.percentile(values, cap)]
        order = np.argsort(-self.reading.ravel()[spots], kind="stable")[:k]
        out = np.zeros(mask.size, bool)
        out[spots[order]] = True
        out = out.reshape(mask.shape)
        for _ in range(grow):
            out = binary_dilation(out, np.ones((3, 3))) & mask
        return out

    def pool(self, seeds, taken, calm=TEST["calm"], box=TEST["box"]):
        """`plumax.vetting.background_pool` in NumPy."""
        near = np.zeros(seeds.shape, bool)
        near[around(seeds, box)] = True
        return near & ~seeds & ~taken & (np.abs(self.reading) < calm)

    def quick(self, mask, taken, *, degree=TEST["degree"], k=TEST["k"], grow=1, **pool):
        """The same test without a compilation for every new shape, for the thousands of
        times that these pages ask it: the numbers of `vet` to rounding, which
        `check_quick` holds it to."""
        seeds = self.seeds(mask, k, grow)
        return self.test(seeds, self.pool(seeds, taken, **pool), degree)

    def test(self, seeds, pool, degree=TEST["degree"], keep=TEST["keep"]):
        """Pair two sets of pixels, divide them, and fit the gas to the ratio."""
        w = self.wide
        box = around(seeds | pool, 0)
        light = self.light[box]
        one, two = pair_pixels(
            light,
            np.flatnonzero(seeds[box]),
            np.flatnonzero(pool[box]),
            w.window.pairing_bands(w.nm),
            keep=keep,
        )
        flat = light.reshape(-1, light.shape[-1])[:, w.fit]
        return Tested(w, flat[one].sum(0) / flat[two].sum(0), len(one), degree)

    def copies(self, mask, taken, count, seed, **other):
        """The same test on copies of the candidate's outline where no candidate is:
        a list of results, without the copies that can't be scored."""
        out = []
        for one in null_masks(
            mask, count, key=jax.random.key(seed), exclude=taken[None]
        ):
            try:
                out.append(self.quick(one, taken, **other))
            except DegenerateInputError:
                continue
        return out


class Tested:
    """A ratio spectrum and the best plume in it, with the names that plumax uses."""

    def __init__(self, wide, ratio, pairs, degree):
        args = wide.grid, wide.scene.nm
        self.ratio, self.n_pairs = ratio, pairs
        self.fit = fit_transmittance(ratio, wide.table, *args, degree=degree)
        flat = fit_transmittance(
            ratio, np.ones_like(wide.table[:1]), np.zeros(1), args[1], degree=degree
        )
        self.residual_ss_no_gas = flat.residual_ss
        self.delta, self.d_norm = self.fit.delta, d_norm(ratio, self.fit)


def around(mask, edge):
    """The box around a mask, with an edge of so many pixels."""
    rows, columns = np.nonzero(mask)
    if not len(rows):
        raise DegenerateInputError("no pixels")
    return (
        slice(max(rows.min() - edge, 0), rows.max() + edge + 1),
        slice(max(columns.min() - edge, 0), columns.max() + edge + 1),
    )


def check_quick(seen, masks, taken):
    """`quick` gives what plumax's `vet_candidate` gives."""
    for mask in masks:
        one, two = seen.quick(mask, taken), seen.vet(mask, taken)
        assert one.n_pairs == two.n_pairs
        assert np.allclose(one.ratio, two.ratio)
        assert np.isclose(misfit(one), misfit(two), atol=1e-6)


def misfit(result):
    """D_norm as a number."""
    return float(result.d_norm)


def gain(result):
    """How much smaller the squared misfit gets with the gas: SSE(0) / SSE(best)."""
    return float(result.residual_ss_no_gas / result.fit.residual_ss)


def honest(score, others):
    """A p-value that is never zero: (1 + copies that do as well) / (1 + copies)."""
    others = np.asarray(others)
    return float((1 + (others <= score).sum()) / (1 + len(others)))


def owner(mask, plumes, near=CONFIG["near"]):
    """The published plume whose source is closest to a candidate, if one is near."""
    rows, columns = np.nonzero(mask)
    far = [np.hypot(rows - p["row"], columns - p["column"]).min() for p in plumes]
    if not far or min(far) > near:
        return None
    return plumes[int(np.argmin(far))]["name"]


def save(name, values):
    """Write `fits/<name>.json`."""
    (HERE / "fits").mkdir(exist_ok=True)
    file = HERE / f"fits/{name}.json"
    file.write_text(json.dumps(values, allow_nan=False))
