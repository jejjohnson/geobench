"""The numbers of tutorial 24.7: a network in place of the particles, for a wind that
turns, against a spline through the same runs, and one that may miss them a little."""

import tempfile
import time
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from air import (
    AIR_DENSITY,
    CONFIG as AIR,
    DEPTH,
    HOUR,
    SLICES,
    Footprints,
    speed_at,
    turbulence,
)
from field import CELL as SIDE_CELL, CELLS, CENTRES, NOISE, Field
from pipekit_train import ArrayDataset
from plumax.lagrangian import (
    FootprintSimulator,
    emulated_footprint,
    emulator_relative_error,
    footprint_dataset,
    init_footprint_emulator,
    train_footprint_emulator,
)
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from which import inverted, save

from geobench.tutorials.runs import median_seconds, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
ALONG, ASIDE, CELL = tuple(CONFIG["along"]), tuple(CONFIG["aside"]), CONFIG["cell"]
LOW, HIGH = np.array([CONFIG["winds"][k] for k in ("now", "change", "turn")]).T
COLUMN = np.array([[0.0, 0.0, CONFIG["step"]]])  # the pixel, as the network sees it
# kg m-2 above the pixel for 1 kg/s in a cell, from the mean of s m2 kg-1
UNITS = AIR_DENSITY * DEPTH / CELL**2


class TurningWind(eqx.Module):
    """A wind that blows along -x now, and came from elsewhere before: an hour ago it
    was exp(change) times as strong and blew `turn` degrees to one side."""

    now: float
    change: float
    turn: float

    def __call__(self, time, position):
        hours = time / HOUR  # negative: before the picture
        speed = speed_at(position[:, 2], self.now * jnp.exp(-self.change * hours))
        angle = jnp.pi + jnp.radians(self.turn) * hours
        return jnp.stack(
            [speed * jnp.cos(angle), speed * jnp.sin(angle), 0 * speed], -1
        )


def wind_from(context):
    return TurningWind(context[0], context[1], context[2])


def any_wind(key):
    """A wind, as likely anywhere in the ranges."""
    return jax.random.uniform(key, (3,), minval=jnp.array(LOW), maxval=jnp.array(HIGH))


class Pixel(FootprintSimulator):
    """plumax's simulator for a pixel that sees the whole column of air: the mean of its
    rows over the heights."""

    def __init__(self, particles):
        heights = (SLICES[1:] + SLICES[:-1]) / 2
        super().__init__(
            wind_from_context=wind_from,
            receptors=np.stack([0 * heights, 0 * heights, heights], -1),
            turbulence=turbulence(CONFIG["middle"]),
            domain_x=ALONG,
            domain_y=ASIDE,
            n_particles=particles,
            t_back=CONFIG["back"],
            dt=CONFIG["step"],
            pbl_height=DEPTH,
            pbl_fraction=AIR["near_ground"] / DEPTH,
            air_density=AIR_DENSITY,
        )

    def step(self, state, dt):
        rows = super().step(state, dt)
        return (jnp.asarray(np.diff(SLICES) / DEPTH) @ rows)[None] * UNITS


def scaled(winds):
    return (np.asarray(winds) - LOW) / (HIGH - LOW) * 2 - 1


def rows_of(data):
    winds, rows = zip(*data, strict=True)
    return np.array(winds), np.array(rows)[:, 0]


def run(particles, winds):
    """The footprint of the pixel for each wind, run one after the other."""
    pixel = Pixel(particles)
    return np.stack([np.asarray(pixel.step(w, pixel.dt))[0] for w in winds])


def careful_runs(name, winds):
    """One set of the runs that judge, or of those that are compared with them."""
    few = CONFIG["particles"] if name == "cheap" else CONFIG["careful"]["particles"]
    return dict(name=name, rows=run(few, winds).tolist())


def runs_to_learn(part):
    """A share of the runs to learn from, each set split by plumax."""
    begun, pixel = time.time(), Pixel(CONFIG["particles"])
    with tempfile.TemporaryDirectory() as folder:
        sets = {
            split: footprint_dataset(
                pixel,
                any_wind,
                n_cases=max(CONFIG["cases"]) // CONFIG["parts"],
                cache_dir=folder,
                seed=CONFIG["first"] + part * max(CONFIG["cases"]),
                split=split,
            )
            for split in ("train", "val")
        }
    sets = {k: [(np.asarray(w), np.asarray(r)) for w, r in v] for k, v in sets.items()}
    return dict(part=part, took=time.time() - begun, **sets)


def learn(cases, pool):
    """A network, an interpolation through the first runs of the pool, one that may miss
    them a little, and how long the training took."""
    network, share = CONFIG["network"], cases / max(CONFIG["cases"])
    data = {
        k: ArrayDataset(*map(np.stack, zip(*v[: round(share * len(v))], strict=True)))
        for k, v in pool.items()
    }
    winds, rows = rows_of(data["train"])
    others = rows_of(data["val"])
    begun = time.time()
    start = init_footprint_emulator(
        data["train"],
        COLUMN,
        width=network["width"],
        depth=network["depth"],
        key=jax.random.PRNGKey(CONFIG["seed"]),
    )
    trained = train_footprint_emulator(
        start,
        data["train"],
        COLUMN,
        val_dataset=data["val"],
        max_steps=network["steps"],
        batch_size=min(network["batch"], len(winds)),
        learning_rate=network["rate"],
        patience=network["patience"],
        eval_every_n_steps=network["every"],
    )
    fitted = time.time() - begun
    # how much a run may be missed: what serves the runs kept aside best
    spline = partial(RBFInterpolator, kernel="thin_plate_spline", degree=1)
    missed = [
        np.square(
            spline(scaled(winds), rows, smoothing=v)(scaled(others[0])) - others[1]
        ).mean()
        for v in CONFIG["smoothing"]
    ]
    best = CONFIG["smoothing"][int(np.argmin(missed))]
    # the splines may use the runs that told the network when to stop, too
    everything = (
        scaled(np.concatenate([winds, others[0]])),
        np.concatenate([rows, others[1]]),
    )
    splines = {
        "between": spline(*everything, smoothing=0.0),
        "smooth": spline(*everything, smoothing=best),
    }
    took = dict(fitted=fitted, runs=len(everything[0]), smoothing=best)
    return trained, splines, took


def straight(winds, footprints):
    """The footprint of 24.1, for the speed of now, as if the wind had never turned."""
    half = CELL / 4
    x = (np.arange(ALONG[2]) + 0.5) * CELL + ALONG[0]
    y = (np.arange(ASIDE[2]) + 0.5) * CELL + ASIDE[0]
    x = (x[:, None] + [-half, half]).ravel()
    y = (y[:, None] + [-half, half]).ravel()
    x, y = np.meshgrid(x, y, indexing="ij")
    gas = np.stack([footprints(x, y, w[0]) for w in winds])
    return (
        gas.reshape(len(winds), ALONG[2], 2, ASIDE[2], 2)
        .mean((2, 4))
        .reshape(len(winds), -1)
    )


def read(row, upwind, aside):
    """A row of the footprint at any place upwind and aside [m]."""
    at = [(upwind - ALONG[0]) / CELL - 0.5, (aside - ASIDE[0]) / CELL - 0.5]
    return map_coordinates(
        row.reshape(ALONG[2], ASIDE[2]), at, order=1, mode="constant", prefilter=False
    )


def matrix(row, sites):
    """H for the square, when the wind of now blows to the east."""
    e, n = np.meshgrid(CENTRES, CENTRES)
    return np.stack([read(row, e - x, n - y).ravel() for x, y in sites], -1) / HOUR


def name_sites(ways, rng):
    """The share of leaks whose site comes out of the linear inversion, and the rate."""
    field = Field()
    made = {k: [] for k in ways}
    count = len(ways["particles"])
    each = {k: [matrix(r, field.sites) for r in v] for k, v in ways.items()}
    low, high = np.log(CONFIG["rate"])
    while len(made["particles"]) < CONFIG["leaks"]:
        k, site = rng.integers(count), rng.integers(len(field.sites))
        if field.sites[site, 0] > 0.7 * CELLS * SIDE_CELL:
            continue  # most of its gas is outside the picture
        rate = np.exp(rng.uniform(low, high))
        seen = each["particles"][k][:, site] * rate
        seen = (seen + NOISE * rng.normal(size=seen.shape)).reshape(CELLS, CELLS)
        for name, h in each.items():
            mean, _ = inverted(h[k], seen)
            made[name].append([mean.argmax() == site, mean[site] / rate])
    return {
        k: dict(
            right=float(np.mean(v, 0)[0]),
            ratio=np.quantile(np.array(v, float)[:, 1], [0.1, 0.5, 0.9]).tolist(),
        )
        for k, v in made.items()
    }


if __name__ == "__main__":
    rng = np.random.default_rng(CONFIG["seed"])
    tested = np.float32(rng.uniform(LOW, HIGH, (CONFIG["careful"]["cases"], 3)))
    far = tested.copy()
    far[:, 2] = np.where(far[:, 2] < 0, -1, 1) * CONFIG["far"]
    # the same winds again, with other particles: nobody can be closer than this
    nudged = tested + np.float32([1e-5, 0, 0])
    sets = dict(truth=tested, again=nudged, far=far, cheap=tested)
    half = len(tested) // 2
    tasks = [(k, v) for k, w in sets.items() for v in (w[:half], w[half:])]
    made = run_jobs(careful_runs, tasks, tasks_per_process=1)
    truth, again, far_truth, cheap = (
        np.concatenate([np.array(m["rows"]) for m in made if m["name"] == k])
        for k in sets
    )
    parts = run_jobs(
        runs_to_learn, [(k,) for k in range(CONFIG["parts"])], tasks_per_process=1
    )
    pool = {k: [pair for p in parts for pair in p[k]] for k in ("train", "val")}
    drawn = np.array([w for pairs in pool.values() for w, _ in pairs])
    if len(np.unique(drawn, axis=0)) < len(drawn):
        raise ValueError("two runs share their wind: space the seeds of the parts")
    error = lambda a, b: [
        float(emulator_relative_error(x[None, None], y[None, None]))
        for x, y in zip(a, b, strict=True)
    ]
    still = straight(tested, Footprints())
    errors = dict(
        again=error(again, truth),
        cheap=error(cheap, truth),
        straight=error(still, truth),
    )
    table = []
    for cases in CONFIG["cases"]:
        network, splines, took = learn(cases, pool)
        fast = eqx.filter_jit(
            jax.vmap(lambda w, n=network: emulated_footprint(n, w, COLUMN)[0])
        )
        ours = np.asarray(fast(jnp.asarray(tested)))
        plain = {k: np.maximum(f(scaled(tested)), 0) for k, f in splines.items()}
        table.append(
            dict(
                cases=cases,
                **took,
                network=error(ours, truth),
                **{k: error(v, truth) for k, v in plain.items()},
                far=dict(
                    network=error(np.asarray(fast(jnp.asarray(far))), far_truth),
                    **{
                        k: error(np.maximum(f(scaled(far)), 0), far_truth)
                        for k, f in splines.items()
                    },
                ),
            )
        )
        print(
            cases,
            took,
            *[
                round(float(np.median(table[-1][k])), 3)
                for k in ("network", "between", "smooth")
            ],
            flush=True,
        )
    many = jnp.asarray(np.repeat(tested, 50, 0))
    pixel = Pixel(CONFIG["particles"])
    speed = dict(
        network=median_seconds(lambda: fast(many).block_until_ready()) / len(many),
        between=median_seconds(lambda: splines["smooth"](scaled(tested))) / len(tested),
        particles=median_seconds(lambda: np.asarray(pixel.step(tested[0], pixel.dt))),
    )
    ways = dict(particles=truth, network=ours, **plain, straight=still)
    named = name_sites(ways, rng)
    # the network, as small numbers for the browser
    layers = [
        dict(weight=np.asarray(l.weight).tolist(), bias=np.asarray(l.bias).tolist())
        for l in network.network.layers
    ]
    # the shown wind turns a lot
    shown = int(np.abs(tested[:, 2]).argmax())
    save(
        "emulator",
        errors=errors,
        table=table,
        speed=speed,
        sites=named,
        total={k: (v.sum(1) / truth.sum(1)).tolist() for k, v in ways.items()},
        winds=tested.tolist(),
        shown=dict(
            wind=tested[shown].tolist(),
            **{k: v[shown].tolist() for k, v in ways.items()},
        ),
        network=dict(
            layers=layers,
            mean=network.input_mean.tolist(),
            scale=network.input_scale.tolist(),
            out=float(network.footprint_scale),
        ),
        far=dict(
            truth=far_truth[shown].tolist(),
            network=np.asarray(fast(jnp.asarray(far)))[shown].tolist(),
        ),
    )
    print(
        {k: round(float(np.median(v)), 3) for k, v in errors.items()},
        speed,
        named,
    )
