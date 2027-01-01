"""The numbers of tutorial 21.2: a leak that changes, found from pictures with the grid
model run backwards. Writes `fits/changing.json`."""

import jax
import jax.numpy as jnp
import numpy as np
from inversion import shared_out
from plumax.lagrangian.inversion import matern32_covariance
from scipy.fft import dctn
from scipy.stats import norm
from sky import HERE, save
from window import (
    CONFIG as WINDOW,
    HOUR,
    MINUTE,
    RATES,
    SIZE,
    TIMES,
    grid_model,
    true_rate,
)

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
NOISE, AIR = WINDOW["noise"], WINDOW["background"]
PRIOR = WINDOW["prior"]
TRUE = true_rate(RATES)
COUNT = len(RATES)
MIDDLE = np.full(COUNT, PRIOR["mean"])
BEFORE = np.asarray(
    matern32_covariance(
        RATES, variance=PRIOR["spread"] ** 2, length_scale=PRIOR["minutes"] * MINUTE
    )
)
JUDGED, EVENT = (
    np.clip(RATES, low * MINUTE, high * MINUTE) == RATES
    for low, high in (CONFIG["hours"], CONFIG["event"])
)
KG = WINDOW["every"] * MINUTE / HOUR * EVENT  # from rates to the gas of the event [kg]
FAR = norm.ppf((1 + CONFIG["promise"]) / 2)


def waves(pictures):
    """Each picture as a sum of cosine waves (..., cross, along)."""
    return dctn(pictures, norm="ortho", axes=(-2, -1))


def picks(wait):
    """The pictures that a visit every so many minutes gives, without the one at 0."""
    step = round(wait / WINDOW["times"][2])
    return list(range(step, len(TIMES), step))


class Window:
    """The pictures of three hours, and the rates behind them [kg/h]: the smallest cost

    J(q) = ½ Σₖ ‖yₖ − Hₖ q‖²_R⁻¹ + ½ ‖q − qₐ‖²_B⁻¹

    with pictures as waves, whose errors don't know of each other.
    """

    def __init__(self, runs, shape, air=0.0):
        """Everything that doesn't depend on what is seen.

        Args:
            runs: H, the gas of each rate alone, kg m-2 for 1 kg/s.
            shape: how the error of the model is shared out over the waves, mean 1.
            air: how far off the gas that is always there can be [kg m-2].
        """
        # (time, rate, wave), for 1 kg/h
        self.runs = waves(np.moveaxis(runs, -1, 1)).reshape(len(TIMES), COUNT, -1)
        self.runs = self.runs / HOUR
        tries = np.r_[0, np.geomspace(*CONFIG["own"])]
        # the variance of each wave, for each size that the model's error can have
        self.sizes = NOISE**2 + tries[:, None] ** 2 * shape.ravel()
        self.levels = np.log(self.sizes[:, 1:]).sum(1)
        weights = self.sizes.copy()
        weights[:, 0] += air**2 * shape.size  # the same in all cells: the first wave
        self.weights = 1 / weights
        self.inner = np.einsum(
            "kiw,nw,kjw->knij", self.runs, self.weights, self.runs, optimize=True
        )

    def solve(self, seen, which, off):
        """The rates that make the cost smallest, and their covariance.

        Args:
            seen: the waves of each picture (time, wave).
            which: the pictures that count.
            off: for each picture, which of `sizes` holds.
        """
        inner, pull = np.linalg.inv(BEFORE), np.zeros(COUNT)
        for k in which:
            inner = inner + self.inner[k, off[k]]
            left = seen[k] - MIDDLE @ self.runs[k]
            pull += self.runs[k] @ (self.weights[off[k]] * left)
        bars = np.linalg.inv(inner)
        return MIDDLE + bars @ pull, bars

    def trusting(self, seen, which):
        """The rates if only the camera makes errors."""
        return self.solve(seen, which, np.zeros(len(TIMES), int))

    def honest(self, seen, which):
        """The rates if the model is off as well: how much is found by picture."""
        off = np.zeros(len(TIMES), int)
        for _ in range(CONFIG["rounds"]):
            rates, _ = self.solve(seen, which, off)
            for k in which:
                left = seen[k] - rates @ self.runs[k]
                # the first wave also holds the air, which has an error of its own
                cost = (left[1:] ** 2 / self.sizes[:, 1:]).sum(1) + self.levels
                off[k] = np.argmin(cost)
        return self.solve(seen, which, off)


def told(rates, bars):
    """A history with its bars, and the gas of the event."""
    return dict(
        rates=rates.tolist(),
        bar=np.sqrt(np.diag(bars)).tolist(),
        event=float(KG @ rates),
        event_bar=float(np.sqrt(KG @ bars @ KG)),
    )


def judge(found, longer=(1.0, 1.0)):
    """How far off some histories are, and how often their bars hold the truth, for bars
    that are so many times longer: of the rates, and of the event."""
    rates, bars = (np.array([f[n] for f in found]) for n in ("rates", "bar"))
    event, event_bar = (np.array([f[n] for f in found]) for n in ("event", "event_bar"))
    off, off_event = rates - TRUE, event - KG @ TRUE
    far = np.abs(off[:, JUDGED]) / bars[:, JUDGED]
    far_event = np.abs(off_event) / event_bar
    return dict(
        off=rms(off[:, JUDGED]),
        holds=float((far < FAR * longer[0]).mean()),
        event=np.quantile(event / (KG @ TRUE), [0.1, 0.5, 0.9]).tolist(),
        event_bar=float(np.median(event_bar) * longer[1] / (KG @ TRUE)),
        event_holds=float((far_event < FAR * longer[1]).mean()),
        # how much longer the bars must be to keep their promise here
        longer=[
            float(np.quantile(v, CONFIG["promise"]) / FAR) for v in (far, far_event)
        ],
    )


def one_by_one(pictures, wind):
    """A rate from each picture alone: the gas close to the well over the time that it
    took to get there [kg/h]. It is the mean leak of those last minutes."""
    source = WINDOW["source"][1]
    way = round(CONFIG["near"] / SIZE)
    gas = pictures[..., source : source + way].sum((-2, -1)) * SIZE**2
    return gas * wind / (way * SIZE) * HOUR


def backwards(pictures, runs, wind):
    """The slope of the misfit with each rate, in one run of the grid model backwards
    (its adjoint, which JAX writes) and from the 47 runs forwards: how far apart they
    are, as a share of the slope."""
    at = np.searchsorted(RATES, TIMES[1:])
    seen = pictures[1:].reshape(len(at), -1)
    model, start = grid_model(wind), jnp.asarray(MIDDLE / HOUR)
    misfit = lambda q: 0.5 * jnp.sum(((seen - model.predict(q)[at]) / NOISE) ** 2)
    back = np.asarray(jax.grad(misfit)(start))
    columns = runs[1:].reshape(-1, COUNT)
    left = (seen.ravel() - columns @ np.asarray(start)) / NOISE**2
    return rms(back + columns.T @ left) / rms(back)


def main():
    with np.load(HERE / "fits/runs.npz") as f:
        winds, runs = f["winds"], f["runs"].astype(float)
    with np.load(HERE / "fits/pictures.npz") as f:
        gas = f["gas"]  # (world, time, part, cross, along) for 1 kg/s
    usual, burst = WINDOW["leak"]["usual"], WINDOW["leak"]["burst"]
    torn = np.einsum("wtpyx,p->wtyx", gas, np.array([usual, burst, usual]) / HOUR)
    rng = np.random.default_rng(CONFIG["seed"])
    noise = rng.normal(size=torn.shape) * NOISE
    flat = lambda v: waves(v).reshape(*v.shape[:-2], -1)
    learn = np.arange(len(torn)) % 2 == 0
    smooth = np.einsum("tyxr,r->tyx", runs[1], TRUE / HOUR)

    # which waves the model is off in, from worlds whose leak we know
    left = (torn - smooth)[learn][:, 1:].reshape(-1, *smooth.shape[1:])
    left = left / np.sqrt(np.mean(left**2, (1, 2), keepdims=True))
    shape = shared_out(list(left), np.zeros(smooth.shape[1:]))
    model, even = Window(runs[1], shape), Window(runs[1], np.ones_like(shape))
    every, shown = picks(CONFIG["waits"][0]), CONFIG["shown"]
    out = dict(rates=(RATES / MINUTE).tolist(), true=TRUE.tolist(), kg=float(KG @ TRUE))

    # a world that the model knows
    calm = smooth + noise[0]
    out["calm"] = {
        str(w): told(*model.trusting(flat(calm), picks(w))) for w in CONFIG["waits"]
    }
    out["backwards"] = backwards(calm, runs[1], float(winds[1]))

    # the gas of the shown world, and when the gas in one of the model's pictures left
    k = CONFIG["tape"]
    out["film"] = dict(
        torn=(torn + noise)[shown].tolist(),
        smooth=smooth.tolist(),
        tape=(runs[1][k] / runs[1][k].sum()).reshape(-1, COUNT).tolist(),
        taken=float(TIMES[k] / MINUTE),
    )

    # torn gas
    seen = flat(torn + noise)
    out["torn"] = {}
    for wait in CONFIG["waits"]:
        which, some = picks(wait), {}
        for name, solve in dict(
            noise=model.trusting, cells=even.honest, waves=model.honest
        ).items():
            found = np.array([told(*solve(s, which)) for s in seen])
            longer = judge(found[learn])["longer"]
            some[name] = judge(found[~learn]) | dict(
                shown=found[shown],
                checked=judge(found[~learn], longer) | dict(by=longer),
            )
        out["torn"][str(wait)] = some

    # a rate from each picture alone, and straight lines in between
    alone = one_by_one(torn + noise, float(winds[1]))
    out["alone"] = dict(times=(TIMES / MINUTE).tolist(), shown=alone[shown].tolist())
    for wait in CONFIG["waits"]:
        at = picks(wait)
        lines = np.array([np.interp(RATES, TIMES[at], a[at]) for a in alone[~learn]])
        out["alone"][str(wait)] = dict(
            off=rms((lines - TRUE)[:, JUDGED]),
            event=np.quantile(lines @ KG / (KG @ TRUE), [0.1, 0.5, 0.9]).tolist(),
        )

    # at the time of a picture, without those of the two jumps: one picture, the window,
    # and the mean of the window's last two rates, as one picture also gives a mean
    jumps = [WINDOW["leak"][k] * MINUTE for k in ("from", "to")]
    at = [k for k in every if TIMES[k] not in jumps]
    now = np.searchsorted(RATES, TIMES[at])
    rates = np.array([model.honest(s, every)[0] for s in seen[~learn]])
    mean = (rates[:, now] + rates[:, now - 1]) / 2
    out["alone"]["now"] = {
        name: rms(some - TRUE[now])
        for name, some in dict(
            alone=alone[~learn][:, at], window=rates[:, now], mean=mean
        ).items()
    }

    # the wrong wind
    out["winds"] = []
    for wind, run in zip(winds, runs, strict=True):
        other = Window(run, shape)
        out["winds"].append(
            dict(
                wind=float(wind / winds[1]),
                shown=told(*other.honest(seen[shown], every)),
            )
            | judge([told(*other.honest(s, every)) for s in seen[~learn]])
        )

    # gas that was already there
    air = rng.normal(size=(len(torn), len(TIMES))) * AIR
    dirty = flat(torn + noise + air[..., None, None])
    aware = Window(runs[1], shape, AIR)
    out["air"] = {
        name: judge([told(*way.honest(s, every)) for s in some[~learn]])
        | dict(shown=told(*way.honest(some[shown], every)))
        for name, some, way in (
            ("none", seen, model),
            ("forgotten", dirty, model),
            ("found", dirty, aware),
        )
    }
    save("changing", out)


if __name__ == "__main__":
    main()
