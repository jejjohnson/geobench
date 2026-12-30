"""How much of the first wave at the recorders a run misses. The slip, the zero of each recorder and the speed of the waves are taken as they fit best."""

import jax
import jax.numpy as jnp
import numpy as np
from ocean import CONFIG as OCEAN
from ocean import HERE, simulate

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WINDOWS = {str(k): v for k, v in CONFIG["windows"].items()}
STEP = OCEAN["every"] / 3600  # hours


def recorders():
    """Place, hours and height [cm] of every recorder."""
    with np.load(HERE / "data/recorders.npz") as file:
        return {
            str(s): dict(
                place=(float(p[0]), float(p[1]) % 360),
                hours=file[f"hours_{s}"],
                height=file[f"height_{s}"].astype(float),
            )
            for s, p in zip(file["station"], file["place"], strict=True)
        }


RECORDS = recorders()
SPOTS = tuple(RECORDS[s]["place"] for s in WINDOWS)


def seen(station, window):
    """A recorder's hours and heights, once a minute, in a window."""
    hours = np.arange(np.ceil(window[0] / STEP), window[1] / STEP) * STEP
    return hours, np.interp(
        hours, RECORDS[station]["hours"], RECORDS[station]["height"]
    )


TIMES, HEIGHTS = zip(*(seen(s, w) for s, w in WINDOWS.items()), strict=True)
WEIGHTS = np.concatenate(
    [np.full(len(h), 1 / np.sqrt(((h - h.mean()) ** 2).sum())) for h in HEIGHTS]
)
SLOWER = jnp.linspace(*CONFIG["slower"])


def one_row(parts):
    """The windows of all recorders in a row, without their means, so that the recorders' own row has the length 1."""
    return (
        jnp.concatenate([p - p.mean() for p in parts]) * WEIGHTS / np.sqrt(len(TIMES))
    )


OWN = np.asarray(one_row(HEIGHTS))


@jax.jit
def as_row(waves, slower):
    """A run, (minutes, recorders) [m], read in the windows, for waves that are slower than ours."""
    clock = jnp.arange(len(waves)) * STEP
    return one_row(
        [
            100 * jnp.interp(t / (1 + slower), clock, waves[:, r])
            for r, t in enumerate(TIMES)
        ]
    )


def mismatch(waves):
    """The same as `compare`, for every value of `SLOWER`."""

    def one(slower):
        x = as_row(waves, slower)
        slip = jnp.maximum(x @ OWN / (x @ x + 1e-9), 0.0)
        return jnp.sqrt(((OWN - slip * x) ** 2).sum()), slip

    return jax.vmap(one)(SLOWER)


@jax.jit
def compare(waves):
    """Of a run for a slip of 1 m, (minutes, recorders) [m]: the share of the wave that it misses, the slip [m] and how much slower the waves are.

    The share is √(mean over the recorders of |reading - run|² / |reading|²), both without their mean over the window.
    """
    shares, slips = mismatch(waves)
    k = shares.argmin()
    return jnp.array([shares[k], slips[k], SLOWER[k]])


def run(source):
    """One run and its comparison: share that is missed, slip, how much slower."""
    return np.asarray(compare(simulate(source, "near", SPOTS).astype(float)))


def batch(sources):
    """Many runs, one after the other."""
    return dict(count=len(sources), said=[run(source).tolist() for source in sources])
