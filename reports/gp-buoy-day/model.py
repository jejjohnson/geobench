"""The water at NOAA buoy 42001 as a slow part, a day and a rest, in one short state."""

from pathlib import Path

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd


jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
DAY = 144  # steps of 10 minutes
STEP = 1 / DAY  # days
LONGITUDE = -89.66  # degrees east
SUNRISE, SATELLITE, NIGHT, WARMEST = 6.5, 13.5, 1.5, 16.5  # solar time, hours
HALF = pd.Timestamp("2023-07-01")
JUNE = pd.Timestamp("2023-06-05"), pd.Timestamp("2023-06-19")
NAMES = ("slow", "slow_memory", "steady", "day", "shape", "change", "rough", "rough_memory", "noise")
# sizes in °C, memories in days, no unit for the shape
STARTS = {  # the score has more than one peak: a rest that lasts for days, or one of some hours
    "slow rest": dict(slow=0.8, slow_memory=7.0, steady=0.2, day=0.2, shape=1.0, change=10.0, rough=0.18, rough_memory=0.3, noise=0.055),
    "fast rest": dict(slow=1.6, slow_memory=15.0, steady=0.36, day=0.23, shape=2.0, change=0.84, rough=0.08, rough_memory=0.08, noise=0.02),
}
# harmonics, and the kernel of the slow part with the numbers it takes
MODELS = {"page": (4, "rbf", 4), "one": (1, "rbf", 4), "matern": (4, "matern", 2), "flat": (None, "rbf", 4), "loose": (4, "rbf", 4)}
WITHOUT = {"flat": ("steady", "day", "shape", "change"), "loose": ("steady",)}  # settings that a model does not have


def read():
    """Water and wind on every step of the year, NaN where there is no reading."""
    table = pd.read_csv(HERE / "data/buoy.csv")
    table.columns = ["time", "water", "wind"]
    table["time"] = pd.to_datetime(table["time"]).dt.tz_localize(None)
    every = pd.date_range("2023-01-01", "2024-01-01", freq="10min", inclusive="left")
    return table.drop_duplicates("time").set_index("time").reindex(every)


def solar_steps(hour, days=365):
    """The step of `hour` in solar time, for each solar day that starts in the year (UTC)."""
    first = round((hour - LONGITUDE / 15) / 24 * DAY)
    steps = first + DAY * np.arange(days)
    return steps[steps < 365 * DAY]


def looks(steps):
    """True at the two passes of a satellite, 01:30 and 13:30 solar time."""
    first = round(-LONGITUDE / 15 / 24 * DAY)
    of_day = (np.asarray(steps) - first) % DAY
    return np.isin(of_day, [round(h / 24 * DAY) for h in (NIGHT, SATELLITE)])


def sea(theta, model="page"):
    """f(t) = slow(t) + day(t) + rest(t)."""
    harmonics, slow_kind, numbers = MODELS[model] if isinstance(model, str) else model
    s = {name: jnp.asarray(value, dtype=float) for name, value in theta.items()}
    if slow_kind == "rbf":
        slow = gi.RBFSDE(s["slow"] ** 2, s["slow_memory"], order=numbers)
    else:
        slow = gi.MaternSDE(s["slow"] ** 2, s["slow_memory"], order=numbers - 1)
    rough = gi.MaternSDE(s["rough"] ** 2, s["rough_memory"], order=0)
    if harmonics is None:
        return gi.SumSDE((slow, rough))
    clock = gi.PeriodicSDE(jnp.asarray(1.0), s["shape"], jnp.asarray(1.0), n_harmonics=harmonics)
    day = gi.ProductSDE(gi.MaternSDE(s["day"] ** 2, s["change"], order=1), clock)
    if "steady" not in s:
        return gi.SumSDE((slow, day, rough))
    steady = gi.PeriodicSDE(s["steady"] ** 2, s["shape"], jnp.asarray(1.0), n_harmonics=harmonics)
    return gi.SumSDE((slow, day, steady, rough))


def forward(theta, model, y, seen):
    """One way through the record: the filter's notes, and the matrix of one step."""
    kernel = sea(theta, model)
    A, Q = kernel.discretise(jnp.asarray(STEP))
    H = kernel.sde_params().H
    noise = jnp.asarray(theta["noise"], dtype=float) ** 2 * jnp.eye(1)
    start = jnp.zeros(kernel.state_dim), kernel.initial_covariance()
    data = jnp.where(seen, y, 0.0)[:, None]
    return gi.kalman_filter(A, H, Q, noise, data, *start, mask=jnp.asarray(seen)), A


def score(theta, model, y, seen):
    return forward(theta, model, y, seen)[0].log_likelihood


def both_ways(theta, model, y, seen):
    """Mean and covariance of the state at every step, given all readings."""
    notes, A = forward(theta, model, y, seen)
    return gi.rts_smoother(notes, A)


def parts(theta, model="page"):
    """Vectors that read the slow sea (with hand 0), the turning hands and the rest off the state."""
    harmonics, _, numbers = MODELS[model]
    H = np.asarray(sea(theta, model).sde_params().H[0])
    place, hands = np.arange(len(H)), 2 * (harmonics + 1)
    # after the slow part: the heights of the hands that forget, then their speeds, the steady hands, and the rest
    turning = np.zeros(len(H), bool)
    for first in (numbers, numbers + 2 * hands)[: 2 if "steady" in theta else 1]:
        turning |= (place >= first + 2) & (place < first + hands)
    rest = place == len(H) - 1
    return H * ~(turning | rest), H * turning, H * rest


# ---- the kernels that we mean, for the dense formula
def rbf(gap, memory):
    return np.exp(-(gap**2) / (2 * memory**2))


def matern32(gap, memory):
    rate = np.sqrt(3) * np.abs(gap) / memory
    return (1 + rate) * np.exp(-rate)


def periodic(gap, shape):
    return np.exp(-2 * np.sin(np.pi * gap) ** 2 / shape**2)


def meant(theta, gap, slow=None, day=None):
    """The kernel of the readings without their noise; `slow` and `day` replace one factor."""
    slow = rbf(gap, theta["slow_memory"]) if slow is None else slow
    day = periodic(gap, theta["shape"]) if day is None else day
    rough = theta["rough"] ** 2 * np.exp(-np.abs(gap) / theta["rough_memory"])
    size = theta["steady"] ** 2 + theta["day"] ** 2 * matern32(gap, theta["change"])
    return theta["slow"] ** 2 * slow + size * day + rough
