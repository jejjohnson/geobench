"""Say what each alarm of the filter was: one bad reading, a jump of the sensor, or a wave.

    pixi run dvc repro reports/gp-tide-stream/dvc.yaml:explain

A bank of Kalman filters (gaussx's `filter_bank_step`) starts from the note of ten minutes before the alarm and hears
the readings until 30 minutes after it. Writes `fits/named.csv` (every alarm and the chance of each explanation),
`fits/jumps.csv` (jumps that were added to quiet readings) and `fits/named.npz` (three alarms for the figure).
Needs its own environment, `needs.txt`.
"""

import os

from geobench.tutorials.settings import read_settings


os.environ["XLA_FLAGS"] = (
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"  # one process per core instead
)
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from compare import END, FAR
from model import (
    BIG,
    HERE,
    HOUR,
    OLDER,
    STEP,
    alarm,
    listen,
    move,
    readings,
    sea,
    sweep,
)


CONFIG = read_settings(__file__)


jax.config.update("jax_enable_x64", True)

AFTER = CONFIG["after"]  # readings: 30 minutes to decide
SLOTS = CONFIG["slots"]
SURE = CONFIG["sure"]
CHANCE = CONFIG["chance"]  # that something starts at a reading, for each of the three
STAGES, GOES_ON = (
    CONFIG["stages"],
    CONFIG["goes_on"],
)  # a jump takes up to 8 readings, 4 in the typical case
LEVEL = CONFIG["level"]  # the level in the state, after six tides of four numbers
QUIET, BAD, AFTER_BAD, JUMP = (
    CONFIG["quiet"],
    CONFIG["bad"],
    CONFIG["after_bad"],
    CONFIG["jump"],
)
JUMPED, WAVE = JUMP + STAGES, JUMP + STAGES + 1
MODES = WAVE + 1
NAMES = ("nothing", "bad reading", "jump", "wave")
JUMPS_CM, MINUTES = CONFIG["jumps_cm"], CONFIG["minutes"]
PER_STATION, SEED = CONFIG["per_station"], CONFIG["seed"]
LEAD_IN, FOLLOW = HOUR, CONFIG["follow_hours"] * HOUR
SHOWN = {
    "wave": ("46411", "tsunami of 11 March"),
    "jump": ("21415", "quiet"),
    "small": ("21414", "tsunami of 9 March"),
}


def root(covariance):
    """L with L Lᵀ = covariance, which may have zero rows."""
    values, vectors = np.linalg.eigh(covariance)
    return vectors * np.sqrt(np.maximum(values, 0))


def explanations(big, size):
    """What each mode does. The state always has room for the wave, but only the wave's mode kicks it."""
    A, Q = move(big, STEP)
    calm = Q.copy()
    calm[-2:], calm[:, -2:] = 0, 0
    moving = calm.copy()
    moving[LEVEL, LEVEL] += size**2 * (1 - GOES_ON)
    kicks = np.repeat(root(calm)[None], MODES, 0)
    kicks[JUMP:JUMPED], kicks[WAVE] = root(moving), root(Q)
    noise = np.full(MODES, big["R"])
    noise[BAD] += size**2
    turn = np.zeros((MODES, MODES))
    turn[QUIET, [QUIET, BAD, JUMP, WAVE]] = 1 - 3 * CHANCE, CHANCE, CHANCE, CHANCE
    turn[[BAD, AFTER_BAD, JUMPED, WAVE], [AFTER_BAD, AFTER_BAD, JUMPED, WAVE]] = 1
    for stage in range(JUMP, JUMPED - 1):
        turn[stage, [stage + 1, JUMPED]] = GOES_ON, 1 - GOES_ON
    turn[JUMPED - 1, JUMPED] = 1
    rule = np.repeat(A[None], MODES, 0)
    with np.errstate(divide="ignore"):
        parts = (
            rule,
            kicks,
            np.sqrt(noise)[:, None, None],
            rule,
            np.zeros((MODES, len(A))),
            kicks,
            np.log(turn),
        )
    return gi.FilterBankModes(*map(jnp.asarray, parts))


@jax.jit
def run(modes, H, mean, chol, y):
    """The chance of each mode after every reading, and the last note of the whole bank."""

    def step(state, reading):
        state = gi.filter_bank_step(state, modes, H, reading[None])
        return state, gi.filter_bank_moments(state, num_modes=MODES)[2]

    start = gi.filter_bank_init(mean, chol, jnp.log(jnp.eye(MODES)[QUIET]), size=SLOTS)
    state, chance = jax.lax.scan(step, start, y)
    return gi.filter_bank_moments(state, num_modes=MODES)[0], chance


def setup():
    settings = pd.read_csv(HERE / "fits/settings.csv").set_index(["model", "setting"])[
        "best"
    ]
    ours, wave = settings["with ripples"].to_dict(), settings["the wave"].to_dict()
    model, big = sea(**ours), sea(**ours, **wave)
    return model, big, explanations(big, wave["wave"])


def explain(job):
    """The four chances after each reading from the restart on, and the note at the end without the wave."""
    y, mean, P = job
    _, big, modes = setup()
    D = len(mean)
    chol = np.zeros((len(big["H"]),) * 2)
    chol[:D, :D] = root(P)
    note, chance = run(
        modes,
        jnp.asarray(big["H"])[None],
        jnp.append(mean, jnp.zeros(2)),
        jnp.asarray(chol),
        jnp.asarray(y),
    )
    chance = np.asarray(chance)
    ends = np.split(chance, [BAD, JUMP, WAVE], 1)
    return np.stack([part.sum(1) for part in ends], 1), np.asarray(note)[:D]


def verdict(chance):
    """The name after 30 minutes, if it is sure, and how long after the alarm it became and stayed sure."""
    best = int(chance[-1].argmax())
    unsure = np.flatnonzero(chance[OLDER - 1 :, best] < SURE)
    since = unsure[-1] + 1 if len(unsure) else 0
    sure = chance[-1, best] >= SURE
    return (
        (NAMES[best] if sure else "undecided"),
        (since * STEP * 60 if sure else np.nan),
        *chance[-1],
    )


def added_jumps(model, plan, y, means, stations, rings):
    """Quiet readings with a jump added: (what it is, the readings, the notes before the first)."""
    rng = np.random.default_rng(SEED)
    for minutes in MINUTES:
        for size in JUMPS_CM:
            for i, station in enumerate(stations):
                mine = rings.loc[rings["station"] == station, "hour"].to_numpy() * HOUR
                found = 0
                while found < PER_STATION:
                    at = int(rng.integers(72 * HOUR, round(BIG * HOUR) - FAR - FOLLOW))
                    if (np.abs(mine - at) < 8 * HOUR).any():
                        continue
                    found += 1
                    ramp = np.clip(
                        (np.arange(LEAD_IN + FOLLOW) - LEAD_IN + 1) / (4 * minutes),
                        0,
                        1,
                    )
                    piece = (
                        y[i, at - LEAD_IN : at + FOLLOW]
                        + rng.choice([-1, 1]) * size * ramp
                    )
                    yield (
                        (minutes, size, station, at * STEP),
                        piece,
                        means[i, at - LEAD_IN - 1],
                    )


def hour_ahead(model, notes, y, start):
    """The typical error of a forecast one hour ahead, over the three hours from `start`."""
    A, _ = move(model, HOUR * STEP)
    return np.sqrt(
        np.mean(
            (
                notes[: 3 * HOUR] @ (A.T @ model["H"])
                - y[start + HOUR : start + 4 * HOUR]
            )
            ** 2
        )
    )


if __name__ == "__main__":
    stations, y, _ = readings()
    y = y[:, :END]
    model, _, _ = setup()
    plan = sweep(model, np.ones(END, bool))
    means, _ = listen(model, plan, y)
    rings = (
        pd.read_csv(HERE / "fits/rings.csv", dtype={"station": str})
        .query("method == 'filter'")
        .reset_index(drop=True)
    )
    starts = [
        (stations.index(a.station), round(a.hour * HOUR) - OLDER)
        for a in rings.itertuples()
    ]
    jobs = [
        (y[i, s + 1 : s + 1 + OLDER + AFTER], means[i, s], plan["P"]) for i, s in starts
    ]

    steady = {"gains": np.repeat(plan["gains"][-1:], LEAD_IN + FOLLOW, 0)}
    cases = []
    for what, piece, note in added_jumps(model, plan, y, means, stations, rings):
        notes, surprise = listen(model, steady, piece, note)
        late = np.flatnonzero(
            alarm(surprise / np.sqrt(plan["S"][-1]))[2][0, LEAD_IN : LEAD_IN + HOUR]
        )
        k = LEAD_IN + late[0] if len(late) else None
        cases.append((what, piece, notes[0], k))
        if k is not None:
            jobs.append(
                (piece[k - OLDER + 1 : k + 1 + AFTER], notes[0, k - OLDER], plan["P"])
            )
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn")) as pool:
        answers = list(pool.map(explain, jobs, chunksize=8))

    columns = ["named", "sure_after_min", *(name.replace(" ", "_") for name in NAMES)]
    named = pd.DataFrame(
        [verdict(chance) for chance, _ in answers[: len(rings)]], columns=columns
    )
    pd.concat([rings[["station", "cause", "hour"]], named], axis=1).to_csv(
        HERE / "fits/named.csv", index=False
    )

    rest, rows = iter(answers[len(rings) :]), []
    for what, piece, notes, k in cases:
        if k is None:
            rows.append((*what, "no alarm"))
            continue
        chance, note = next(rest)
        end = k + AFTER + 1
        going_on, _ = listen(
            model,
            {"gains": steady["gains"][: 3 * HOUR]},
            piece[end : end + 3 * HOUR],
            note,
        )
        rows.append(
            (
                *what,
                *verdict(chance),
                hour_ahead(model, going_on[0], piece, end),
                hour_ahead(model, notes[end:], piece, end),
            )
        )
    columns = [
        "minutes",
        "jump_cm",
        "station",
        "hour",
        *columns,
        "bank_1h_cm",
        "filter_1h_cm",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(HERE / "fits/jumps.csv", index=False)

    out = {}
    for name, (station, cause) in SHOWN.items():
        j = rings.index[(rings["station"] == station) & (rings["cause"] == cause)][0]
        i, s = starts[j]
        tide, _ = listen(
            model,
            {"gains": np.zeros((OLDER + AFTER, len(model["H"])))},
            jobs[j][0],
            means[i, s],
        )
        out[f"{name}_height"], out[f"{name}_chance"] = (
            jobs[j][0] - tide[0] @ model["tide"],
            answers[j][0],
        )
    np.savez_compressed(HERE / "fits/named.npz", **out)
    print(pd.read_csv(HERE / "fits/named.csv").groupby(["cause", "named"]).size())
    print(
        pd.read_csv(HERE / "fits/jumps.csv")
        .groupby(["minutes", "jump_cm", "named"])
        .size()
        .unstack(fill_value=0)
    )
