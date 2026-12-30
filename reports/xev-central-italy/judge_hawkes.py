"""How long a record has to be: made quakes with known numbers, and the most likely numbers of each. Writes `fits/hawkes_judged.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.primitives import exp_hawkes_log_prob
from quakes import CONFIG as KEPT, DAYS, HERE, best, make, quakes, triple

from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


@jax.jit
def refit(times, mask, window):
    """The most likely numbers of a made record, by Newton's method on their logarithms, with pyrox-xtreme's likelihood."""
    start = jnp.log(jnp.array(KEPT["start_at"]["exponential"]))

    def loss(q):
        base, children, delay = jnp.exp(q)
        logs = exp_hawkes_log_prob(
            times, mask, window, base, children / delay, 1 / delay
        )
        return 0.5 * (((q - start) / KEPT["reach"]) ** 2).sum() - logs

    def step(q, _):
        slope, bend = jax.grad(loss)(q), jax.hessian(loss)(q)
        size, turn = jnp.linalg.eigh(bend)
        # downhill also where the loss bends the wrong way, and no step longer than 1
        move = turn @ ((turn.T @ slope) / jnp.maximum(jnp.abs(size), CONFIG["flat"]))
        move = move / jnp.maximum(1.0, jnp.abs(move).max())
        tries = q - move * 0.5 ** jnp.arange(CONFIG["halvings"])[:, None]
        values = jax.vmap(loss)(tries)
        return tries[jnp.nanargmin(values)], None

    q, _ = jax.lax.scan(step, start, None, length=CONFIG["steps"])
    return q, jnp.abs(jax.grad(loss)(q)).max()


def judged(truth, rng):
    """How well the three numbers come back from made records of some lengths."""
    out = {}
    for events, records, room in CONFIG["lengths"]:
        window = events * (1 - truth[1]) / truth[0]
        copy, time = make("exponential", truth, 0.0, window, records, rng)
        times = np.full((records, room), window)
        n = np.bincount(copy, minlength=records)
        if n.max() > room:
            raise ValueError("a made record has more events than places")
        place = np.arange(len(copy)) - np.repeat(np.cumsum(n) - n, n)
        times[copy, place] = time
        mask = np.arange(room) < n[:, None]
        q, slope = jax.lax.map(
            lambda a, w=window: refit(*a, w),
            (jnp.asarray(times), jnp.asarray(mask)),
            batch_size=CONFIG["batch"],
        )
        off = np.asarray(q) - np.log(truth)
        found = np.exp(np.asarray(q))
        out[events] = dict(
            days=float(window),
            stuck=float((np.asarray(slope) > CONFIG["slope"]).mean()),
            children=triple(found[:, 1]),
            children_error=rms(found[:, 1] - truth[1]),
            base_error=rms(off[:, 0]),
            delay_error=rms(off[:, 2]),
        )
        print(events, out[events])
    return out


if __name__ == "__main__":
    truth = best("exponential", quakes(), DAYS)
    out = judged(truth, np.random.default_rng(CONFIG["seed"]))
    (HERE / "fits/hawkes_judged.json").write_text(json.dumps(out, indent=1))
