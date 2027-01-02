"""The ensemble way: a crowd of worlds that is carried forwards once, and pulled towards
the satellite every half month, box by box. Writes `fits/filter_<name>.npz`. Run as

    uv run python run_filter.py <name>

with the names of the configuration. Two stories ride with every crowd, since its
spread doesn't depend on the numbers that are measured: the real year and a known world.
"""

import sys
import time
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
from beliefs import CONFIG as BELIEFS, apart, in_space, sizes, tents
from inverse import responses
from run_responses import CONFIG as RUNS
from straight import air, forward
from trust import real, settled
from truth import added
from world import (
    DAYS,
    HERE,
    MONTHS,
    PPB,
    TG,
    field,
    load,
    losses,
    month_sum,
    sources,
    weather,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
KINDS = ("rest", "wetlands")
STORIES = ("real", "known")
WINDOW = MONTHS * 2 + (
    np.arange(365) - np.concatenate([[0], np.cumsum(DAYS)])[MONTHS] >= 15
)  # two in each month


def taper(far):
    """Gaspari and Cohn's bell, one at 0 and nothing from 2 on."""
    near = 1 - 5 / 3 * far**2 + 5 / 8 * far**3 + far**4 / 2 - far**5 / 4
    with np.errstate(divide="ignore"):
        away = (
            4
            - 5 * far
            + 5 / 3 * far**2
            + 5 / 8 * far**3
            - far**4 / 2
            + far**5 / 12
            - 2 / (3 * far)
        )
    return np.where(far < 1, near, np.where(far < 2, away, 0))


def weights(members, gap, trust):
    """The local answer in the space of the members: how to mix them for the mean of
    each story, and for the new members. `members` (member, look) hold departures from
    their mean, `gap` (story, look) what was measured less each story's forecast."""
    count = len(members)
    side = members * trust
    value, vector = np.linalg.eigh(side @ members.T + (count - 1) * np.eye(count))
    cov = (vector / value) @ vector.T
    root = (vector * np.sqrt((count - 1) / value)) @ vector.T
    return cov @ (side @ gap.T), root


class Crowd:
    """Members that are wrong in the ways that we believe in (`beliefs.py`)."""

    def __init__(self, rng, count):
        self.rng, self.count = rng, count
        eye = 1e-9 * np.eye(3312)
        self.root = [np.linalg.cholesky(in_space(k) + eye) for k in KINDS]
        self.size = [sizes(k) for k in KINDS]
        # how alike the errors of two half months are
        self.keep = np.array([np.exp(-0.5 / BELIEFS[k]["months"]) for k in KINDS])

    def draw(self):
        """Fluxes   [Tg a month], (member, kind, box), with mean zero."""
        out = [
            self.rng.standard_normal((self.count, 3312)) @ r.T * s
            for r, s in zip(self.root, self.size, strict=True)
        ]
        return self.centred(np.stack(out, 1))

    def centred(self, v):
        """Less the mean, with the spread that this costs put back."""
        return (v - v.mean(0)) * np.sqrt(self.count / (self.count - 1))

    def ahead(self, flux):
        """The next half month: a part of each error stays, the rest is new."""
        keep = self.keep[:, None]
        return keep * flux + np.sqrt(1 - keep**2) * self.draw()

    def fade(self, mean):
        """The means go back to the maps at the same pace."""
        return self.keep[:, None] * mean

    def air(self, below):
        """The first air   [ppb]."""
        walls = RUNS["belts"]
        parts = [
            below * ((a <= air.ROWS) & (b > air.ROWS))[:, None]
            for a, b in pairwise(walls)
        ]
        parts = np.stack([*parts, 1 - below])
        size = RUNS["start"] * BELIEFS["start"]
        by = self.centred(self.rng.standard_normal((self.count, len(parts))))
        return np.tensordot(by * size, parts, 1)


def usual_taps():
    """What the maps say, soils and all   [Tg in each month]."""
    every = sources()
    return every["rest"] + every["wetlands"] - month_sum(field("soils"))


def update(members, stories, shared, gap, trust, reach, spread):
    """Pull every box towards the looks around it. `members` (member, number, box) have
    mean zero, `stories` (story, number, box) are the means. `shared` (member, look) is
    what each member adds to the readings; `reach` (box, look) fades with distance."""
    for b in range(members.shape[-1]):
        some = reach[b] > 1e-3
        if not some.any():
            continue
        mix, root = weights(shared[:, some], gap[:, some], trust * reach[b, some])
        old = members[:, :, b].copy()
        stories[:, :, b] += mix.T @ old
        new = root @ old
        before, after = old.std(0), new.std(0)
        grow = 1 + spread * (before / np.maximum(after, 1e-30) - 1)
        members[:, :, b] = new * np.where(before > 0, grow, 1)


def main(name):
    job = {**CONFIG["usual"], **CONFIG["runs"][name]}
    rng = np.random.default_rng(CONFIG["seed"])
    runs = responses()
    p = real(runs)
    winds, (warm, below) = load(), weather()
    loss = sum(losses(warm, below))
    e = np.load(HERE / "fits/eyes.npz")
    near = np.abs(air.ROWS[e["sat_box"] // 72]) <= BELIEFS["within"]
    day, box, sees = e["sat_day"][near], e["sat_box"][near], e["sat_sees_low"][near]
    offset = tents(air.ROWS[box // 72]) @ settled(runs, p)["offsets"]
    said = (e["sat_blended"] - e["sat_fixed_low"])[near] - offset
    trust = 1 / (2 * p.r[p.sat][0])  # a half month is trusted half as much as a month
    count, back = job["members"], job["lag"]
    crowd = Crowd(rng, count)
    first = crowd.air(below[0])
    flux = crowd.draw()  # (member, kind, box), Tg a month
    other = added()
    extra = sum(other.values())  # (month, 46, 72)
    maps_run = np.load(HERE.parent / "ftm-around-the-planet/fits/whole.npz")
    # the gases: the members and the stories are departures from the maps; then the maps
    # themselves, and what the known world has on top of them
    quiet = np.zeros((len(STORIES), 29, 46, 72))
    x = np.concatenate([first, quiet, maps_run["days"][:1], quiet[:1]])
    x = jnp.asarray(x, jnp.float32)
    n, last = len(x), count + len(STORIES)
    taps = usual_taps()
    mean = np.zeros((len(STORIES), 2, 3312))
    past_members, past_means = [], []
    reach = taper(apart() / job["radius"]) if job["radius"] else np.ones((3312, 3312))
    began, misfit = time.time(), []
    for w in range(24):
        days, m = np.flatnonzero(w == WINDOW), w // 2
        rows = np.flatnonzero(np.isin(day, days))
        boxes, at = np.unique(box[rows], return_inverse=True)
        share = 1 / np.bincount(at)[at]
        flow = np.concatenate([flux, mean]).sum(1).reshape(-1, 46, 72)
        tap = np.zeros((n, 29, 46, 72), np.float32)
        tap[:last, 0] = flow
        tap[last, 0], tap[last + 1, 0] = taps[m], extra[m]
        tap = jnp.asarray(tap * TG * PPB / (DAYS[m] * 86400), jnp.float32)
        gone = jnp.broadcast_to(jnp.asarray(loss[m], jnp.float32), x.shape)
        seen, told = np.zeros((n, len(boxes))), np.zeros(len(boxes))
        for d in days:
            x, daily = forward(x, air.day_of(winds, d, jnp.float32), tap, gone)
            mine = day[rows] == d
            here = rows[mine]
            part = np.asarray(daily).reshape(n, 29, -1)[:, :, box[here]]
            value = np.einsum("glo,ol->go", part, sees[here]) * share[mine]
            np.add.at(seen.T, at[mine], value.T)
            np.add.at(told, at[mine], said[here] * share[mine])
        noise = rng.standard_normal(len(boxes)) / np.sqrt(trust)
        truth = np.stack([told - seen[last], seen[last + 1] + noise])
        gap = truth - seen[count:last]
        # one long vector for each box: its air, its flux now, and its flux before
        x = np.array(x)
        pile = lambda air_, now, old: np.concatenate(
            [air_.reshape(len(air_), 29, -1), now, *old], 1
        ).astype(float)
        members = pile(x[:count], flux, past_members[-back:] if back else [])
        stories = pile(x[count:last], mean, past_means[-back:] if back else [])
        update(
            members, stories, seen[:count], gap, trust, reach[:, boxes], job["spread"]
        )
        x[:count] = members[:, :29].reshape(count, 29, 46, 72)
        x[count:last] = stories[:, :29].reshape(-1, 29, 46, 72)
        x = jnp.asarray(x)
        flux, mean = members[:, 29:31], stories[:, 29:31]
        for k in range(min(back, w)):
            at_k = slice(31 + 2 * k, 33 + 2 * k)
            past_members[w - min(back, w) + k] = members[:, at_k]
            past_means[w - min(back, w) + k] = stories[:, at_k]
        past_members.append(flux)
        past_means.append(mean)
        misfit.append([np.sqrt((g**2).mean()) for g in gap])
        print(w, np.round(misfit[-1], 1), round(time.time() - began), flush=True)
        flux, mean = crowd.ahead(flux), crowd.fade(mean)
    np.savez_compressed(
        HERE / f"fits/filter_{name}.npz",
        members=np.stack(past_members, 1).astype(
            np.float32
        ),  # (member, window, kind, box)
        means=np.stack(past_means, 1).astype(np.float32),  # (story, window, kind, box)
        misfit=np.array(misfit),
    )


if __name__ == "__main__":
    main(sys.argv[1])
