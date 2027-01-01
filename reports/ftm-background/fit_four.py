"""Tutorial 14.1: one plume over the fields of Flevoland, and four pictures of the ground without it."""

import numpy as np
from door import redraw, train
from ground import footprint, linear, load, places, plume, read_gas, spread
from light import save
from plumax.priors import per_tile_background
from surfaces import Simulator

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WAYS = ("neighbours", "bands", "simulated", "learned")


def neighbours(g, ln, hidden, where):
    """The middle of what lies around, square by square, for the pixels `where`."""
    row, column = np.indices(g.good.shape)
    square = row // CONFIG["tile"] * 1000 + column // CONFIG["tile"]
    use = g.good & np.isin(square, np.unique(square[where]))
    at = np.column_stack([column[use], row[use]]).astype(float)
    out = np.full((*g.good.shape, ln.shape[-1]), np.nan)
    seen = ~hidden[use]
    for b in range(ln.shape[-1]):
        values = ln[..., b][use]
        # hidden pixels take the middle of the ones that aren't, so that they don't pull
        out[use, b] = per_tile_background(np.where(seen, values, np.median(values[seen])), at, tile_m=float(CONFIG["tile"]))
    return out


def simulated(g):
    """The free bands say which surface and how much water; the light model says the rest. Not yet corrected: it learns nothing from the scene."""
    model = Simulator(g)
    z, water = model.fit(g.ln[g.good], g.noise[g.good])
    out = np.full((*g.good.shape, g.feels.sum()), np.nan)
    out[g.good] = model(z, water)[:, model.feels]
    return out, water


def doors(g, ln, seen, seed):
    """A door for each hidden part of the scene, from the pixels outside it that `seen` leaves."""
    used = g.feels | g.free
    made = []
    for k in range(g.fold.max() + 1):
        learn = g.good & seen & (g.fold != k)
        made.append(train(ln[learn][:, used], g.noise[learn][:, used], CONFIG["code"], CONFIG["steps"], seed + k)[0])
    return made


def learned(g, made, ln, where):
    """Pixels through the door of the part they are hidden in. `ln` (rows, columns, all bands)."""
    used = g.feels | g.free
    out = np.full((*g.good.shape, g.feels.sum()), np.nan)
    for k, one in enumerate(made):
        new = where & (g.fold == k)
        if new.any():
            out[new] = redraw(one, ln[new][:, used])[:, g.feels[used]]
    return out


def with_gas(g, gas):
    """The scene's ln light with a plume in it."""
    ln = g.ln.copy()
    ln[..., g.feels] += g.shadow(gas)
    return ln


if __name__ == "__main__":
    g = load(CONFIG["scene"])
    leak = CONFIG["leak"]
    gas = plume(g.good.shape, leak["source"], leak["towards"], leak["rate"], leak["wind"])
    inside = gas > CONFIG["outline"]
    _, hidden = footprint(gas, CONFIG["hidden"], CONFIG["grow"])
    ln, seen = with_gas(g, gas), ~hidden
    raw, water = simulated(g)
    line = lambda ln, seen: g.hide(linear(CONFIG["patterns"]), y=ln[..., g.feels], seen=seen)
    level = lambda guess, ln, seen: g.even(guess, y=ln[..., g.feels], seen=seen) - guess  # a mean error a band and column

    # everything that learns sees the scene with the plume in it, without the pixels around the plume
    made = doors(g, ln, seen, CONFIG["seed"])
    around, plain, bands = neighbours(g, g.y, hidden, g.good), learned(g, made, g.ln, g.good), line(ln, seen)
    levels = {n: level(v, ln, seen) for n, v in {"neighbours": around, "bands": bands, "simulated": raw, "learned": plain}.items()}
    clean = {"neighbours": around + levels["neighbours"], "bands": bands + levels["bands"], "simulated": raw + levels["simulated"], "learned": plain + levels["learned"]}
    cov = {n: np.cov((g.y - c)[g.good & seen].T) for n, c in clean.items()}

    def background(ln, hidden, where):
        """The four guesses for the same leak in another place. The line and the levels of the simulation learn again; the network and its levels keep what they learned, because forty times five trainings take hours."""
        seen = ~hidden
        again = line(ln, seen)
        return {
            "neighbours": neighbours(g, ln[..., g.feels], hidden, where) + levels["neighbours"],
            "bands": again + level(again, ln, seen),
            "simulated": raw + level(raw, ln, seen),
            "learned": learned(g, made, ln, where) + levels["learned"],
        }

    guess = {
        "neighbours": neighbours(g, ln[..., g.feels], hidden, g.good) + levels["neighbours"],
        "bands": clean["bands"],  # neither looks at the bands of methane where it guesses
        "simulated": clean["simulated"],
        "learned": learned(g, made, ln, g.good) + levels["learned"],
    }
    ways, maps = {}, {}
    for n in WAYS:
        error = (g.y - clean[n])[g.good]
        false, _ = read_gas(g, error, cov[n])
        found = np.full(g.good.shape, np.nan)
        found[g.good], sure = read_gas(g, (ln[..., g.feels] - guess[n])[g.good], cov[n])
        maps[n] = found
        ways[n] = dict(
            miss=float(np.sqrt((error**2).mean())),
            by_band=np.sqrt((error**2).mean(0)).tolist(),
            in_noises=float(np.median(np.sqrt((error / g.r[g.good]) ** 2).mean(1))),
            false=float(false.std()),
            false_middle=spread(false),
            here=float(np.nansum(found[inside]) / gas[inside & g.good].sum()),
        )
        print(n, {k: np.round(v, 3) for k, v in ways[n].items() if k != "by_band"})

    many = {n: [] for n in WAYS}
    for one in places(g, CONFIG["places"]["count"], CONFIG["places"]["seed"], leak, CONFIG["outline"]):
        _, hidden1 = footprint(one, CONFIG["hidden"], CONFIG["grow"])
        use = (one > CONFIG["outline"]) & g.good
        ln1 = with_gas(g, one)
        for n, b in background(ln1, hidden1, use).items():
            found, _ = read_gas(g, (ln1[..., g.feels] - b)[use], cov[n])
            many[n].append(float(found.sum() / one[use].sum()))
    for n in WAYS:
        print(n, "total read / true", np.mean(many[n]).round(3), np.std(many[n]).round(3))

    noise = np.median(g.r[g.good], 0)
    sharp = 1 / np.sqrt(((g.target / g.r[g.good]) ** 2).sum(1))  # if the background were known
    np.savez_compressed("fits/four.npz", gas=gas, rgb=g.rgb, good=g.good, **{f"map_{n}": m for n, m in maps.items()}, seen=ln[..., g.feels], truth=g.y, **{f"guess_{n}": b for n, b in guess.items()})
    save("four", dict(nm=g.nm[g.feels].tolist(), free=g.nm[g.free].tolist(), noise=noise.tolist(), target=g.target.tolist(), ways=ways, places=many, known_ground=float(np.median(sharp)), water=np.quantile(water, [0.05, 0.5, 0.95]).tolist(), raw=np.nanmean((g.y - raw)[g.good], 0).tolist(), pixels=int((inside & g.good).sum()), clouds=float(1 - g.good.mean()), light=np.exp(np.median(g.y[g.good], 0)).tolist()))
