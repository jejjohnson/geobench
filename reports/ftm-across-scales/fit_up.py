"""The numbers of tutorial 30.2: from single leaks to wide pixels. Four ways to put a field
of leaks on tilted pixels, what a leak adds to pixels of several sizes, and how to correct
for the leaks that nobody saw."""

import json

import numpy as np
from field import (
    ALONG,
    CONFIG as FIELD,
    DEGREE,
    EAST,
    HEAVY,
    HERE,
    NORTH,
    SIZE,
    SOUTH,
    WEST,
    chance,
    km,
    leaky,
    make_field,
    on_squares,
    read_sites,
    square,
    up,
    whole,
    winds,
)
from fit_account import survey
from flights import chance as plane_chance, middle_line
from functax.geometry import Axis, CurvilinearGrid, RectilinearGrid
from functax.interp import Conservative, Policies
from views import found

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]
GIVEN = json.loads((HERE / "fits/views.json").read_text())["real"]


def tilted(side, angle, shift):
    """Pixels of a tilted swath that covers the box: middles (km), rows by columns."""
    reach = np.hypot(*SIZE) / 2 + 2 * side
    a = np.arange(-reach, reach, side)
    u, v = np.meshgrid(a + shift[0] * side, a + shift[1] * side)
    c, s = np.cos(angle), np.sin(angle)
    return SIZE[0] / 2 + c * u - s * v, SIZE[1] / 2 + s * u + c * v


def four_ways(rate, step, side, angle, shift):
    """A map of fine squares (t/h each) on tilted pixels, by four rules: t/h a pixel."""
    rows, columns = rate.shape
    x = (np.arange(columns) + 0.5) * step[0]
    y = (np.arange(rows) + 0.5) * step[1]
    u, v = tilted(side, angle, shift)
    flux = rate / (step[0] * step[1])  # t/h from a km2
    fine = RectilinearGrid((Axis(x), Axis(y)))
    plan = Conservative().plan(
        fine, CurvilinearGrid(x=u, y=v), policies=Policies(outside="extrapolate")
    )
    shared = np.nan_to_num(np.asarray(plan(flux.T.ravel()))).reshape(u.shape) * side**2
    # the flux at the middle of the pixel, as it is there or between four neighbours
    i, j = v / step[1] - 0.5, u / step[0] - 0.5
    inside = (v > 0) & (v < SIZE[1]) & (u > 0) & (u < SIZE[0])
    near = [
        np.clip(np.round(k).astype(int), 0, n - 1) for k, n in ((i, rows), (j, columns))
    ]
    middle = np.where(inside, flux[near[0], near[1]], 0) * side**2
    i, j = np.clip(i, 0, rows - 1.001), np.clip(j, 0, columns - 1.001)
    a, b = i.astype(int), j.astype(int)
    p, q = i - a, j - b
    between = (
        flux[a, b] * (1 - p) * (1 - q) + flux[a + 1, b] * p * (1 - q)
        + flux[a, b + 1] * (1 - p) * q + flux[a + 1, b + 1] * p * q
    )  # fmt: skip
    between = np.where(inside, between, 0) * side**2
    # each fine square counts in full for every pixel that it touches
    half = [s / 2 for s in step]
    at = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    c, s = np.cos(angle), np.sin(angle)
    reach = np.hypot(*SIZE) / 2 + 2 * side
    owners = []
    for dx in (-half[0], half[0]):
        for dy in (-half[1], half[1]):
            d = at + [dx, dy] - SIZE / 2
            k = [
                np.floor((w + reach) / side - z + 0.5).astype(int)
                for w, z in ((c * d[:, 0] + s * d[:, 1], shift[0]), (-s * d[:, 0] + c * d[:, 1], shift[1]))
            ]  # fmt: skip
            owners.append(k[1] * u.shape[1] + k[0])
    owners = np.sort(np.stack(owners, 1), 1)
    first = np.c_[np.ones(len(at), bool), np.diff(owners, axis=1) > 0]
    touched = (first.sum(1) * rate.ravel()).sum()
    return dict(shared=shared, middle=middle, between=between), float(touched), (u, v)


def grids(rng):
    """The total of a field on tilted pixels over its true total, by rule."""
    sites, gas = read_sites()
    step = np.array([CONFIG["fine"] * ALONG, CONFIG["fine"] * DEGREE])
    out = {f"{s:g}": {} for s in CONFIG["pixels"]}
    show = None
    for n in range(CONFIG["tilts"]):
        field = make_field(sites, gas, rng)
        rate = on_squares(field["at"], field["rate"], CONFIG["fine"])
        rate = rate + on_squares(sites, field["small"], CONFIG["fine"])
        rate = rate.reshape(round((NORTH - SOUTH) / CONFIG["fine"]), -1)
        for side in CONFIG["pixels"]:
            angle, shift = rng.uniform(0, np.pi / 2), rng.uniform(0, 1, 2)
            if n == 0:
                angle = np.radians(CONFIG["tilt"])
            ways, touched, where = four_ways(rate, step, side, angle, shift)
            held = out[f"{side:g}"]
            for k, v in ways.items():
                held.setdefault(k, []).append(v.sum() / rate.sum())
            held.setdefault("touched", []).append(touched / rate.sum())
            if n == 0 and side == CONFIG["pixels"][0]:
                near = np.flatnonzero(
                    (abs(where[0] - SIZE[0] / 2) < SIZE[0] / 2 + side).ravel()
                    & (abs(where[1] - SIZE[1] / 2) < SIZE[1] / 2 + side).ravel()
                )
                show = dict(
                    side=side, tilt=CONFIG["tilt"], truth=float(rate.sum()),
                    at=np.stack(where, -1).reshape(-1, 2)[near].round(2).tolist(),
                    sums={k: float(v.sum()) for k, v in ways.items()} | dict(touched=touched),
                    **{k: v.ravel()[near].round(3).tolist() for k, v in ways.items()},
                    leaks=field["at"].round(1).tolist(), rate=(field["rate"] * 1e3).round().tolist(),
                )  # fmt: skip
    ranges = {
        side: {k: np.quantile(v, SPAN).tolist() for k, v in held.items()}
        for side, held in out.items()
    }
    return ranges, show


def corrections(rng):
    """Made fields seen by a point imager: blocks of several sizes, as they were seen and
    with three ways to make up for what was missed. The typical error over the mean."""
    sites, gas = read_sites()
    made = FIELD["made"]
    share = on_squares(sites, leaky(gas))
    people = on_squares(sites, 1.0)
    wrong = {}
    for _ in range(CONFIG["fields"]):
        field = make_field(sites, gas, rng)
        truth = whole(field, sites)
        for looks in CONFIG["looks"]:
            (speed, _), _ = winds(rng, looks)
            seen, each = np.zeros(len(truth)), np.zeros(len(truth))
            for s in speed:
                ok, read = found(field, s, rng)
                # a plume below the cut would stand for too many others
                ok &= read >= CONFIG["cut"] / 1e3
                seen += on_squares(field["at"][ok], read[ok]) / looks
                p = chance(read[ok], s)
                each += on_squares(field["at"][ok], read[ok] / p) / looks
            small = people * made["site"] / 1e3
            ways = dict(
                seen=seen,
                each=each,  # every find stands for its likes, where it is
                all=each + small,  # and the small sites by their number
                # what was missed goes to all sites, not to where something was found
                spread=seen + (each - seen).sum() * share + small,
                # the same with a wrong idea of who leaks: every site alike
                alike=seen + (each - seen).sum() * people / people.sum() + small,
            )
            for k, v in ways.items():
                for b in CONFIG["blocks"]:
                    wrong.setdefault((looks, k, b), []).append((up(v, b), up(truth, b)))
                wrong.setdefault((looks, k, 0), []).append((v.sum(), truth.sum()))
    out = {}
    for (looks, way, b), pairs in wrong.items():
        a, t = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        held = out.setdefault(f"{looks}", {}).setdefault(way, {})
        held.setdefault("errors", []).append(
            float(np.sqrt(((a - t) ** 2).mean()) / t.mean())
        )
        if b == 0:
            held["share"] = np.quantile(a / t, SPAN).tolist()
    return out


def real():
    """The plane's spring of 2024 brought up to the twelve wide squares, next to what two
    satellites with wide pixels have there, t/h."""
    s, step = survey(), FIELD["large"]
    at = km(s["lat"], s["lon"])
    n, p = s["at"].sum(0), plane_chance(s["rate"], s["wind"], middle_line())
    use = (s["rate"] >= CONFIG["cut"]) & (square(at) >= 0)
    part = s["rate"] / n / 1e3
    sites, _ = read_sites()
    small = on_squares(sites, FIELD["made"]["site"] / 1e3, step)
    area = up(np.array(GIVEN["methanesat"]["map"]))
    seen = on_squares(at[use], part[use], step)
    each = on_squares(at[use], (part / p)[use], step)
    rows = dict(
        seen=seen, missed=each - seen, small=small,
        area=area, globe=np.array(GIVEN["globe"]["map"]),
    )  # fmt: skip
    plane = each + small
    return {k: v.tolist() for k, v in rows.items()} | dict(
        alike={k: float(np.corrcoef(plane, rows[k])[0, 1]) for k in ("area", "globe")},
        sums={k: float(v.sum()) for k, v in rows.items()},
        corners=[SOUTH, NORTH, WEST, EAST],
    )


def diluted():
    """What one t/h adds on average to the pixel that it stands in, ppb: the gas that is
    inside, over the area. It takes half a pixel to leave."""
    speed = CONFIG["wind"]
    side = np.array(CONFIG["sides"])  # km
    return dict(
        sides=side.tolist(),
        ppb=(1e3 / 3600 / speed / (2 * side * 1e3) / HEAVY).tolist(),
        wind=speed, unit=HEAVY,
    )  # fmt: skip


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    ranges, show = grids(rng)
    out = dict(
        grids=ranges, show=show, tilts=CONFIG["tilts"], fields=CONFIG["fields"],
        corrections=corrections(rng), real=real(), diluted=diluted(),
        blocks=[*(np.array(CONFIG["blocks"]) * FIELD["small"] * DEGREE).tolist(), float(np.sqrt(SIZE.prod()))],
    )  # fmt: skip
    (HERE / "fits/up.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
