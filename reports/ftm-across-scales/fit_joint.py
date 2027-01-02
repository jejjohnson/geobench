"""The numbers of tutorial 30.4: one estimate that every satellite has to agree with. The
unknowns are the large leaks and the small gas of each small square, and one offset for each
satellite. First on made fields, then on what the three really saw, tested with the plane."""

import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from field import (
    COLUMNS,
    CONFIG as FIELD,
    HERE,
    ROWS,
    chance,
    eyes,
    leaky,
    make_field,
    on_squares,
    read_sites,
    winds,
)
from fit_down import WIDE, gas_by_square, nats, plane
from fit_views import tanager
from spread import NINETY
from views import point_map, readings
from wide import AREA, CONFIG as MAP, LATS, LONS, Fit, slopes

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]
N = ROWS * COLUMNS
NAMES = ("point", "area", "globe")
GIVEN = json.loads((HERE / "fits/views.json").read_text())["real"]


def start(sites, gas, looser=None, who=None):
    """What is believed first, t/h: large leaks by what the sites make, small gas by their
    number. Each square may be off alone, and all of them together. The last entries are how
    far each satellite is off by a factor that is its own. `who` holds the large leaks, as
    shares of the sites, if it isn't the rule learned from the plane."""
    b = CONFIG["believe"]
    large = b["large"] * on_squares(sites, leaky(gas) if who is None else who)
    small = on_squares(sites, b["site"] / 1e3)
    mean = np.r_[large, small, np.zeros(len(NAMES))]
    cov = np.zeros((len(mean), len(mean)))
    for k, (m, c) in enumerate(((large, b["large_off"]), (small, b["small_off"]))):
        part = slice(k * N, (k + 1) * N)
        alone = (
            (c[0] * m) ** 2 + (b["lump"] * m if k == 0 else 0) + CONFIG["least"] ** 2
        )
        cov[part, part] = np.diag(alone) + c[1] ** 2 * np.outer(m, m)
    cov[2 * N :, 2 * N :] = np.diag(
        np.square(looser or [CONFIG["factor"]] * len(NAMES))
    )
    return mean, cov


def named(read, speeds, looks, believed):
    """The point imager's finds as readings of the large leaks: the mean gas that it found
    in each square, the share of the large gas that it finds, and the error of the two."""
    law = FIELD["made"]
    size = np.exp(np.linspace(-3, 3, 121) * law["spread"]) * law["middle"] / 1e3
    weight = np.exp(-0.5 * np.linspace(-3, 3, 121) ** 2)
    seen = np.mean([chance(size, s) for s in speeds], 0)
    gas = (weight * size).sum()
    share = (weight * size * seen).sum() / gas
    lump = (
        weight * size**2
    ).sum() / gas  # the leak that an average kilogram comes from
    off = np.exp(np.log(FIELD["point"]["misread"]) ** 2) - 1
    chancy = (weight * size**2 * seen * (1 - seen + off)).sum() / gas
    error = believed * chancy / looks  # which looks find it, and what they read
    error += (
        believed * lump * CONFIG["mixed"] ** 2 * share**2
    )  # big and small ones mixed
    return read, share, error + CONFIG["least"] ** 2


def together(data, prior, offsets=True, fitted=None):
    """The estimate from several satellites at once: one linear solve. `data` holds normal
    equations in the sum of both kinds of gas, or the finds of the point imager. A
    satellite's factor adds a share of the map that is believed first, not of the map that
    is fitted: the best pair of a map and a factor that multiply each other is a small map
    and a large factor. To show that, `fitted` holds the last answer, and the factor
    multiplies its map. Gives the middle and the covariance of everything."""
    mean, cov = prior
    usual = mean if fitted is None else fitted
    inverse = np.linalg.inv(cov)
    normal, pull = inverse.copy(), inverse @ mean
    for k, name in enumerate(NAMES):
        if name not in data:
            continue
        on = np.zeros((N, len(mean)))
        every = np.arange(N)
        if name == "point":
            read, share, error = data[name]
            map_, view = usual[:N], np.diag(share * np.ones(N))
            on[every, every] = share
            weigh, pulled = np.diag(1 / error), read / error
        else:
            weigh, pulled = data[name]
            map_, view = usual[:N] + usual[N : 2 * N], np.eye(N)
            on[every, every] = on[every, N + every] = 1
        on[:, 2 * N + k] = offsets * view @ map_
        if (
            fitted is not None
        ):  # a product of two unknowns, straight around the last answer
            on[:, : 2 * N] *= 1 + fitted[2 * N + k]
            pulled = pulled + weigh @ on[:, 2 * N + k] * fitted[2 * N + k]
        normal += on.T @ weigh @ on
        pull += on.T @ pulled
    solid = np.linalg.inv(normal)
    return solid @ pull, solid


def split(x, solid):
    """The map of all gas in small squares, its covariance, and the two kinds' totals."""
    both = np.c_[np.eye(N), np.eye(N), np.zeros((N, len(x) - 2 * N))]
    return both @ x, both @ solid @ both.T, (x[:N].sum(), x[N : 2 * N].sum())


BLOCK = (WIDE[None] == np.arange(WIDE.max() + 1)[:, None]).astype(float)


def judge(e, cov, truth):
    """Errors and whether the 90 % bars hold the truth, for wide squares and the whole."""
    out = dict(small=e - truth, wide=BLOCK @ (e - truth), whole=(e - truth).sum())
    if cov is not None:
        bar = NINETY * np.sqrt(np.diag(BLOCK @ cov @ BLOCK.T))
        out["wide_in"] = np.abs(out["wide"]) < bar
        out["whole_in"] = abs(out["whole"]) < NINETY * np.sqrt(cov.sum())
        out["whole_bar"] = NINETY * np.sqrt(cov.sum())
    return out


def look(rng, factors):
    """One made field and what three satellites read of it, each off by its own factor."""
    c = CONFIG["made"]
    sites, gas = read_sites()
    field = make_field(sites, gas, rng)
    large, small = (
        on_squares(field["at"], field["rate"]),
        on_squares(sites, field["small"]),
    )
    prior = start(sites, gas)
    maps, seen = point_map(field, c["looks"]["point"], rng)
    found = np.mean(maps, 0) * factors["point"]
    data = dict(
        point=named(found, [s for s, *_ in seen], c["looks"]["point"], prior[0][:N])
    )
    for name, eye in eyes().items():
        a, b, _ = readings(eye, field, sites, c["looks"][name], rng)
        a, b = (
            a / CONFIG["fewer"],
            b / CONFIG["fewer"],
        )  # a wrong wind is wrong everywhere
        data[name] = a, b * factors[name]
    return large, small, prior, data


def drawn(k):
    """The same with a field and readings that come from the belief itself, so that nothing
    about them is a surprise: how far the totals are off, over the true one, if the factor
    goes with the map believed first and with the map that is fitted."""
    rng = np.random.default_rng([CONFIG["seed"], 2, k])
    *_, prior, data = look(rng, dict.fromkeys(NAMES, 1.0))
    x = rng.multivariate_normal(*prior)
    large, both = x[:N], x[:N] + x[N : 2 * N]
    for j, name in enumerate(NAMES):
        own = 1 + x[2 * N + j]
        if name == "point":
            _, share, error = data[name]
            data[name] = (
                own * share * large + rng.normal(0, np.sqrt(error)),
                share,
                error,
            )
        else:
            a, _ = data[name]
            values, axes = np.linalg.eigh(a)
            noise = axes @ (np.sqrt(np.maximum(values, 0)) * rng.standard_normal(N))
            data[name] = a, own * a @ both + noise
    fixed = together(data, prior)
    return [
        float(split(*v)[0].sum() / both.sum() - 1)
        for v in (fixed, chased(data, prior, fixed))
    ]


def chased(data, prior, answer):
    """The estimate whose factors multiply the map that is fitted, round by round."""
    for _ in range(CONFIG["rounds"]):
        answer = together(data, prior, fitted=answer[0])
    return answer


def practise(k):
    """How much of a field each satellite gives back, on a practice field whose truth is
    known: winds that are a little wrong smear the gas and lose some of it."""
    rng = np.random.default_rng([CONFIG["seed"], 1, k])
    large, small, _, data = look(rng, dict.fromkeys(NAMES, 1.0))
    truth = large + small
    back = {"point": data["point"][0].sum() / data["point"][1] / large.sum()}
    for name in ("area", "globe"):
        a, b = data[name]
        back[name] = truth @ b / (truth @ a @ truth)
    return back


def mended(data, back):
    """The readings over the share that a satellite gives back."""
    read, share, error = data["point"]
    out = dict(point=(read, share * back["point"], error))
    for name in ("area", "globe"):
        a, b = data[name]
        out[name] = a * back[name] ** 2, b * back[name]
    return out


def one(job):
    """One made field, seen by three satellites that are each off by their own factor."""
    k, back = job
    rng = np.random.default_rng([CONFIG["seed"], 0, k])
    off = {n: np.exp(rng.normal(0, CONFIG["factor"])) for n in NAMES}
    large, small, prior, data = look(rng, off)
    truth, found = large + small, data["point"][0]
    data = mended(data, back)
    out = dict(truth=truth, parts=(large.sum(), small.sum()))
    answers = {}
    for name in NAMES:
        answers[name] = together({name: data[name]}, prior)
    answers["firm"] = together(data, prior, offsets=False)
    answers["joint"] = together(data, prior)
    answers["fitted"] = chased(data, prior, answers["joint"])
    answers["two_wide"] = together({n: data[n] for n in ("area", "globe")}, prior)
    for name, answer in answers.items():
        e, cov, parts = split(*answer)
        out[name] = judge(e, cov, truth) | dict(parts=parts)
    out["before"] = judge(*split(*prior)[:2], truth)
    out["seen"] = judge(found, None, truth)
    # the leaks on top of a map that has them already
    out["twice"] = judge(split(*answers["globe"])[0] + found, None, truth)
    # three answers multiplied, each of which has used the same belief
    solids = [np.linalg.inv(split(*answers[n])[1]) for n in NAMES]
    solid = np.linalg.inv(sum(solids))
    e = solid @ sum(
        s @ split(*answers[n])[0] for s, n in zip(solids, NAMES, strict=True)
    )
    out["product"] = judge(e, solid, truth)
    out["offsets"] = (answers["joint"][0][2 * N :], [off[n] - 1 for n in NAMES])
    return out


def made():
    """All made fields: typical errors over the mean, and how often a bar holds."""
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        tries = list(pool.map(practise, range(CONFIG["made"]["practice"])))
        back = {n: float(np.mean([t[n] for t in tries])) for n in NAMES}
        plain = list(pool.map(drawn, range(CONFIG["drawn"])))
        rows = list(pool.map(one, ((k, back) for k in range(CONFIG["made"]["fields"]))))
    truth = np.stack([r["truth"] for r in rows])
    table = {}
    for name in (
        "before",
        "seen",
        *NAMES,
        "two_wide",
        "twice",
        "product",
        "firm",
        "fitted",
        "joint",
    ):
        got = [r[name] for r in rows]
        t = dict(
            small=float(
                np.sqrt(np.mean([g["small"] ** 2 for g in got])) / truth.mean()
            ),
            wide=float(
                np.sqrt(np.mean([g["wide"] ** 2 for g in got]))
                / (truth @ BLOCK.T).mean()
            ),
            whole=float(
                np.sqrt(np.mean([g["whole"] ** 2 for g in got])) / truth.sum(1).mean()
            ),
            lean=float(np.mean([g["whole"] for g in got]) / truth.sum(1).mean()),
        )
        if "whole_in" in got[0]:
            t |= dict(
                wide_in=float(np.mean([g["wide_in"] for g in got])),
                whole_in=float(np.mean([g["whole_in"] for g in got])),
                bar=float(np.mean([g["whole_bar"] for g in got]) / truth.sum(1).mean()),
            )
        if "parts" in got[0]:
            d = np.array([g["parts"] for g in got]) - np.array(
                [r["parts"] for r in rows]
            )
            t["parts"] = (
                np.sqrt((d**2).mean(0)) / np.mean([r["parts"] for r in rows], 0)
            ).tolist()
        table[name] = t
    told = np.array([r["offsets"][0] for r in rows])
    true = np.array([r["offsets"][1] for r in rows])
    return dict(
        drawn=np.mean(plain, 0).tolist(), back=back, back_range={n: np.quantile([t[n] for t in tries], SPAN).tolist() for n in NAMES},
        table=table, fields=len(rows), truth=float(truth.sum(1).mean()),
        pairs={n: [[float(r["truth"].sum()), float(r["truth"].sum() + r[n]["whole"])] for r in rows] for n in (*NAMES, "joint")},
        offsets={n: float(np.sqrt(((told - true)[:, k] ** 2).mean())) for k, n in enumerate(NAMES)},
        before={n: float(np.sqrt((true[:, k] ** 2).mean())) for k, n in enumerate(NAMES)},
    )  # fmt: skip


def wide_looks():
    """TROPOMI's year over the small squares of the box: normal equations, with the squares
    outside the box taken out as far as they are known."""
    from fit_worlds import sources, start as before

    with np.load(HERE.parent / "ftm-basin-total/fits/footprints.npz") as held:
        d = {
            k: held[k]
            for k in held.files
            if k not in ("half", "two", "worlds", "shape")
        }
    fit = Fit(d, slopes(d, d["day"].astype("f4")))
    prior, loose = before(*sources())
    lat, lon = (v.ravel() for v in np.meshgrid(LATS, LONS, indexing="ij"))
    south, north, west, east = FIELD["box"]
    mine = (lat > south) & (lat < north) & (lon > west) & (lon < east)
    alike = MAP["noise"]["alike"]
    a, b = fit.slope.T @ fit.slope / alike, fit.slope.T @ fit.y / alike
    out = ~mine
    rest = np.linalg.inv(a[np.ix_(out, out)] + np.diag(1 / loose[out] ** 2))
    pull = b[out] + prior[out] / loose[out] ** 2
    cross = a[np.ix_(mine, out)] @ rest
    a, b = a[np.ix_(mine, mine)] - cross @ a[np.ix_(out, mine)], b[mine] - cross @ pull
    assert mine.sum() == len(BLOCK), AREA.shape
    return BLOCK.T @ a @ BLOCK, BLOCK.T @ b


def real():
    """The same with what the three satellites saw, next to the plane. The belief shares the
    large leaks by a rule that was learned from this plane, so the plane is no test of it:
    `even` starts from a belief that gives each site the same."""
    sites, gas = read_sites()
    prior = start(sites, gas, CONFIG["real"]["factor"])
    t = tanager()
    rng = np.random.default_rng(CONFIG["seed"])
    (speeds, _), _ = winds(rng, CONFIG["afternoons"])
    # each leak over the looks at its place: some corners were seen more often than others
    read = on_squares(t["at"], t["rate"] / t["n"])
    assert t["each"].min() > 0, "a square that was never seen has no reading"
    data = dict(point=named(read, speeds, t["each"], prior[0][:N]))
    # MethaneSAT's maps: the mean of its pictures in wide squares, which scatter
    m = GIVEN["methanesat"]
    total = np.array(m["totals"])
    each = BLOCK @ np.array(m["map"])
    share = CONFIG["picture"] * each.mean() * np.sqrt(1 / len(total))
    day = total.std(ddof=1) / total.mean() / np.sqrt(len(total)) * each
    keep = np.linalg.inv(np.eye(len(each)) * share**2 + np.outer(day, day))
    data["area"] = BLOCK.T @ keep @ BLOCK, BLOCK.T @ keep @ each
    data["globe"] = wide_looks()
    data = mended(data, CONFIG["real"]["back"])
    leaks = plane()
    days = np.arange(len(leaks["looks"]))
    spring = np.nan_to_num(gas_by_square(leaks, days))
    all_squares = np.arange(N)
    out = {}
    sets = {n: (n,) for n in NAMES} | dict(
        before=(), no_point=("area", "globe"), no_area=("point", "globe"),
        no_globe=("point", "area"), joint=NAMES,
    )  # fmt: skip
    for name, use in sets.items():
        x, solid = together({n: data[n] for n in use}, prior)
        e, cov, parts = split(x, solid)
        large = np.maximum(x[:N], 1e-6)
        out[name] = dict(
            total=float(e.sum()), bar=float(NINETY * np.sqrt(cov.sum())),
            parts=[float(p) for p in parts],
            bars=[float(NINETY * np.sqrt(solid[s, s].sum())) for s in (slice(0, N), slice(N, 2 * N))],
            offsets=x[2 * N :].tolist(),
            wide=(BLOCK @ e).tolist(),
            wide_bar=(NINETY * np.sqrt(np.diag(BLOCK @ cov @ BLOCK.T))).tolist(),
            alike=float(np.corrcoef(BLOCK @ x[:N], BLOCK @ spring)[0, 1]),
            alike_small=float(np.corrcoef(x[:N], spring)[0, 1]),
            nats=nats(large, leaks, all_squares)[0],
            # how many times the joint map (of what it can see) each satellite reads
            reads=[
                1 + float(x[2 * N + j] * (prior[0][:N].sum() / parts[0] if j == 0 else prior[0].sum() / e.sum()))
                for j in range(len(NAMES))
            ],
        )  # fmt: skip
        if name == "joint":
            out[name]["map"] = e.tolist()
    fair = start(sites, gas, CONFIG["real"]["factor"], np.full(len(gas), 1 / len(gas)))
    x = together(data, fair)[0]
    return out | dict(
        even=dict(
            total=float(x[: 2 * N].sum()),
            alike=[float(np.corrcoef(BLOCK @ v[:N], BLOCK @ spring)[0, 1]) for v in (fair[0], x)],
        ),
        plane=dict(total=float(spring.sum()), wide=(BLOCK @ spring).tolist()),
        read=float(read.sum()), found=float(data["point"][1]),
    )  # fmt: skip


if __name__ == "__main__":
    (HERE / "fits/joint.json").write_text(json.dumps(dict(made=made(), real=real())))
