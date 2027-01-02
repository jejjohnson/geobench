"""The numbers of tutorial 30.3: from a wide pixel down to its sites. Who should get the
gas? The plane tells us in one half of the box, and we test it in the other. Then the same
on made fields, where what is left over can be below zero."""

import json

import numpy as np
from field import (
    COLUMNS,
    CONFIG as FIELD,
    HERE,
    ROWS,
    TOTAL,
    km,
    leaky,
    make_field,
    on_squares,
    read_sites,
    square,
    up,
    whole,
)
from fit_account import survey
from flights import GRID, chance as plane_chance, middle_line
from scipy.optimize import minimize
from scipy.special import logsumexp
from views import point_map

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]
BY = round(FIELD["large"] / FIELD["small"])
ROW, COLUMN = np.divmod(np.arange(ROWS * COLUMNS), COLUMNS)
WIDE = ROW // BY * (COLUMNS // BY) + COLUMN // BY  # the wide square of each small one
GIVEN = json.loads((HERE / "fits/views.json").read_text())["real"]


def plane():
    """The plane's large leaks: small square, day, and gas with its likes (t/h); and the
    looks at each small square by day."""
    s = survey()
    at = km(s["lat"], s["lon"])
    k = square(at)
    use = (k >= 0) & (s["rate"] >= CONFIG["cut"])
    p = plane_chance(s["rate"], s["wind"], middle_line())
    fine = square(km(GRID[1], GRID[0])).ravel()
    m = fine >= 0
    looks = np.stack(
        [np.bincount(fine[m], d.ravel()[m], ROWS * COLUMNS) for d in s["looks"]]
    ) / np.bincount(fine[m], minlength=ROWS * COLUMNS)
    return dict(
        square=k[use], day=s["day"][use], gas=(s["rate"] / p)[use] / 1e3, looks=looks,
    )  # fmt: skip


def what_stands_there():
    """For each small square: the gas and oil that its sites make, the sites, the compressor
    stations and the gas plants, each as a share of the box."""
    with np.load(TOTAL / "data/ground.npz") as held:
        g = {k: held[k] for k in held.files}
    at = km(g["site_lat"], g["site_lon"])
    out = dict(
        gas=on_squares(at, g["site_gas"]), oil=on_squares(at, g["site_oil"]),
        sites=on_squares(at, 1.0),
        stations=on_squares(km(g["compressor_lat"], g["compressor_lon"]), 1.0)
        + on_squares(km(g["plant_lat"], g["plant_lon"]), 1.0),
    )  # fmt: skip
    out["even"] = np.ones(ROWS * COLUMNS)
    return {k: v / v.sum() for k, v in out.items()}


def gas_by_square(leaks, days):
    """The mean gas of each small square over its looks on some days; a nan without looks."""
    m = np.isin(leaks["day"], days)
    looks = leaks["looks"][days].sum(0)
    total = np.bincount(leaks["square"][m], leaks["gas"][m], ROWS * COLUMNS)
    return np.where(looks > CONFIG["least"], total / np.maximum(looks, 1e-9), np.nan)


def learn(kinds, leaks, squares, mix):
    """By which power of what stands on a small square its leaks go: the power that makes
    the finds in some wide squares most likely, if their number there is known. A find
    counts alike whatever its size."""
    looks = leaks["looks"].sum(0)
    many = np.bincount(leaks["square"], minlength=len(looks))[squares]
    logs = np.stack([steady(kinds[k]) for k in mix], 1)[squares]
    with np.errstate(divide="ignore"):
        seen = np.log(looks[squares])
    groups = [WIDE[squares] == w for w in np.unique(WIDE[squares])]

    def miss(power):
        score = logs @ power + seen
        fit = sum(
            (many[m] * (score[m] - logsumexp(score[m])))[many[m] > 0].sum()
            for m in groups
        )
        return -fit + (power**2).sum() / CONFIG["loose"] ** 2 / 2

    return minimize(miss, np.zeros(logs.shape[1])).x


def steady(kind):
    """The logarithm of a map, with a little everywhere so that nothing is zero."""
    return np.log(kind + CONFIG["floor"] / len(kind))


def wrong_place(share, truth, there):
    """The part of the gas that a sharing puts into the wrong small squares, in each wide
    square whose gas is known, and the gas of that wide square."""
    parts, sizes = [], []
    for w in range(WIDE.max() + 1):
        m = (WIDE == w) & there
        if m.sum() < 2 or truth[m].sum() <= 0 or share[m].sum() <= 0:
            continue
        a, b = share[m] / share[m].sum(), truth[m] / truth[m].sum()
        parts.append(np.abs(a - b).sum() / 2)
        sizes.append(truth[m].sum())
    return np.array(parts), np.array(sizes)


def nats(share, leaks, held):
    """How much better a sharing foretells in which small square of its wide square a find
    lies than sharing evenly does, nats a find."""
    looks = leaks["looks"].sum(0)
    m = np.isin(leaks["square"], held)
    gain = []
    for k in leaks["square"][m]:
        same = WIDE == WIDE[k]
        a = (share * looks)[same] + CONFIG["floor"] * looks[same] / looks[same].sum()
        even = looks[same]
        gain.append(
            np.log((share * looks)[k] + CONFIG["floor"] * looks[k] / even.sum())
            - np.log(a.sum()) - np.log(looks[k] / even.sum())
        )  # fmt: skip
    return float(np.mean(gain)), len(gain)


def real(rng):
    """Shares learned in half of the wide squares and tested in the other half, and the two
    halves of the plane's days against each other."""
    leaks, kinds = plane(), what_stands_there()
    board = (WIDE // (COLUMNS // BY) + WIDE % (COLUMNS // BY)) % 2
    days = np.arange(len(leaks["looks"]))
    truth = gas_by_square(leaks, days)
    there = np.isfinite(truth)

    def crossed(mix):
        """Powers from one half of the wide squares, and shares by them in the other."""
        mixes, out = [], np.zeros(ROWS * COLUMNS)
        for side in (0, 1):
            power = learn(kinds, leaks, np.flatnonzero(board != side), mix)
            mixes.append(power.tolist())
            made = np.exp(
                sum(w * steady(kinds[k]) for k, w in zip(mix, power, strict=True))
            )
            out[board == side] = made[board == side]
        return mixes, out

    mixes, learned = crossed(CONFIG["mix"])
    every = np.arange(ROWS * COLUMNS)
    rivals = {
        "+".join(mix): nats(crossed(mix)[1], leaks, every)[0]
        for mix in CONFIG["rivals"]
    }
    # the plane's own leaks of some days, for the others
    gains = []
    for _ in range(CONFIG["splits"]):
        first = rng.permutation(days)[: len(days) // 2]
        rest = np.setdiff1d(days, first)
        a, b = gas_by_square(leaks, first), gas_by_square(leaks, rest)
        both = np.isfinite(a) & np.isfinite(b)
        row = {}
        a = np.nan_to_num(a)
        # found on the first days, and the ground for the rest
        half = learned / up(learned)[WIDE] * up(a)[WIDE]
        t = np.nan_to_num(b)
        for name, share in dict(
            even=kinds["even"], sites=kinds["sites"], gas=kinds["gas"], learned=learned,
            found=a, both=CONFIG["trust"] * a + (1 - CONFIG["trust"]) * half,
        ).items():  # fmt: skip
            parts, sizes = wrong_place(share, t, both)
            row[name] = float((parts * sizes).sum() / sizes.sum())
        # and if the learned rule were exactly right: the other days' finds thrown again
        mine, looks, again = np.isin(leaks["day"], rest), leaks["looks"][rest].sum(0), np.zeros(len(t))  # fmt: skip
        for w in range(WIDE.max() + 1):
            m = np.flatnonzero((WIDE == w) & both)
            gas = leaks["gas"][mine & np.isin(leaks["square"], m)]
            if len(gas):
                p = (learned * looks)[m]
                np.add.at(again, rng.choice(m, len(gas), p=p / p.sum()), gas)
        again = np.where(both, again / np.maximum(looks, 1e-9), 0)
        parts, sizes = wrong_place(learned, again, both)
        row["chance"] = float((parts * sizes).sum() / sizes.sum())
        row["squares"] = int(both.sum())
        gains.append(row)
    shares = dict(
        even=kinds["even"], sites=kinds["sites"], gas=kinds["gas"], oil=kinds["oil"],
        learned=learned,
    )  # fmt: skip
    table = {}
    for name, share in shares.items():
        parts, sizes = wrong_place(share, np.nan_to_num(truth), there)
        gain, many = nats(share, leaks, np.arange(ROWS * COLUMNS))
        table[name] = dict(
            wrong=float((parts * sizes).sum() / sizes.sum()), by_wide=parts.tolist(),
            nats=gain,
        )  # fmt: skip
    # and if a rule were exactly right: chance alone puts some finds elsewhere
    looks = leaks["looks"].sum(0)
    for name in ("even", "learned"):
        again = []
        for _ in range(CONFIG["again"]):
            total = np.zeros(ROWS * COLUMNS)
            for w in range(WIDE.max() + 1):
                m = np.flatnonzero((WIDE == w) & there)
                gas = leaks["gas"][np.isin(leaks["square"], m)]
                p = (shares[name] * looks)[m]
                np.add.at(total, rng.choice(m, len(gas), p=p / p.sum()), gas)
            total = np.where(there, total / np.maximum(looks, 1e-9), 0)
            parts, sizes = wrong_place(shares[name], total, there)
            again.append((parts * sizes).sum() / sizes.sum())
        table[name]["chance"] = float(np.mean(again))
    # MethaneSAT's own small squares, as shares
    area = np.array(GIVEN["methanesat"]["map"])
    parts, sizes = wrong_place(area, np.nan_to_num(truth), there)
    table["area"] = dict(
        wrong=float((parts * sizes).sum() / sizes.sum()), nats=nats(area, leaks, np.arange(ROWS * COLUMNS))[0],
    )  # fmt: skip
    globe = np.maximum(np.array(GIVEN["globe"]["map"]), 0)
    down = learned / up(learned)[WIDE] * globe[WIDE]
    return dict(
        mixes=mixes, finds=many, table=table, rivals=rivals,
        between={k: float(np.corrcoef(up(np.nan_to_num(truth)), up(kinds[k]))[0, 1]) for k in ("gas", "sites")},
        days={k: np.quantile([g[k] for g in gains], SPAN).tolist() for k in gains[0]},
        truth=np.nan_to_num(truth).round(4).tolist(), learned=(learned / up(learned)[WIDE]).tolist(),
        down=down.tolist(), globe=globe.tolist(),
        even=(globe[WIDE] / BY**2).tolist(),
    )  # fmt: skip


def made(rng):
    """Made fields: each wide square's total with an error, the leaks that were found, and
    what is left over for the small ones. The typical error of a small square, over the
    mean."""
    sites, gas = read_sites()
    c = CONFIG["made"]
    large = on_squares(sites, leaky(gas))
    people = on_squares(sites, 1.0)
    wrong, sums, below, cloud = {}, {}, [], []
    for _ in range(c["fields"]):
        field = make_field(sites, gas, rng)
        truth = whole(field, sites)
        wide = up(truth) * (1 + rng.normal(0, c["slope"])) + rng.normal(
            0, c["error"], WIDE.max() + 1
        )
        found = np.mean(point_map(field, c["looks"], rng)[0], 0)
        left = wide - up(found)
        below.append(np.mean(left < 0))
        cloud.append([up(truth) - up(found), left])
        kinds = dict(
            even=np.ones(len(truth)),
            sites=people,
            ground=large * c["part"] + people / people.sum() * (1 - c["part"]),
        )
        ways = {}
        for name, share in kinds.items():
            part = share / up(share)[WIDE]
            ways[f"{name}_no_finds"] = wide[WIDE] * part
            ways[name] = found + left[WIDE] * part
        cut = np.maximum(left, 0)
        part = kinds["ground"] / up(kinds["ground"])[WIDE]
        ways["cut"] = found + cut[WIDE] * part
        # pull each rest to what the whole box has left, by how sure each is: how much the
        # true rests differ is what the rests show beyond their error
        for name, map_ in (("calm", kinds["ground"]), ("calm_even", kinds["even"])):
            mean = up(map_) / map_.sum() * left.sum()
            own = max(
                np.var(left - mean) - c["error"] ** 2, (c["floor"] * c["error"]) ** 2
            )
            calm = mean + own / (own + c["error"] ** 2) * (left - mean)
            ways[name] = found + calm[WIDE] * (map_ / up(map_)[WIDE])
        # the box's rest alone, as if no wide square had been read
        mean = up(kinds["ground"]) / kinds["ground"].sum() * left.sum()
        ways["box"] = found + mean[WIDE] * part
        ways["found"] = found
        for k, v in ways.items():
            for b in (1, BY):
                wrong.setdefault((k, b), []).append(
                    (up(v, b) - up(truth, b), up(truth, b).mean())
                )
            sums.setdefault(k, []).append(v.sum() - truth.sum())
    table = {}
    for (k, b), pairs in wrong.items():
        d = np.concatenate([p[0] for p in pairs])
        table.setdefault(k, []).append(
            float(np.sqrt((d**2).mean()) / np.mean([p[1] for p in pairs]))
        )
    a, b = np.concatenate(cloud, 1)
    return dict(
        errors=table, below=float(np.mean(below)), fields=c["fields"],
        bias={k: np.quantile(v, SPAN).tolist() for k, v in sums.items()},
        mean_bias={k: float(np.mean(v)) for k, v in sums.items()},
        rest=a[:400].round(2).tolist(), left=b[:400].round(2).tolist(),
    )  # fmt: skip


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    out = dict(real=real(rng), made=made(rng), splits=CONFIG["splits"])
    (HERE / "fits/down.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
