"""The numbers of tutorial 35.3: a square of 40 km in the Permian with its total, which
link makes the bar, every instrument foretold by the others, and made squares whose
truth is known."""

import json
from itertools import product

import basin
import numpy as np
from basin import (
    CONFIG as RULES,
    MINE,
    N,
    combine,
    draws,
    expected,
    inside,
    lean,
    loose,
    readings,
    weighed,
)
from scipy.stats import norm
from shelf import REPORTS, save


import field as chapter  # isort: skip
from field import CONFIG as FIELD  # isort: skip
from fit_joint import CONFIG as JOINT, named, start  # isort: skip
from flights import chance as plane_chance, filled, middle_line, read_flights  # isort: skip
from views import found, readings as picture  # isort: skip

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
SPAN = CONFIG["range"]
MADE = FIELD["made"]
TOTAL = read_settings(REPORTS / "ftm-basin-total/fit_compare.py")
HOURS = 8784  # of 2024
# of a made box's gas, what the two mappers give back (30.4)
BACK = json.loads((REPORTS / "ftm-across-scales/fits/joint.json").read_text())["made"][
    "back"
]


def told(p, rng):
    large, small, spread = draws(p, rng)
    return dict(
        total=np.quantile(large + small, SPAN),
        large=np.quantile(large, SPAN),
        small=np.quantile(small, SPAN),
        spread=np.quantile(spread, SPAN),
    )


def missed(rows, k, rng):
    """One reading as all others foretell it: what they say of the square, of its season
    and of its instrument."""
    says = combine(rows, hide=k, rng=rng)
    return dict(
        made=np.quantile(says, SPAN), rank=float(np.mean(says < rows[k]["value"]))
    )


def agreeing(rows, answer):
    """The same readings with values that fit together, so that only their errors
    count."""
    large, small = np.log(answer["large"][1]), np.log(answer["small"][1])
    shift = answer["spread"][1] ** 2 * lean(rows)
    return [
        r | dict(value=float(np.exp(v - s)))
        for r, v, s in zip(rows, expected(rows, large, small), shift, strict=True)
    ]


def length(rows, spread, without, rng):
    """The length of the bar of the total, as a logarithm, if some links are perfect."""
    p, _ = combine(rows, spread, without, sturdy=True)
    large, small, _ = draws(p, rng, spreads=spread)
    ends = np.quantile(large + small, [SPAN[0], SPAN[-1]])
    return float(np.diff(np.log(ends))[0])


def links(rows, answer):
    """How long the bar of the total would be if a link were perfect."""
    agreed, spread = agreeing(rows, answer), np.array([answer["spread"][1]])
    rng = np.random.default_rng(CONFIG["seed"])
    return {
        name: length(agreed, spread, (name,), rng)
        for name in ("nothing", "looks", "alike", "seasons", *RULES["own"])
    }


def plans(rows, answer):
    """How long the bar would be after the next campaign: four more flights, each in a
    season of its own or all in one, a plane that is known exactly, or more sites on
    foot."""
    spread = np.array([answer["spread"][1]])
    agreed = agreeing(rows, answer)
    more = CONFIG["more"]
    plane = [r for r in agreed if r["maker"] == "plane"]
    flight = plane[0] | dict(
        chance=float(np.median([r["chance"] for r in plane])), name="new"
    )
    # quarters that nobody has looked in yet
    last = max(k for r in rows for k in r["quarters"])
    new = [flight | dict(quarters={last + 1 + k: 1.0}) for k in range(more["flights"])]
    once = new[0] | dict(chance=flight["chance"] / np.sqrt(more["flights"]))
    walked = [
        r | dict(alike=more["teams"]) if r["maker"] == "teams" else r for r in agreed
    ]
    options = dict(
        nothing=(agreed, ()),
        seasons=(agreed + new, ()),
        together=([*agreed, once], ()),
        curve=(agreed, ("plane",)),
        teams=(walked, ()),
    )
    rng = np.random.default_rng(CONFIG["seed"])
    return {k: length(v, spread, perfect, rng) for k, (v, perfect) in options.items()}


def guesses(rows, rng):
    """The answer with other guesses about the instruments: how far each is off, how
    often one is off by much more, what we believe of the small sites, and how much gas
    the wide map gives back."""
    out = {}
    for name, other in CONFIG["guesses"].items():
        own = {k: v * other.get("own", 1.0) for k, v in RULES["own"].items()}
        odds = RULES["broken"] | {k: other[k] for k in ("chance",) if k in other}
        belief = RULES["belief"] | {k: other[k] for k in ("small",) if k in other}
        back = BACK["area"] if other.get("smooth") else 1.0
        some = [
            r | dict(value=r["value"] / back) if r["maker"] == "methanesat" else r
            for r in rows
        ]
        p, off = combine(some, rules=RULES | dict(own=own, broken=odds, belief=belief))
        out[name] = told(p, rng) | dict(off=off)
    return out


# ---- squares that we make up
def season(world, factor, rng):
    """One season of a made box: which sites leak, and how much."""
    many = rng.poisson(world["leaks"] * factor)
    k = rng.choice(len(world["at"]), many, p=world["weight"])
    rate = np.exp(rng.normal(np.log(MADE["middle"]), MADE["spread"], many)) / 1e3
    return dict(at=world["at"][k], rate=rate, site=k, small=world["small"] * factor)


def listed_of_made():
    """The share of a made square's large gas that MethaneSAT's map leaves out."""
    heavy = np.log(MADE["middle"]) + MADE["spread"] ** 2
    return norm.sf(np.log(RULES["listed"]), heavy, MADE["spread"])


def one_world(k, real):
    """A made box, all instruments on it, each off by its own factor and in the seasons
    of the `real` readings; and what comes out."""
    rng = np.random.default_rng([CONFIG["seed"], 1, k])
    at, gas = chapter.read_sites()
    first = chapter.make_field(at, gas, rng)
    lumps = np.exp(rng.normal(0, MADE["lumps"], N))[chapter.square(at)]
    weight = chapter.leaky(gas) * lumps
    world = dict(
        at=at,
        weight=weight / weight.sum(),
        small=first["small"],
        leaks=MADE["leaks"] * np.exp(rng.normal(0, CONFIG["busy"])),
    )
    here = MINE[chapter.square(at)]
    mean = MADE["middle"] / 1e3 * np.exp(MADE["spread"] ** 2 / 2)
    truth = (
        world["leaks"] * world["weight"][here].sum() * mean,
        world["small"][here].sum(),
    )
    own = {m: np.exp(rng.normal(0, s)) for m, s in RULES["own"].items()}
    spread = CONFIG["spread"]
    # the seasons of the real readings, the same for all who look in them
    when = {r["maker"]: r["quarters"] for r in real if r["maker"] != "plane"}
    flown = [next(iter(r["quarters"])) for r in real if r["maker"] == "plane"]
    some = sorted({k for r in real for k in r["quarters"]})
    factor = dict(
        zip(some, np.exp(rng.normal(-(spread**2) / 2, spread, len(some))), strict=True)
    )
    square = chapter.square
    rows = []
    # the plane: a few looks in each campaign, with its own curve
    line = middle_line()
    for j, (looks, q) in enumerate(zip(CONFIG["plane"], flown, strict=True)):
        now = season(world, factor[q], rng)
        m = MINE[square(now["at"])] & (now["rate"] >= RULES["cut"] / 1e3)
        rate = now["rate"][m] * 1e3
        p = plane_chance(rate, CONFIG["wind"], line)
        times = rng.binomial(looks, p) / looks / p
        each = (
            rate
            / 1e3
            * times
            * np.exp(
                rng.normal(-(CONFIG["misread"] ** 2) / 2, CONFIG["misread"], m.sum())
            )
        )
        # finds come one by one
        error = np.sqrt((each**2).sum()) / max(each.sum(), RULES["floor"])
        rows.append(
            basin.reading(
                f"plane {j}",
                (1, 0),
                max(each.sum(), RULES["floor"]) * own["plane"],
                min(error, CONFIG["most"]),
                {q: 1},
                "plane",
            )
        )
    # Tanager-1
    (speeds, _), _ = chapter.winds(rng, JOINT["afternoons"])
    prior = start(at, gas)
    _, share, _ = named(0.0, speeds, 1.0, prior[0][:N])
    total = []
    for q in when["tanager"]:
        now = season(world, factor[q], rng)
        for _ in range(CONFIG["tanager"]):
            (speed,), _ = chapter.winds(rng, 1)[0]
            ok, read = found(now, speed, rng)
            total.append(read[ok & MINE[square(now["at"])]])
    gains = np.concatenate(total) / len(total)
    rows.append(
        basin.reading(
            "Tanager-1",
            (1, 0),
            gains.sum() / share * own["tanager"],
            np.sqrt((gains**2).sum()) / gains.sum(),
            when["tanager"],
            "tanager",
        )
    )
    # the two mappers
    for name, maker in (("area", "methanesat"), ("globe", "tropomi")):
        eye, parts = chapter.eyes()[name], (1, 1)
        a = b = 0.0
        for q, share in when[maker].items():
            now = season(world, factor[q], rng)
            if maker == "methanesat":  # its map has no gas of the largest leaks
                now["rate"] = np.where(
                    now["rate"] > RULES["listed"] / 1e3, 0, now["rate"]
                )
                parts = (1 - listed_of_made(), 1)
            more = picture(eye, now, at, round(CONFIG["pictures"][name] * share), rng)
            a, b = a + more[0], b + more[1]
        a, b = a / JOINT["fewer"], b / JOINT["fewer"]
        back = BACK[name]
        middle, error = weighed((a * back**2, b * back), loose())
        rows.append(
            basin.reading(
                maker,
                parts,
                max(middle, RULES["floor"]) * own[maker],
                min(error / max(middle, RULES["floor"]), CONFIG["most"]),
                when[maker],
                maker,
            )
        )
    # the teams on the ground
    team = next(r for r in real if r["maker"] == "teams")
    doubt = np.hypot(team["chance"], team["alike"]) * rng.standard_normal()
    rows.append(
        basin.reading(
            "small sites",
            (0, 1),
            truth[1] * own["teams"] * np.exp(doubt),
            team["chance"],
            {},
            "teams",
            team["alike"],
        )
    )

    whole, out = (
        sum(truth),
        dict(truth=truth, rows=[[r["name"], r["value"], r["chance"]] for r in rows]),
    )
    sets = dict(
        all=rows,
        points=rows[:-3] + rows[-1:],
        wide=rows[-3:-1],
        one=[rows[len(CONFIG["plane"]) - 1], rows[-1]],
    )
    for name, some in sets.items():
        p, _ = combine(some)
        a, b, _ = draws(p, rng)
        out[name] = [*np.quantile(a + b, SPAN), float(np.mean(a + b < whole))]
    p, _ = combine(rows, np.array([0.0]), tuple(RULES["own"]), sturdy=True)
    a, b, _ = draws(p, rng, spreads=np.array([0.0]))
    out["bare"] = [*np.quantile(a + b, SPAN), float(np.mean(a + b < whole))]
    # the finds of the points on top of a wide map that has them already
    out["twice"] = rows[-2]["value"] + sum(
        r["value"] for r in rows if r["maker"] == "plane"
    ) / len(CONFIG["plane"])
    return out


def exam(real):
    rows = run_jobs(one_world, [(k, real) for k in range(CONFIG["worlds"])])
    whole = np.array([sum(r["truth"]) for r in rows])
    out = dict(
        truth=whole,
        rows=[
            dict(
                truth=sum(r["truth"]),
                **{k: r[k] for k in ("all", "points", "wide", "one", "bare")},
            )
            for r in rows
        ],
    )
    for name in ("all", "points", "wide", "one", "bare"):
        got = np.array([r[name] for r in rows])
        out[name] = dict(
            holds=[
                float(np.mean(np.abs(got[:, 3] - 0.5) < v / 2))
                for v in CONFIG["levels"]
            ],
            off=float(np.exp(np.sqrt(np.mean(np.log(got[:, 1] / whole) ** 2)))),
            lean=float(np.exp(np.mean(np.log(got[:, 1] / whole)))),
            long=float(np.exp(np.median(np.log(got[:, 2] / got[:, 0])))),
        )
    twice = np.array([r["twice"] for r in rows]) / whole
    return out | dict(twice=float(np.exp(np.mean(np.log(twice)))))


# ---- who it is
def addresses(rng):
    """The leaks of the plane's spring of 2024 and the sites near them, next to what
    chance gives: the same leaks moved a little."""
    p = read_flights()["survey"]["plumes"]
    lat, lon = np.array(p["lat"]), np.array(p["lon"])
    rate, _, _ = filled(p)
    m = inside(lat, lon) & (rate >= RULES["cut"])
    with np.load(REPORTS / "ftm-basin-total/data/ground.npz") as f:
        g = dict(f)
    km = lambda a, b: chapter.km(a, b)
    at, out = km(lat[m], lon[m]), {}
    places = dict(
        wells=km(g["site_lat"], g["site_lon"]),
        stations=np.r_[
            km(g["compressor_lat"], g["compressor_lon"]),
            km(g["plant_lat"], g["plant_lon"]),
        ],
    )
    far = lambda x, q: np.sqrt(((x[:, None] - q[None]) ** 2).sum(-1)).min(1)
    turn = rng.uniform(0, 2 * np.pi, m.sum())
    moved = at + CONFIG["moved"] * np.stack([np.cos(turn), np.sin(turn)], 1)
    for name, q in places.items():
        d = far(at, q)
        out[name] = dict(
            near=[float(np.mean(d < v)) for v in CONFIG["near"]],
            chance=[float(np.mean(far(moved, q) < v)) for v in CONFIG["near"]],
            gas=float(rate[m][d < CONFIG["near"][1]].sum() / rate[m].sum()),
        )
    keep = inside(g["site_lat"], g["site_lon"])
    return out | dict(
        plumes=int(m.sum()),
        leaks=np.c_[at, rate[m]].round(2),
        sites=places["wells"][keep].round(2),
        stations=places["stations"][
            [bool(inside(*basin.degrees(s[None]))[0]) for s in places["stations"]]
        ].round(2),
        gas=float(g["site_gas"][keep].sum() / g["site_gas"].sum()),
        part=float(keep.mean()),
        box=float(g["gas_box"]),
    )


def main():
    rng = np.random.default_rng(CONFIG["seed"])
    rows = readings(rng)
    p, off = combine(rows)
    answer = told(p, rng)
    makers = list(RULES["own"])
    sets = [  # every choice of instruments to believe
        dict(makers=[m for m, on in zip(makers, some, strict=True) if on])
        for some in product((True, False), repeat=len(makers))
        if any(some)
    ]
    for s in sets:
        s |= told(combine([r for r in rows if r["maker"] in s["makers"]])[0], rng)
    word = combine(rows, np.array([0.0]), tuple(makers), sturdy=True)[0]
    a, b, _ = draws(p, rng)
    place = addresses(rng)
    grown = TOTAL["gas"]["state_2024"] / TOTAL["gas"]["state_2022"]
    methane = TOTAL["methane"]["weight"] * TOTAL["methane"]["share"]  # t in 1,000 ft3
    made = place["box"] * place["gas"] * grown * methane / HOURS  # t/h
    save(
        "basin",
        dict(
            box=RULES["box"],
            corner=chapter.km(RULES["box"][0], RULES["box"][2]),
            own=RULES["own"],
            rows=rows,
            answer=answer,
            off=off,
            sets=sets,
            makers=makers,
            word=told(word, rng),
            hidden=[missed(rows, k, rng) for k in range(len(rows))],
            links=links(rows, answer),
            plans=plans(rows, answer),
            guesses=guesses(rows, rng),
            year=np.quantile((a + b) * HOURS / 1e3, SPAN),
            lost=dict(made=made, share=np.quantile((a + b) / made, SPAN)),
            place=place,
            exam=exam(rows),
            levels=CONFIG["levels"],
        ),
    )


if __name__ == "__main__":
    main()
