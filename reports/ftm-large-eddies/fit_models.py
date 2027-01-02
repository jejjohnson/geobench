"""The numbers of tutorial 6.4: four cheap models get the same few numbers about the air,
and are asked what the large-eddy run shows: its mean, one picture, and a leak that stops."""

import jax.numpy as jnp
import numpy as np
from grid import HERE, RATE, miss, save, widths
from make_eddies import CONFIG as RUN, GAS
from make_station import CONFIG as STATION
from plumax.gauss_plume import golder_stability_class
from plumax.lagrangian import HannaTurbulence, hanna_profiles, simulate_lagrangian
from plumax.les_fvm import EddyDiffusivity, simulate_eulerian_dispersion
from plumax.met.surface_layer import phi_h

from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.puffs_on_grid import puffs_on_grid


CONFIG = read_settings(__file__)
CELL, AIR = CONFIG["cell"], RUN["air"]
SECONDS = np.arange(1, round(STATION["last"] / STATION["every"]) + 1) * STATION["every"]
LEAK = STATION["leak"]


def weather(eddies):
    """What a mast and a balloon would tell: the numbers that all models share."""
    star, lid = eddies["star"].mean(), eddies["lid"]
    buoyancy = 9.81 / AIR["warm"] * AIR["heat"]
    inverse = -0.4 * buoyancy / star**3
    letter = "ABCDEF"[int(golder_stability_class(inverse, AIR["roughness"]))]
    return dict(wind=AIR["wind"], star=star, inverse=inverse, lid=lid, lively=(buoyancy * lid) ** (1 / 3), letter=letter)


def bell_map(sky, x, y):
    """The plume from above for 1 kg/s   [kg/m²]."""
    wide = widths(sky["letter"], np.maximum(x, 1.0))[0]
    return np.where(x > 0, np.exp(-0.5 * (y[:, None] / wide) ** 2) / (np.sqrt(2 * np.pi) * wide * sky["wind"]), 0.0)


def puff_maps(sky, edges, wind, when):
    """Puffs that all feel the wind of the mast at that minute, turned up to the wind of the
    whole layer. `wind` is [minute, 2]; the gas at `when` for a leak of 1 kg/s."""
    gap, every = CONFIG["puffs"], STATION["every"]
    fine = np.repeat(wind, round(every / gap), 0) * gap
    path = np.concatenate([np.zeros((1, 2)), np.cumsum(fine, 0)])  # the way of the air since the start
    length = np.concatenate([[0], np.cumsum(np.hypot(*fine.T))])
    out = []
    for t in when:
        now = round(t / gap)
        born = np.arange(0, min(now, round(LEAK / gap)))
        # a puff of 10 s starts in the middle of its time
        start, far = (path[born] + path[born + 1]) / 2, length[now] - (length[born] + length[born + 1]) / 2
        place = path[now] - start
        wide = widths(sky["letter"], np.maximum(far, 1.0))[0]
        out.append(puffs_on_grid(gap, place[:, 0], place[:, 1], wide, *edges))
    return np.array(out)


def particle_map(sky, edges, seconds):
    """Everything that plumax's particles leave behind in `seconds` of a leak of 1 kg/s."""
    rule = CONFIG["particles"]
    gusts = HannaTurbulence(sky["star"], sky["lid"], 1 / sky["inverse"], sky["lively"])
    size = lambda e: (float(e[0]), float(e[-1]), len(e) - 1)
    layers = (0.0, sky["lid"], round(sky["lid"] / rule["tall"]))
    data = simulate_lagrangian(
        1.0, (0.0, 0.0, 1.0), gusts, size(edges[0]), size(edges[1]), layers, n_particles=rule["count"],
        t_end=seconds, dt=rule["step"], wind_speed=sky["wind"], wind_direction=270.0, pbl_height=sky["lid"], seed=rule["seed"],
    )
    return data.column_concentration.values.T, data.concentration.values[:, :, 0].T


def grid_maps(sky, last):
    """plumax's grid, mixed by Monin and Obukhov's recipe upwards and by Taylor's late gusts
    to the sides. The gas after each minute of `last` seconds, for a leak that stops."""
    rule = CONFIG["grid"]
    flat, tall = rule["flat"], rule["upright"]
    layers = round(sky["lid"] / tall)
    tall = sky["lid"] / layers  # whole layers up to the lid, as the grid makes them
    z = (np.arange(layers) + 0.5) * tall
    # the law holds in the lowest tenth of the layer; above it the swirls get no faster (Troen and Mahrt 1986)
    low = np.minimum(z, rule["low"] * sky["lid"])
    swap = np.asarray(phi_h(np.asarray(low * sky["inverse"], "float32")), float)
    rising = 0.4 * sky["star"] * z * (1 - z / sky["lid"]) ** 2 / swap
    gust, memory = hanna_profiles(jnp.asarray(z), u_star=sky["star"], pbl_height=sky["lid"], obukhov_length=1 / sky["inverse"], w_star=sky["lively"])
    k_h = float(np.mean(np.asarray(gust[:, 1] ** 2 * memory[:, 1])))
    columns, rows = round((rule["east"] - rule["west"]) / flat), round(rule["side"] / flat)
    shape = (layers, rows, columns)
    data = simulate_eulerian_dispersion(
        domain_x=(rule["west"] - flat / 2, rule["east"] - flat / 2, columns),
        domain_y=(-rule["side"] / 2 - flat / 2, rule["side"] / 2 - flat / 2, rows),
        domain_z=(0.0, sky["lid"], layers),
        t_start=0.0, t_end=last, save_interval=STATION["every"],
        emission_rate=lambda t: jnp.where(t < LEAK, 1.0, 0.0),
        source_location=(0.0, 0.0, tall / 2), source_radius=rule["blob"] * flat,
        uniform_wind=(sky["wind"], 0.0, 0.0),
        eddy_diffusivity=EddyDiffusivity(jnp.full(shape, k_h, "float32"), jnp.broadcast_to(jnp.asarray(rising, "float32")[:, None, None], shape)),
        dt0=rule["step"], solver="ssprk3",
    )
    gas = data.concentration.values[1:].astype(float)
    return gas.sum(1) * tall, gas[:, 0], data.x.values, data.y.values, k_h


def middle(gas, y):
    return (gas * y).sum(-1) / np.maximum(gas.sum(-1), 1e-30)


def width(gas, y):
    return np.sqrt((gas * (y - middle(gas, y)[..., None]) ** 2).sum(-1) / np.maximum(gas.sum(-1), 1e-30))


if __name__ == "__main__":
    size = float(CONFIG["cube"])
    with np.load(HERE / f"fits/eddies_{CONFIG['cube']}.npz") as file:
        d = {k: file[k] for k in ("column", "ground", "star", "wt", "small", "at")}
    flow = (d["wt"] + d["small"]).mean(0)
    d["lid"] = float((np.argmin(flow) + 1) * size)
    sky = weather(d)
    print({k: v if isinstance(v, str) else round(float(v), 4) for k, v in sky.items()}, flush=True)
    with np.load(HERE / "fits/station.npz") as file:
        pulse, masts, (row, column) = file["column"].astype(float), file["wind"].astype(float), file["at"]
    rows, columns = pulse.shape[-2:]
    # middles and edges of the cells of 50 m, in metres from the leak
    x, y = (np.arange(columns) - column) * CELL, (np.arange(rows) - row) * CELL
    edges = [np.append(v, v[-1] + CELL) - CELL / 2 for v in (x, y)]
    # the mean of the finest run on the same cells
    per = GAS["rate"] / 3600
    times = round(CELL / size)
    def coarse(f):
        mean = f.reshape(-1, *f.shape[2:]).mean(0) / per
        # the source sits in the cell that starts at `at`, so put the middles on the middles
        mean = np.roll(mean, (times // 2, times // 2), (0, 1)) if times > 1 else mean
        mean = mean.reshape(mean.shape[0] // times, times, mean.shape[1] // times, times).mean((1, 3))
        return mean[: len(y), : len(x)]
    real, floor = coarse(d["column"].astype(float)), coarse(d["ground"].astype(float))

    with np.load(HERE / f"fits/eddies_{CONFIG['second']}.npz") as file:
        other = file["column"].astype(float)
    other = other.reshape(-1, *other.shape[2:]).mean(0)[: len(y), : len(x)] / per

    says, ground = {}, {}
    says["plume"] = bell_map(sky, x, y)
    # the masts stand in slower air than the plume's: the difference of the means goes to all of them
    wind = np.moveaxis(masts, 1, 2)  # [minute, station, 2]
    up = np.array([sky["wind"] - wind[..., 0].mean(), 0.0])
    puffs = np.array([puff_maps(sky, edges, wind[:, s] + up, SECONDS) for s in range(wind.shape[1])])  # [station, minute, y, x]
    # after `settled` the last particle has left the map, and nothing changes
    asked = np.arange(1, round(CONFIG["settled"] / CONFIG["looks"]) + 1) * CONFIG["looks"]
    steady = [particle_map(sky, edges, float(t)) for t in asked]
    says["particles"], ground["particles"] = steady[-1]
    gas, low, gx, gy, k_h = grid_maps(sky, STATION["last"])
    still = round(LEAK / STATION["every"]) - 1  # the last minute of the leak: the plume is steady by then
    onto = lambda m: np.array([np.interp(x, gx, r, 0, 0) for r in np.array([np.interp(y, gy, c, 0, 0) for c in m.T]).T])
    says["grid"], ground["grid"] = onto(gas[still]), onto(low[still])
    wide, tall = widths(sky["letter"], np.maximum(x, 1.0))
    ground["plume"] = np.where(x > 0, np.exp(-0.5 * (y[:, None] / wide) ** 2) / (np.pi * sky["wind"] * wide * tall), 0) * 1.0
    print("K to the sides", round(k_h), flush=True)

    # 1. the mean
    band = (x >= CONFIG["band"][0]) & (x <= CONFIG["band"][1])
    at = CONFIG["at"]
    out = dict(sky=sky, k_h=k_h, up=up, at=at, x=x, y=y, mean={})
    axis = np.argmin(np.abs(y))
    for name, m in dict(says, eddies=real).items():
        g = floor if name == "eddies" else ground[name]
        out["mean"][name] = dict(off=float(miss(m[:, band], real[:, band])), wide=width(m.T, y), line=m.sum(0) * CELL, axis=m[axis], ground=g.sum(0) * CELL)
        out["mean"][name]["other"] = float(miss(m[:, band], other[:, band]))  # the same with the other run as the judge
        print("mean", name, "off", round(out["mean"][name]["other"], 2), "or", round(out["mean"][name]["off"], 2), "wide", np.interp(at, x, out["mean"][name]["wide"]).round(), "axis", np.round(np.interp(at, x, m[axis]) / np.interp(at, x, real[axis]), 2), "ground", np.round(np.interp(at, x, out["mean"][name]["ground"]) / np.interp(at, x, floor.sum(0) * CELL), 2))

    # 2. single pictures, 24 to 30 minutes after the start, at twelve stations
    a, b = CONFIG["steady"]
    looks = slice(a - 1, b)
    see = np.moveaxis(pulse[looks], 1, 0)  # [station, look, y, x]
    guess = {n: np.broadcast_to(says[n], see.shape) for n in says} | dict(puffs=puffs[:, looks])
    # the mean of the other eleven stations, which no model of the mean should beat
    guess["mean"] = np.broadcast_to((see.mean(1).sum(0) - see.mean(1))[:, None] / (len(see) - 1), see.shape)
    times = round(CONFIG["blur"] / CELL)
    blur = lambda m: m[..., : rows // times * times, band][..., : band.sum() // times * times].reshape(*m.shape[:-2], rows // times, times, -1, times).mean((-3, -1))
    out["picture"] = {}
    spot = np.argmin(np.abs(x - 1000))
    for name, m in guess.items():
        off = np.sqrt(np.mean((middle(m[..., spot], y) - middle(see[..., spot], y)) ** 2))
        out["picture"][name] = dict(off=float(miss(m[..., band], see[..., band])), blurred=float(miss(blur(m), blur(see))), middle=float(off), each=miss(m[..., band], see[..., band], (1, 2, 3)))
        print("picture", name, {k: np.round(v, 2) for k, v in out["picture"][name].items() if k != "each"})

    # 3. the leak that stops: the gas in the line at 2 km
    spot = np.argmin(np.abs(x - CONFIG["line"]))
    line = lambda m: m[..., spot].sum(-1) * CELL * sky["wind"]  # share of the leak's rate
    delay = CONFIG["line"] / sky["wind"]
    grown = np.concatenate([[0], [s[0][:, spot].sum() * CELL * sky["wind"] for s in steady]])
    at_all = lambda t: np.interp(t, np.concatenate([[0], asked]), grown)
    lines = dict(
        plume=((SECONDS > delay) & (SECONDS <= delay + LEAK)).astype(float), puffs=line(puffs), grid=line(np.array([onto(m) for m in gas])),
        particles=at_all(SECONDS) - at_all(np.maximum(SECONDS - LEAK, 0)), eddies=line(pulse).T,
    )
    half = lambda q, v: float(np.interp(v, np.cumsum(q) / q.sum(), SECONDS)) / 60
    out["line"] = dict(minutes=SECONDS / 60, **lines)
    for name, q in lines.items():
        q = np.atleast_2d(q)
        ends = np.array([[half(r, v) for v in (0.05, 0.5, 0.95)] for r in q])
        out["line"][f"ends_{name}"] = ends
        print("line", name, "total", (q.sum(1) * 60 / LEAK).mean().round(2), "first, half, last", ends.mean(0).round(1), "±", ends.std(0).round(1))
    save("models", out)
    look = CONFIG["steady"][1] - 1
    np.savez_compressed(HERE / "fits/models_maps.npz", **{k: np.asarray(v * RATE, "float32") for k, v in dict(
        plume=says["plume"], particles=says["particles"], grid=says["grid"], mean=real, puffs=puffs[:, look], eddies=pulse[look],
    ).items()})
