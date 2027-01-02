"""The numbers of tutorial 6.3: what the swirls do at each height, against a law that was
measured from an aeroplane, and what a plume looks like in them."""

import numpy as np
from grid import HERE, save, widths
from make_eddies import CONFIG as RUN, GAS

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
AIR = RUN["air"]
LANDFILLS = HERE.parent / "ftm-gaussian-plume"
STEPS = np.arange(*read_settings(LANDFILLS / "fetch_landfills.py")["steps"])
BURST = read_settings(LANDFILLS / "make_blowout.py")


def split(gas, y):
    """Across every column of every picture: the gas, its middle and its width; and then
    how wide a picture is, how far its middle goes, and how wide the mean of all is."""
    mass = gas.sum(1)
    safe = np.maximum(mass, 1e-30)
    middle = np.einsum("pyx,y->px", gas, y) / safe
    wide = np.einsum("pyx,y->px", gas, y**2) / safe - middle**2
    share = mass / mass.sum(0)
    centre = (share * middle).sum(0)
    return middle, np.sqrt(np.maximum(wide, 0)), dict(
        one=np.sqrt((share * wide).sum(0)),
        swing=np.sqrt((share * (middle - centre) ** 2).sum(0)),
        mean=np.sqrt((share * (wide + (middle - centre) ** 2)).sum(0)),
    )


def straight(x, middle, mass):
    """How far the middle is off the line from the source to the middle of all its gas."""
    lean = (mass * middle).sum(1) / np.maximum((mass * x).sum(1), 1e-30)
    return middle - lean[:, None] * x


if __name__ == "__main__":
    at, out, maps = np.array(CONFIG["at"]), dict(at=CONFIG["at"]), {}
    for name in CONFIG["cubes"]:
        size = float(name)
        with np.load(HERE / f"fits/eddies_{name}.npz") as file:
            d = {k: file[k].astype(float) for k in file if k != "plan"} | dict(plan=file["plan"])
        high = (np.arange(d["ww"].shape[1]) + 1) * size  # the tops of the cubes, where w is
        flow = (d["wt"] + d["small"]).mean(0)
        lid = high[np.argmin(flow)]
        star = (9.81 / AIR["warm"] * AIR["heat"] * lid) ** (1 / 3)
        ww, x = d["ww"].mean(0), high / lid
        a, b = CONFIG["lenschow"]
        law = np.where(x < 1 / b, a * x ** (2 / 3) * (1 - b * x) ** 2, 0) * star**2
        half = round(lid / 2 / size) - 1
        power = d["waves"].mean(0)[half]
        waves = np.arange(len(power)) / RUN["box"]["wide"]
        flat = ((d["uu"] + d["vv"]) / 2).mean(0)
        out[name] = dict(
            lid=lid, star=star, friction=d["star"].mean(), high=high, ww=ww, law=law, flat=flat,
            lean=d["www"].mean(0) / np.maximum(ww, 1e-9) ** 1.5,
            seen=d["wt"].mean(0), small=d["small"].mean(0), t=d["t"].mean(0), u=d["u"].mean(0),
            length=1 / waves[1:], power=power[1:] * waves[1:] / waves[1],  # m2/s2 in each step of ln k
        )
        gas = d["column"]
        looks, leaks, rows, columns = gas.shape
        row, column = d["at"].astype(int)
        y, along = (np.arange(rows) - row) * size, (np.arange(columns) - column) * size
        gas = gas.reshape(-1, rows, columns)
        middle, wide, how = split(gas, y)
        ahead = along > 0
        pick = lambda v: np.interp(at, along[ahead], v[ahead])
        out[name]["widths"] = dict(x=along[ahead]) | {k: v[ahead] for k, v in how.items()}
        mass = gas.sum(1) * size  # kg/m
        rate = GAS["rate"] / 3600
        off = straight(along[ahead], middle[:, ahead], mass[:, ahead])
        out[name]["waves"] = np.sqrt((off**2).mean(0))
        out[name]["rate"] = dict(mean=(mass * AIR["wind"] / rate).mean(0)[ahead], likely=np.quantile(mass * AIR["wind"] / rate, [0.1, 0.9], axis=0)[:, ahead])
        # a mean of a few pictures against the mean of all: the error along the axis and around it
        every = d["column"][:: CONFIG["apart"]].reshape(-1, rows, columns)
        rng, whole = np.random.default_rng(CONFIG["seed"]), gas.mean(0)
        zone = slice(None), (along >= CONFIG["zone"][0]) & (along <= CONFIG["zone"][1])
        near = {}
        for n in CONFIG["few"]:
            near[str(n)] = float(np.mean([np.sqrt(((every[rng.choice(len(every), n, replace=False)].mean(0) - whole)[zone] ** 2).sum() / (whole[zone] ** 2).sum()) for _ in range(CONFIG["draws"])]))
        out[name]["few"] = near
        print(name, "lid", lid, "w*", round(star, 2), "u*", round(out[name]["friction"], 3))
        q = [np.argmin(abs(x - v)) for v in (0.1, 0.3, 0.5, 0.7, 0.9)]
        print("  ww/w*2", (ww / star**2)[q].round(2), "law", (law / star**2)[q].round(2), "small share of heat", (out[name]["small"] / flow)[q].round(2), "lean", out[name]["lean"][q].round(2))
        for k, v in how.items():
            print("  ", k, pick(v).round())
        print("   waves", np.interp(at, along[ahead], out[name]["waves"]).round(), "rate", pick((mass * AIR["wind"] / rate).mean(0)).round(2), "few", {k: round(v, 2) for k, v in near.items()})
        low, top = (round(v / size) + row for v in CONFIG["rows"])
        maps[f"pictures_{name}"] = d["column"][: CONFIG["shown"], 0, low:top]
        maps[f"mean_{name}"] = gas.mean(0)[low:top]
        maps[f"side_{name}"], maps[f"plan_{name}"] = d["side"][0], d["plan"]
    # chapter 3's stand-in, Briggs' curves and plumes over real landfills
    with np.load(LANDFILLS / "fits/blowout.npz") as file:
        gas = file["gas"].astype(float)
    y = (np.arange(gas.shape[1]) + 0.5 - BURST["source"][0]) * BURST["size"]
    along = (np.arange(gas.shape[2]) + 0.5 - BURST["source"][1]) * BURST["size"]
    ahead = along > 0
    middle, _, how = split(gas, y)
    off = straight(along[ahead], middle[:, ahead], gas.sum(1)[:, ahead])
    out["stand_in"] = dict(x=along[ahead], waves=np.sqrt((off**2).mean(0))) | {k: v[ahead] for k, v in how.items()}
    print("stand-in", {k: np.interp(at, along[ahead], v[ahead]).round().tolist() for k, v in how.items()})
    out["briggs"] = {k: widths(k, at)[0] for k in CONFIG["letters"]}
    print("Briggs", {k: v.round().tolist() for k, v in out["briggs"].items()})
    with np.load(LANDFILLS / "data/landfills.npz") as file:
        land = dict(file)
    x = (STEPS[:-1] + STEPS[1:]) / 2
    slow, fast = CONFIG["real"]["speed"]
    use, keep = x > 0, (land["pins"] == 1) & (land["wind"] >= slow) & (land["wind"] <= fast)
    wide, mid, mass = (land[k][keep][:, use] for k in ("wide", "middle", "gas"))
    x = x[use]
    # the same plumes at every distance: those that we can follow to the far end
    far = x <= max(v for v in at if np.isfinite(mid[:, np.argmin(abs(x - v))]).sum() >= CONFIG["real"]["least"])
    whole = np.isfinite(mid[:, far]).all(1) & np.isfinite(wide[:, far]).all(1)
    off = straight(x[far], mid[whole][:, far], mass[whole][:, far])
    out["real"] = dict(x=x[far], count=int(whole.sum()), wide=np.quantile(wide[whole][:, far], [0.1, 0.5, 0.9], axis=0), waves=np.sqrt((off**2).mean(0)))
    print("landfills", int(whole.sum()), "to", x[far][-1], "wide", np.interp(at, x[far], out["real"]["wide"][1]).round(), "waves", np.interp(at, x[far], out["real"]["waves"]).round())
    save("eddies", out)
    np.savez_compressed(HERE / "fits/eddies_maps.npz", **{k: v.astype("float32") for k, v in maps.items()})
