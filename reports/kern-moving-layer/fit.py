"""The numbers of the page on kernel PCA. About a minute on four cores."""

import json
import time

import numpy as np
from layer import CHOOSE, HERE, LEARN, curved, profiles, some, straight, warm_layer

from geobench.tutorials.kernels import KernelComponents, typical_distance
from geobench.tutorials.runs import rms
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
EACH = CONFIG["each"]  # days of each mooring
MANY = CONFIG["many"]  # components
MORE = CONFIG[
    "more"
]  # components for the depth of the warm layer; the plain ones end at 16
LENGTHS = CONFIG["lengths"]  # °C, the kernel of the components
WIDTHS, RIDGES = CONFIG["widths"], CONFIG["ridges"]  # the kernel of the way back
NOISES = CONFIG["noises"]  # °C, added to every thermometer
SHOWN = CONFIG["shown"]  # lengths in the figure with the plane
PLACES = CONFIG["places"]  # of the slider along the first component
DAYS = CONFIG["days"]  # test days in the figure with the rebuilt profiles


def figures(d, rows, seen, deep, mean, placed, chosen):
    """What the page draws, all without noise. The curved way back has the settings that were chosen for its number of components."""
    A, plain = seen["learn"], placed["plain", None]
    out = dict(plane={}, moves={}, days={}, typical=float(typical_distance(A)))

    def back(Z, new):
        _, width, ridge = chosen[Z.shape[1]]
        return curved(Z, A, new, ridge, width)

    for length in SHOWN:
        Z = placed["plain" if length is None else "kernel", length][0][:, :2]
        Z = Z * np.sign((Z * plain[0][:, :2]).sum(0))
        out["plane"][f"{length or 0:g}"] = (Z / Z.std(0)[0]).round(3).tolist()
    out["place"], out["layer"] = (
        d["east"][rows["learn"]].tolist(),
        deep["learn"].round(1).tolist(),
    )
    # along the first component, from the shallowest to the deepest warm layer
    Z = plain[0][:, :1] * np.sign(np.corrcoef(plain[0][:, 0], deep["learn"])[0, 1])
    along = np.linspace(*np.percentile(Z, [1, 99]), PLACES)[:, None]
    near = np.abs(Z - along.T).argsort(0)[:12].T
    out["moves"] = dict(
        straight=(mean + straight(Z, A, along)).round(2).tolist(),
        curved=(mean + back(Z, along)).round(2).tolist(),
        real=(mean + A[near]).round(1).tolist(),
        at=along[:, 0].round(1).tolist(),
    )
    # single days that were not used
    pick = np.linspace(0, len(rows["test"]) - 1, DAYS).round().astype(int)
    out["days"] = dict(
        east=d["east"][rows["test"]][pick].tolist(),
        day=d["day"][rows["test"]][pick].tolist(),
        truth=(mean + seen["test"][pick]).round(2).tolist(),
    )
    for many in (1, 2, 3, 4):
        Z, new = plain[0][:, :many], plain[2][pick, :many]
        out["days"][str(many)] = dict(
            straight=(mean + straight(Z, A, new)).round(2).tolist(),
            curved=(mean + back(Z, new)).round(2).tolist(),
        )
    # profiles that can't be: water that is warmer than the water 20 m above it, by more than 0.3 °C
    warmer = lambda X: float((np.diff(mean + X, axis=1).max(1) > 0.3).mean())
    out["warmer below"] = dict(real=warmer(seen["test"]))
    for many in (1, 2):
        Z, new = plain[0][:, :many], plain[2][:, :many]
        out["warmer below"][str(many)] = [
            warmer(straight(Z, A, new)),
            warmer(back(Z, new)),
        ]
    print("warmer below", out["warmer below"])
    # the matrix without centring: the first component is nearly the same number for all
    values, U = np.linalg.eigh(
        np.exp(-((A[:, None] - A[None]) ** 2).sum(-1) / (2 * 45.0**2))
    )
    print(
        "not centred: share",
        values[-1] / values.sum(),
        "spread of the first component over its mean",
        U[:, -1].std() / abs(U[:, -1].mean()),
    )
    out["not centred"] = [
        values[-1] / values.sum(),
        U[:, -1].std() / abs(U[:, -1].mean()),
    ]
    out["follows"] = float(abs(np.corrcoef(plain[0][:, 0], deep["learn"])[0, 1]))
    return out


if __name__ == "__main__":
    began = time.perf_counter()
    d = profiles()
    rows = {
        name: some(d, *years, EACH)
        for name, years in dict(
            learn=(0, LEARN), choose=(LEARN, CHOOSE), test=(CHOOSE, 9999)
        ).items()
    }
    mean = d["X"][rows["learn"]].mean(0)
    deep = {k: warm_layer(d["X"][i], d["depth"]) for k, i in rows.items()}
    clean = {k: d["X"][i] - mean for k, i in rows.items()}
    said = dict(
        rows={k: len(i) for k, i in rows.items()},
        nothing=rms(clean["test"]),
        errors={},
        settings={},
        layer=dict(plain={}, kernel={}),
        layer_settings=dict(plain={}, kernel={}),
        layer_nothing=rms(deep["test"] - deep["learn"].mean()),
    )
    A = clean["learn"]
    values = np.linalg.eigvalsh(A.T @ A)[::-1]
    said["share"] = (values / values.sum())[:6].tolist()
    for noise in NOISES:
        rng = np.random.default_rng(CONFIG["seed"])
        seen = {k: v + noise * rng.normal(size=v.shape) for k, v in clean.items()}
        A = seen["learn"]
        ways = {("plain", None): KernelComponents(A, len(d["depth"]))} | {
            ("kernel", length): KernelComponents(A, max(MORE), length)
            for length in LENGTHS
        }
        placed = {
            way: (c.scores, c(seen["choose"]), c(seen["test"]))
            for way, c in ways.items()
        }
        for many in MANY:
            for kind in ("plain", "kernel"):
                for back in ("straight", "curved"):
                    tries = []
                    for way, (Z, choose, test) in placed.items():
                        if way[0] != kind:
                            continue
                        for width, ridge in (
                            [(None, None)]
                            if back == "straight"
                            else [(w, r) for w in WIDTHS for r in RIDGES]
                        ):
                            go = (
                                (lambda new, Z=Z: straight(Z[:, :many], A, new))
                                if back == "straight"
                                else (
                                    lambda new, Z=Z, w=width, r=ridge: curved(
                                        Z[:, :many], A, new, r, w
                                    )
                                )
                            )
                            tries.append(
                                (
                                    rms(go(choose[:, :many]) - clean["choose"]),
                                    way[1],
                                    width,
                                    ridge,
                                    go,
                                    test,
                                )
                            )
                    best = min(tries, key=lambda t: t[0])
                    off = best[4](best[5][:, :many]) - clean["test"]
                    name = f"{kind} {back}"
                    said["errors"].setdefault(f"{noise:.0f}", {}).setdefault(name, {})[
                        many
                    ] = rms(off)
                    said["settings"].setdefault(f"{noise:.0f}", {}).setdefault(
                        name, {}
                    )[many] = best[1:4]
        for name, e in said["errors"][f"{noise:.0f}"].items():
            print(
                noise,
                f"{name:16}",
                {k: round(v, 3) for k, v in e.items()},
                said["settings"][f"{noise:.0f}"][name],
                flush=True,
            )
        if noise > 0:
            continue
        shown = figures(
            d, rows, seen, deep, mean, placed, said["settings"]["0"]["plain curved"]
        )
        # the depth of the warm layer, as a straight line in the components
        for many in MORE:
            for kind in said["layer"]:
                tries = [
                    (
                        rms(
                            straight(Z[:, :many], deep["learn"], choose[:, :many])
                            - deep["choose"]
                        ),
                        way[1],
                        Z,
                        test,
                    )
                    for way, (Z, choose, test) in placed.items()
                    if way[0] == kind and many <= Z.shape[1]
                ]
                if tries:
                    _, length, Z, test = min(tries, key=lambda t: t[0])
                    said["layer"][kind][many] = rms(
                        straight(Z[:, :many], deep["learn"], test[:, :many])
                        - deep["test"]
                    )
                    said["layer_settings"][kind][many] = length
        print(said["layer"], said["layer_settings"])
    print(said["rows"], said["nothing"], np.round(said["share"], 3))
    said["shown"] = shown
    said["seconds"] = time.perf_counter() - began
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/layer.json").write_text(json.dumps(said) + "\n")
