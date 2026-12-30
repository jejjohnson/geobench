"""One storm that comes ashore at different places, in both simulators, and one of them as a film."""

import numpy as np
from storms import job
from surge import CONFIG as SURGE
from surge import HERE, coast_cells, depths, simulate

from geobench.tutorials.runs import rms, run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def film(cell):
    most, frames = simulate((CONFIG["film"], *CONFIG["storm"]), cell, CONFIG["frames"])
    if cell == CONFIG["finer"]:
        return dict(peak=most[coast_cells(depths(cell), cell)].tolist())
    return dict(most=most.tolist(), frames=frames.tolist())


if __name__ == "__main__":
    from line import film as shoot

    kept, tasks = {}, []
    for name, cell in SURGE["cells"].items():
        kept[f"{name}_place"] = np.linspace(
            *CONFIG["places"][name][:2], CONFIG["places"][name][2]
        )
        storms = [(place, *CONFIG["storm"]) for place in kept[f"{name}_place"].tolist()]
        tasks += [(name, cell, part.tolist()) for part in np.array_split(storms, 4)]
    done = run_jobs(job, [task[1:] for task in tasks])
    for name, cell in SURGE["cells"].items():
        kept[f"{name}_level"] = np.concatenate(
            [
                d["levels"]
                for d, task in zip(done, tasks, strict=True)
                if task[0] == name
            ]
        )
        kept[f"{name}_depth"] = depths(cell)
    *films, finer = run_jobs(
        shoot, [(cell,) for cell in (*SURGE["cells"].values(), CONFIG["finer"])]
    )
    for name, out in zip(SURGE["cells"], films, strict=True):
        kept[f"{name}_film"], kept[f"{name}_most"] = (
            np.array(out[k], np.float32) for k in ("frames", "most")
        )
    kept["finer_peak"], kept["fine_peak"] = (
        np.array(finer["peak"]),
        kept["fine_most"][coast_cells(kept["fine_depth"], SURGE["cells"]["fine"])],
    )
    print(
        "change of the levels with finer cells:",
        rms(kept["finer_peak"] - kept["fine_peak"]),
    )
    np.savez_compressed(HERE / "fits/line.npz", **kept)
