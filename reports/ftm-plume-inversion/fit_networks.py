"""Trains the networks of 20.5, `nets/*.eqx`: each kind of plume, a few times."""

import equinox as eqx
from inversion import HERE, save
from network import train

from geobench.tutorials.runs import run_jobs
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def job(kind, seed):
    """One network, and its loss every fifty steps."""
    net, path = train(kind, seed)
    eqx.tree_serialise_leaves(HERE / f"nets/{kind}_{seed}.eqx", net)
    return dict(kind=kind, seed=seed, path=path.reshape(-1, 50).mean(1).tolist())


if __name__ == "__main__":
    (HERE / "nets").mkdir(exist_ok=True)
    jobs = [(k, s) for k in ("ragged", "even") for s in CONFIG["seeds"]]
    save("networks", run_jobs(job, jobs))
