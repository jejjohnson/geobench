"""Write the packages the cost batches run on, read from pixi.lock.

The DVC stage ``cost_packages`` runs this, and the cost stages depend on what it
writes instead of on the whole lock. A change of the lock that moves no package of
those environments (a new pin of geoknowledge, whose code the batches do not run)
rewrites the same file, and DVC then leaves the cost files as they are: a rerun
would only add the machine's noise to numbers that nothing changed.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import cyclopts
import yaml
from loguru import logger


REPOSITORY = Path(__file__).resolve().parent.parent
# The environments the cost stages run in: kb_costs in default, kb_costs_libraries in
# libraries.
ENVIRONMENTS = ("default", "libraries")
# Packages installed from this checkout (geobench, and geoknowledge from its
# submodule) are not run by the batches through the lock; their code is a dependency
# of each stage on its own.
LOCAL = "./"

app = cyclopts.App()


def lock_platform() -> str:
    """The name pixi.lock gives this machine's platform, such as ``linux-64``."""
    system = platform.system()
    machine = platform.machine()
    if system == "Darwin":
        return "osx-arm64" if machine == "arm64" else "osx-64"
    return "linux-aarch64" if machine == "aarch64" else "linux-64"


@app.default
def write(
    lock: Path = REPOSITORY / "pixi.lock",
    out: Path = REPOSITORY / "configs" / "costs" / "packages.json",
) -> None:
    """Write the locked packages of each cost environment on this platform."""
    locked = yaml.safe_load(lock.read_text())
    where = lock_platform()
    packages = {}
    for name in ENVIRONMENTS:
        entries = locked["environments"][name]["packages"][where]
        # each entry is {"conda": url} or {"pypi": url or path}
        sources = [next(iter(entry.values())) for entry in entries]
        packages[name] = sorted(
            source for source in sources if not source.startswith(LOCAL)
        )
        logger.info(f"{name}: {len(packages[name])} packages on {where}")
    out.write_text(json.dumps({"platform": where, **packages}, indent=1) + "\n")


if __name__ == "__main__":
    app()
