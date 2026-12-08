# The knowledge base's bench (parked)

Scenarios with known truth for the plans the GeoStack knowledge base selects, and the runners that score them.
This was built inside the knowledge base (geostack, `knowledge/`) and moved here on 8 Dec 2026, because a bench is a separate task from a vocabulary.
It is parked on this branch until it is decided what GeoBench does with it; nothing else in this repository uses it.

```text
scenarios/        four scenarios, 22 variants: a truth, what the solver may see, what is expected
kbbench/          runners: methane flux, plume detection, mapping (sea level and methane column)
  _src/*_geostack.py   the same steps run by radtrax, plumax, kernellib and gaussx
tests/            every variant behaves as its scenario expects; NumPy and GeoStack agree
docs/results.md   what was measured, and the bench as the knowledge base's design described it
```

## What it needs

The runners read the knowledge base: the sentence a scenario belongs to, the plan selection chose for it, and the clauses' unit factors.
So they need `geokb` (installed from geostack by `pyproject.toml`) and the entries themselves, which are data in a geostack checkout:

```bash
pip install -e ".[dev]"
export GEOKB_ROOT=/path/to/geostack/knowledge/kb
python -m kbbench run                      # every scenario, NumPy steps
pytest                                     # skipped when GEOKB_ROOT is not set

pip install -e ".[geostack]"               # plumax, which brings radtrax, gaussx, kernellib
python -m kbbench run --backend geostack   # the linked GeoStack code runs the steps
```

`pyproject.toml` installs `geokb` from the geostack branch `feat/knowledge-base`; change it to `main` once that branch is merged.

## What it is not

- Not part of this repository's package, pipeline or tests: it has its own `pyproject.toml`, and the root `pytest` does not collect it.
- Not realistic: every scenario is a toy referee (a Gaussian plume, white noise, a random field at one instant).
- Not adapted to this repository's conventions (pixi, Hydra, DVC).

## Back in the knowledge base

Strategies keep what was measured here, under `measured_by`, with the name of the scenario; selection reads those records.
A new measurement means editing the entry in geostack by hand.
