# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # What the bench measured
#
# This notebook reads the committed metrics files and asks two questions: does every
# variant behave as its scenario expects, and how far off is the methane flux? The
# written-up version, scenario by scenario, is `docs/kb/results.md`.
#
# > **Note**: This file is a [Jupytext](https://jupytext.readthedocs.io) percent-format
# > script. To open it as a Jupyter notebook, run:
# > ```bash
# > pixi run notebooks-to-ipynb
# > ```
# > or convert a single file with:
# > ```bash
# > pixi run jupytext --to notebook notebooks/02_results.py
# > ```

# %% [markdown]
# ## Imports

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

# %% [markdown]
# ## Load the metrics
#
# Each scenario is a DVC stage that writes `results/metrics/kb/<scenario>.json`, a flat
# dict of scalars. The files are committed, so nothing has to be run first. Those of the
# GeoStack backend are in `geostack/`. From the `notebooks/` directory the paths are one
# level up.

# %%
root = Path.cwd() if Path("results").exists() else Path.cwd().parent
metrics_dir = root / "results" / "metrics" / "kb"


def read_metrics(folder: Path) -> dict[str, dict[str, float]]:
    """Read every scenario's metrics file in a folder, by scenario."""
    return {path.stem: json.loads(path.read_text()) for path in folder.glob("*.json")}


# The first backend is NumPy (or NumPyro, where the plan is a probabilistic model).
notation = dict(sorted(read_metrics(metrics_dir).items()))
geostack = read_metrics(metrics_dir / "geostack")
print(f"{len(notation)} scenarios, {len(geostack)} of them on GeoStack too")

# %% [markdown]
# ## Does every variant behave as expected?
#
# A variant that should fail and does counts as much as one that should pass and does.

# %%
print(f"{'scenario':<42}{'variants':>9}{'passed':>8}{'as expected':>13}")
for name, metrics in notation.items():
    passed = [value for key, value in metrics.items() if key.endswith(".passed")]
    expected = [value for key, value in metrics.items() if key.endswith(".as_expected")]
    print(f"{name:<42}{len(passed):>9}{sum(passed):>8.0f}{sum(expected):>13.0f}")

# %% [markdown]
# ## The methane flux, variant by variant
#
# The band is the tolerance the scenario sets. The two variants outside it are the ones
# that should be: a wind estimate 30 % low, and a cloud over one side of the plume.

# %%
scenario_name = "permian_point_source_v1"
scenario_path = root / "configs" / "scenarios" / f"{scenario_name}.yaml"
scenario = yaml.safe_load(scenario_path.read_text())
tolerance = 100 * scenario["expected"]["relative_tolerance"]
variants = scenario["variants"]
rows = np.arange(len(variants))

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.axvspan(-tolerance, tolerance, color="0.92", label=f"within {tolerance:.0f} %")
ax.axvline(0, color="0.6", linewidth=1)
for label, marker, offset, results in [
    ("NumPy", "o", -0.12, notation),
    ("GeoStack", "s", 0.12, geostack),
]:
    errors = [
        100 * results[scenario_name][f"{variant['id']}.relative_error"]
        for variant in variants
    ]
    ax.plot(errors, rows + offset, marker, label=label)
ax.set_yticks(rows, [variant["label"] for variant in variants])
ax.invert_yaxis()
ax.set_xlabel("Error of the flux (%)")
ax.set_title("Methane flux against the true source rate")
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The same baseline over several noise seeds
#
# One scene is one draw of the noise. The scenario's `measure` block repeats the
# baseline over several seeds for two ways of turning the plume into a flux. The error
# keeps its sign, so it is a bias and not noise: averaging more scenes would not remove
# it.

# %%
for label, results in [("NumPy", notation), ("GeoStack", geostack)]:
    metrics = results[scenario_name]
    for strategy in scenario["measure"]["strategies"]:
        prefix = f"measure.{strategy}.relative_error"
        low, high = metrics[f"{prefix}.min"], metrics[f"{prefix}.max"]
        count = metrics[f"{prefix}.count"]
        print(f"{label:<10}{strategy:<24}{low:+.1%} to {high:+.1%} ({count:.0f} seeds)")
