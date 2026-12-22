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
# # A look at one world
#
# Before a method is scored, we look at the world it is given. This notebook builds the
# baseline of the methane scenario `permian_point_source_v1` with the package's own
# referee and observer: the true plume first, then what the spectrometer sees of it.
# Every number is read from the scenario's YAML file, and no method is run.
#
# > **Note**: This file is a [Jupytext](https://jupytext.readthedocs.io) percent-format
# > script. To open it as a Jupyter notebook, run:
# > ```bash
# > pixi run notebooks-to-ipynb
# > ```
# > or convert a single file with:
# > ```bash
# > pixi run jupytext --to notebook notebooks/01_eda.py
# > ```

# %% [markdown]
# ## Imports

# %%
from pathlib import Path

import einx
import matplotlib.pyplot as plt
import numpy as np
import yaml

from geobench.worlds.observers.spectrometer import simulate_scene
from geobench.worlds.referees.gaussian_plume import (
    gaussian_plume_column,
    ppm_m_to_kg_per_m2,
)

# %% [markdown]
# ## The scenario
#
# From the `notebooks/` directory the paths are one level up.

# %%
root = Path.cwd() if Path("configs").exists() else Path.cwd().parent
scenario_path = root / "configs" / "scenarios" / "permian_point_source_v1.yaml"
scenario = yaml.safe_load(scenario_path.read_text())

truth = scenario["truth"]
grid = scenario["grid"]
observations = scenario["observations"]

print(scenario["summary"])
print(f"Source rate: {truth['source_rate_kg_per_s'] * 3600:.0f} kg/h")
print(f"Wind speed: {truth['wind_speed_m_per_s']} m/s")
print(f"The solver sees: {', '.join(scenario['visible_to_solver'])}")

# %% [markdown]
# ## The truth
#
# The referee is a steady Gaussian plume, averaged over each grid cell. It gives a mass
# per area, which the referee's own air turns into the ppm m a spectrometer measures.

# %%
cell_size = grid["cell_size_m"]
downwind_distance = (np.arange(grid["along"]) - grid["source_along"] + 0.5) * cell_size
crosswind_offset = (np.arange(grid["cross"]) - grid["cross"] // 2) * cell_size

column_mass = gaussian_plume_column(
    truth["source_rate_kg_per_s"],
    truth["wind_speed_m_per_s"],
    downwind_distance,
    crosswind_offset,
    cell_size,
)
unit_factor = ppm_m_to_kg_per_m2(truth["air_temperature_K"], truth["air_pressure_Pa"])
column = column_mass / unit_factor

# The colours stop at a few times the noise, or the source hides the rest of the plume.
noise = observations["retrieval_noise_ppm_m"]
fig, ax = plt.subplots(figsize=(9, 4))
image = ax.pcolormesh(
    downwind_distance / 1000, crosswind_offset / 1000, column.T, vmin=0, vmax=5 * noise
)
fig.colorbar(image, ax=ax, extend="max", label="Methane column (ppm m)")
ax.set_xlabel("Distance downwind of the source (km)")
ax.set_ylabel("Crosswind offset (km)")
ax.set_title("The true plume")
plt.tight_layout()
plt.show()

# %% [markdown]
# A steady plume carries the same mass past every line across the wind, so the mass per
# metre downwind has to be the source rate over the wind speed, Q / U. This is the
# identity the cross-sectional flux inverts.

# %%
inside = downwind_distance > 0
mass_per_metre = einx.sum("along [cross]", column_mass) * cell_size
expected = truth["source_rate_kg_per_s"] / truth["wind_speed_m_per_s"]

print(f"Q / U: {expected:.5f} kg/m")
print(
    f"On the grid: {mass_per_metre[inside].min():.5f} "
    f"to {mass_per_metre[inside].max():.5f} kg/m"
)

# %% [markdown]
# ## How much of the plume stands above the noise
#
# The peak of the plume falls with distance, and its edges are faint everywhere. The
# cells below the noise still hold mass, and a mask that drops them biases a flux low.

# %%
above = column > noise
mass_above = column_mass[above].sum() / column_mass.sum()
print(f"Cells above the noise ({noise} ppm m): {above.sum()} of {above.size}")
print(f"Share of the plume's mass they hold: {mass_above:.0%}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(downwind_distance[inside] / 1000, column[inside].max(axis=1))
ax.axhline(noise, color="0.4", linestyle="--")
ax.annotate(
    "retrieval noise",
    (downwind_distance[-1] / 1000, noise),
    xytext=(0, 5),
    textcoords="offset points",
    ha="right",
    color="0.4",
)
ax.set_xlabel("Distance downwind of the source (km)")
ax.set_ylabel("Largest column (ppm m)")
ax.set_title("The plume's peak against the noise of one pixel")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## What the instrument sees
#
# The observer turns the column into a spectrum per pixel: a surface whose brightness
# changes from pixel to pixel, the absorption of the methane, and noise. The generator
# is seeded from the scenario, so this is the scene the bench scores.

# %%
rng = np.random.default_rng(observations["seed"])
radiance, target = simulate_scene(
    einx.id("along cross -> (along cross)", column),
    observations["channels"],
    noise,
    observations["brightness_variation"],
    rng,
)
print(f"Scene: {radiance.shape[0]} pixels, {radiance.shape[1]} channels")

brightest = int(column.argmax())
upwind = 0
absorption = column.max() * target

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(radiance[upwind], label="upwind of the source")
axes[0].plot(radiance[brightest], linestyle="--", label="at the plume's peak")
axes[0].set_ylabel("Radiance (arbitrary units)")
axes[0].set_title("Two pixels of the scene")
axes[0].legend()

axes[1].plot(absorption)
axes[1].set_ylabel("Change in radiance (arbitrary units)")
axes[1].set_title("The methane signal at the peak")

for ax in axes:
    ax.set_xlabel("Channel")
plt.tight_layout()
plt.show()

# %% [markdown]
# The two pixels differ by their brightness as well as by their methane, which is why a
# retrieval matches the shape of the absorption instead of its depth. What the selected
# plan makes of this scene is in `02_results.py`.
