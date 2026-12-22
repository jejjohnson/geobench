# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "einx",
#   "geobench",
#   "marimo",
#   "matplotlib",
#   "numpy",
#   "pyyaml",
# ]
#
# [tool.uv.sources]
# geobench = { path = "..", editable = true }
# ///
"""Where a methane flux goes wrong, with a slider for each cause.

A marimo app: when a slider moves, the cells that depend on it run again. Open it in the
browser with `pixi run -e marimo marimo edit marimo_notebooks/01_exploration.py`.
"""

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import einx
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import yaml

    from geobench.kb.backends.numpy.methane import NUMPY_STEPS, threshold_mask
    from geobench.worlds.observers.spectrometer import simulate_scene
    from geobench.worlds.referees.gaussian_plume import (
        gaussian_plume_column,
        ppm_m_to_kg_per_m2,
    )

    return (
        NUMPY_STEPS,
        Path,
        einx,
        gaussian_plume_column,
        mo,
        np,
        plt,
        ppm_m_to_kg_per_m2,
        simulate_scene,
        threshold_mask,
        yaml,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Where a methane flux goes wrong

    The bench scores the methane flux on a few fixed variants of `permian_point_source_v1`.
    Here we move between them: the sliders start at the scenario's baseline, the scene is
    simulated again when the truth or the noise changes, and the bench's own steps turn it
    back into a flux.

    Try a weaker source, a mask that is not grown, or a wind estimate that is too high.
    """)
    return


@app.cell
def _(Path, yaml):
    root = Path(__file__).resolve().parents[1]
    scenario_path = root / "configs" / "scenarios" / "permian_point_source_v1.yaml"
    scenario = yaml.safe_load(scenario_path.read_text())
    truth = scenario["truth"]
    grid = scenario["grid"]
    observations = scenario["observations"]
    return grid, observations, scenario, truth


@app.cell
def _(mo, observations, truth):
    source_rate = mo.ui.slider(
        50, 2000, step=10, value=round(truth["source_rate_kg_per_s"] * 3600),
        label="Source rate (kg/h)", show_value=True, debounce=True,
    )
    wind_speed = mo.ui.slider(
        1.0, 10.0, step=0.5, value=truth["wind_speed_m_per_s"],
        label="Wind speed (m/s)", show_value=True, debounce=True,
    )
    noise = mo.ui.slider(
        10, 200, step=10, value=observations["retrieval_noise_ppm_m"],
        label="Retrieval noise (ppm m)", show_value=True, debounce=True,
    )
    seed = mo.ui.slider(
        0, 20, value=observations["seed"],
        label="Noise seed", show_value=True, debounce=True,
    )
    mo.vstack([mo.md("**The world**"), source_rate, wind_speed, noise, seed])
    return noise, seed, source_rate, wind_speed


@app.cell
def _(mo):
    wind_error = mo.ui.slider(
        -50, 50, step=5, value=0,
        label="Error of the wind estimate (%)", show_value=True,
    )
    threshold = mo.ui.slider(
        1.0, 5.0, step=0.5, value=2.0,
        label="Mask threshold (background standard deviations)", show_value=True,
    )
    growth = mo.ui.slider(
        0, 10, value=3, label="Cells the mask is grown by", show_value=True,
    )
    strategy = mo.ui.dropdown(
        {
            "Cross-sectional flux": "cross_sectional_flux",
            "Integrated mass enhancement": "ime_flux",
        },
        value="Cross-sectional flux",
        label="Flux strategy",
    )
    mo.vstack([mo.md("**The method**"), wind_error, threshold, growth, strategy])
    return growth, strategy, threshold, wind_error


@app.cell
def _(
    einx,
    gaussian_plume_column,
    grid,
    noise,
    np,
    observations,
    ppm_m_to_kg_per_m2,
    seed,
    simulate_scene,
    source_rate,
    truth,
    wind_speed,
):
    # The scene: the referee's plume, then the spectrum of every pixel.
    cell_size = grid["cell_size_m"]
    downwind_distance = (np.arange(grid["along"]) - grid["source_along"] + 0.5) * cell_size
    crosswind_offset = (np.arange(grid["cross"]) - grid["cross"] // 2) * cell_size
    true_flux = source_rate.value / 3600
    true_column_mass = gaussian_plume_column(
        true_flux, wind_speed.value, downwind_distance, crosswind_offset, cell_size
    )
    # The method converts with the truth's own air, so units add no error here.
    unit_factor = ppm_m_to_kg_per_m2(truth["air_temperature_K"], truth["air_pressure_Pa"])
    radiance, target = simulate_scene(
        einx.id("along cross -> (along cross)", true_column_mass / unit_factor),
        observations["channels"],
        noise.value,
        observations["brightness_variation"],
        np.random.default_rng(seed.value),
    )
    return (
        cell_size,
        crosswind_offset,
        downwind_distance,
        radiance,
        target,
        true_column_mass,
        true_flux,
        unit_factor,
    )


@app.cell
def _(NUMPY_STEPS, einx, grid, np, radiance, target, unit_factor):
    # The slow step, in a cell of its own so that the method's sliders do not rerun it.
    amount, amount_noise = NUMPY_STEPS.retrieve(
        radiance, target, np.ones(radiance.shape[0], dtype=bool)
    )
    column = einx.id("(along cross) -> along cross", amount, along=grid["along"])
    column_mass = NUMPY_STEPS.convert(column, unit_factor)
    return amount_noise, column, column_mass


@app.cell
def _(
    NUMPY_STEPS,
    amount_noise,
    cell_size,
    column_mass,
    growth,
    np,
    strategy,
    threshold,
    threshold_mask,
    true_column_mass,
    true_flux,
    unit_factor,
    wind_error,
    wind_speed,
):
    mask = threshold_mask(
        column_mass,
        np.ones(column_mass.shape, dtype=bool),
        k=threshold.value,
        dilate=growth.value,
    )
    wind_estimate = wind_speed.value * (1 + wind_error.value / 100)
    flux, _ = NUMPY_STEPS.quantify[strategy.value](
        column_mass, mask, wind_estimate, cell_size, unit_factor * amount_noise
    )
    relative_error = flux / true_flux - 1
    mass_inside = true_column_mass[mask].sum() / true_column_mass.sum()
    return flux, mask, mass_inside, relative_error


@app.cell
def _(flux, mass_inside, mo, relative_error, scenario, true_flux):
    tolerance = scenario["expected"]["relative_tolerance"]
    verdict = "within" if abs(relative_error) <= tolerance else "outside"
    mo.hstack(
        [
            mo.stat(f"{true_flux * 3600:.0f} kg/h", label="True flux"),
            mo.stat(f"{flux * 3600:.0f} kg/h", label="Estimated flux"),
            mo.stat(
                f"{relative_error:+.0%}",
                label="Error",
                caption=f"{verdict} the scenario's {tolerance:.0%}",
            ),
            mo.stat(f"{mass_inside:.0%}", label="Plume mass inside the mask"),
        ],
        widths="equal",
    )
    return


@app.cell
def _(
    amount_noise,
    cell_size,
    column,
    column_mass,
    crosswind_offset,
    downwind_distance,
    mask,
    np,
    plt,
    true_flux,
    wind_speed,
):
    along_km = downwind_distance / 1000
    fig, (map_ax, line_ax) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, layout="constrained"
    )
    image = map_ax.pcolormesh(
        along_km, crosswind_offset / 1000, column.T, vmin=0, vmax=5 * amount_noise
    )
    if mask.any():
        map_ax.contour(
            along_km, crosswind_offset / 1000, mask.T, levels=[0.5], colors="white"
        )
    fig.colorbar(image, ax=map_ax, extend="both", label="Retrieved column (ppm m)")
    map_ax.set_ylabel("Crosswind offset (km)")
    map_ax.set_title("What the retrieval sees, and the mask (white)")

    masked_line_density = np.where(mask, column_mass, 0).sum(axis=1) * cell_size
    line_ax.plot(along_km, masked_line_density, label="inside the mask")
    line_ax.axhline(
        true_flux / wind_speed.value, color="0.4", linestyle="--", label="truth, Q / U"
    )
    line_ax.set_xlabel("Distance downwind of the source (km)")
    line_ax.set_ylabel("Mass per metre downwind (kg/m)")
    line_ax.set_title("What the mask keeps of the plume")
    line_ax.legend()
    fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What to look for

    - **The mask.** A steady plume carries the same mass past every line across the wind,
      so the solid curve should sit on the dashed one. Where it stays below, the mask has
      cut off the faint edges, and the flux comes out too low.
    - **The wind.** Both strategies multiply by the wind estimate, so its relative error
      passes straight into the flux. A wind that is too high can cancel a mask that is too
      tight: the error shrinks, but the method is no better.
    - **The noise seed.** Moving only the seed shows how much of the error is chance. What
      stays the same from seed to seed is bias, and averaging overpasses does not remove it.
    """)
    return


if __name__ == "__main__":
    app.run()
