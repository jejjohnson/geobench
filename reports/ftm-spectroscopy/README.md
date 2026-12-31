# The lines of methane

The tables, fits and figures of chapter 7 of the methane series in plumax (`docs/methane/`): from HITRAN's list of lines to cross-sections, and from the methane of a satellite back to the list. Each page has its own script to draw and its own drawing code.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 7.1 Lines from HITRAN (`ftm_lines.md`) | `fit_lines.py`, `draw_lines.py`, `lines.js` | `methane-lines-hitran` |
| 7.2 Voigt and tables (`ftm_voigt_tables.md`) | `build_tables.py`, `fit_shapes.py`, `fit_tables.py`, `draw_tables.py`, `voigt_tables.js` | `methane-tables` |
| 7.3 Line by line (`ftm_line_by_line.md`) | `fit_backwards.py`, `fit_continuum.py`, `draw_line_by_line.py`, `line_by_line.js` | `methane-line-errors` |

## What it says

- **One line.** From the ground to 30 km the strongest line near 2317 nm gets 19 times taller. Collisions make its width below 19 km, and the speed of the molecules above.
- **The grid.** With one sample every 0.2 cm⁻¹ the methane is typically off by 9 %, and with one every 0.01 cm⁻¹ by 0.02 %.
- **The table.** 16 pressures and 8 temperatures are like 0.025 % too much methane.
- **The list.** Within its own error bars HITRAN moves the methane of a made-up satellite by 2.7 %, six times the noise of the light. A made-up cell of gas in a laboratory brings that to 0.17 %, if the amount of gas in the cell is known exactly.
- **Water between its lines** takes 3.7 % of the light near 2.3 µm, and moves the methane by less than 0.1 % once the ground may have a slope.

| File | What it is |
|---|---|
| `fetch_lines.py` | Downloads HITRAN's lines and MT_CKD's continuum. Not a stage: `lines.dvc` and `continuum.dvc` hold what it wrote |
| `lines.py` | HITRAN's records, and the sum of the lines in JAX, which a gradient can go through |
| `fast.py` | The same sum in a few seconds, without a gradient |
| `column.py` | The US standard atmosphere, the partition sums, and the continuum |
| `tables/` | The cross-sections of five gases, 4000 to 6500 cm⁻¹ in steps of 0.01, at 16 pressures and 8 temperatures |
| `fits/<name>.json` | Every number of a page; `checks.json` compares the tables with HITRAN's own code |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-spectroscopy
pixi run dvc repro reports/ftm-spectroscopy/dvc.yaml
cp reports/ftm-spectroscopy/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

## Use the tables

```python
from radtrax.spectroscopy import load_opacity

opacity = load_opacity(["CH4", "H2O"], cache_dir="reports/ftm-spectroscopy/tables")
```

Their file names say `HITRAN2020`, because that's the name `radtrax` v0.2.5 looks for. The lines in them are of HITRAN2024, and the attribute `hitran_edition` says so.

Sources: HITRAN2024 (Gordon and others, 2026), downloaded on 31 December 2026; the AFGL US standard atmosphere (Anderson and others, 1986); MT_CKD 4.3 (© Atmospheric and Environmental Research, Inc., 2022), free for research, with its licence in `continuum/LICENSE.md`.
