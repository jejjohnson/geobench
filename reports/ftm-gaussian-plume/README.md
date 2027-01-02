# The Gaussian plume

The fits and figures of chapter 3 of the methane series in plumax (`docs/methane/`): the steady plume, what real releases say of each of its parts, and what sources do that aren't a point at the ground.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 3.1 From carrying and mixing to the plume (`ftm_plume_formula.md`) | `fit_formula.py`, `draw_plume_formula.py`, `plume_formula.js` | `methane-plume-formula` |
| 3.2 Ground, lid and dispersion curves (`ftm_ground_and_lid.md`) | `fit_ground.py`, `draw_ground_and_lid.py`, `ground_and_lid.js` | `methane-ground-and-lid` |
| 3.3 Plume rise (`ftm_hot_gas.md`) | `fit_rise.py`, `draw_hot_gas.py`, `hot_gas.js` | `methane-hot-gas` |
| 3.4 A meandering centreline (`ftm_wavy_axis.md`) | `make_blowout.py`, `fit_axis.py`, `draw_wavy_axis.py`, `wavy_axis.js` | `methane-wavy-axis` |
| 3.5 Several sources, lines and areas (`ftm_many_sources.md`) | `fit_sources.py`, `draw_many_sources.py`, `many_sources.js` | `methane-many-sources` |

## The data

`data.dvc` holds both files. The scripts that wrote them are not stages.

| File | What it is | Written by |
|---|---|---|
| `data/grass.npz` | Project Prairie Grass: 68 releases of sulphur dioxide, with the samplers of five arcs and six towers, and the wind and temperature of a mast | `fetch_grass.py`, from an open transcription (CC0) of Barad (1958) |
| `data/landfills.npz` | 1,083 plumes over 151 landfills: gas, middle and width in steps of 50 m, the published rate and wind | `fetch_landfills.py`, from Dogniaux and others (2025), GHGSat, CC BY-NC-SA 4.0 |

`data/landfills.npz` has numbers worked out from the pictures, and no picture. `fit_rise.py` also reads ERA5 at Midland from `../ftm-near-ground/data`.

## What it says

- The mean of 315 arcs is a bell but for 3.6 % of the gas. Widths grow as the distance to the power 0.84 by day and 0.70 by night; one mixing everywhere says 0.5. A wall at 100 m finds 1.02 times the gas in the middle release, and 0.91 to 1.14 in 8 of 10.
- Golder's letter and Briggs' curves get 71 % of 315 peaks within a factor of two (the middle one is 0.89 times the measured gas): 97 % for C, 51 % for F; At 800 m it is 1.32 times the measured gas by day and 0.34 times by night. The curves were drawn partly from these releases.
- Briggs' 1.6 and 2.6 both follow from one entrainment number, 0.6. Around noon at Midland the gas of a flare that burns 100, 1,000 or 10,000 kg/h ends at 26, 101 and 373 m in the middle hour.
- One simulated picture is 57 m wide at 1 km and the mean of 400 is 222 m, since the middle swings by 215 m. In 545 real plumes the Matérn prior learns 206 to 239 m and 391 to 404 m.

| Off by in the middle plume of the other half, m | Covered gap | Covered far end |
|---|---|---|
| straight line | 109 and 88 | 190 and 155 |
| random walk | 72 and 75 | 177 and 136 |
| Matérn prior | 84 and 81 | 185 and 153 |
| ruler: join the edges, or go on beside the line of the seen part | 72 and 75 | 187 and 149 |

The ruler learns nothing and wins in the gap. The prior adds a bar: its 80 % hold 82 to 87 % of the real middles.

- A nose 1 km from a field of 500 m reads 39 % of its leak if it takes the field for a point (letter D). 930 real plumes are 96 m wide at the pinned source in the middle case.

| File | What it is |
|---|---|
| `grass.py` | Reads the releases: peaks, widths and gas on each arc, and the wind near the ground |
| `plume.js` | What the figures share: Briggs' widths, and points over two axes |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-gaussian-plume
pixi run dvc repro reports/ftm-gaussian-plume/dvc.yaml   # about six minutes
cp reports/ftm-gaussian-plume/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
