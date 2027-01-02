# The planet's plumes

The fits and the figures of chapter 34 of the methane series in plumax (`docs/methane/`): a year of TROPOMI read by a small network, its finds checked by a second model, many days stacked, sharp satellites pointed by a wide one, and the world's leaks added up by size.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 34.1 Scan the world (`ftm_scan_the_world.md`) | `fit_eye.py`, `scan.py`, `plant.py`, `fit_scan.py`, `draw_scan_the_world.py` | `methane-scan-the-world` |
| 34.2 Plume or artefact? (`ftm_plume_or_artefact.md`) | `fit_artefact.py`, `judge_year.py`, `draw_plume_or_artefact.py` | `methane-plume-or-artefact` |
| 34.3 Stack the days (`ftm_stack_the_days.md`) | `fit_stack.py`, `draw_stack_the_days.py` | `methane-stack-the-days` |
| 34.4 Tip and cue (`ftm_tip_and_cue.md`) | `fit_cue.py`, `draw_tip_and_cue.py` | `methane-tip-and-cue` |
| 34.5 Global statistics (`ftm_global_statistics.md`) | `fit_total.py`, `draw_global_statistics.py` | `methane-global-statistics` |

## The data

All of it is in `data/` (DVC, `data.dvc`). The scripts that made it aren't stages: they read 5,134 orbits from the network, or a catalogue that grows each day.

| File | What it holds | Made by |
|---|---|---|
| `year/<month>.npz` | the methane of the best readings over land, without the camera's stripes; the tiles; the published plumes in them; how many readings each square of one degree had | `fetch_year.py` |
| `finds.npz` | all fields of the retrieval around each find of the network | `cut_year.py finds`, after `scan.py` |
| `places.csv`, `places.npz` | eight sites with a known leak and 60 quiet places, and every look at them | `choose_places.py`, `cut_year.py places` |
| `labels_*.npz`, `published.csv` | labelled tiles, and the 2,974 plumes of 2021 (Schuit and others, CC BY 4.0) | `fetch_labels.py` |
| `sharp.npz` | 42,099 plumes of methane and 55,324 looks of Carbon Mapper's catalogue on 2 January 2027 | `fetch_sharp.py` |

If the network changes, `scan.py` makes other finds. Then `cut_year.py finds` must run again before `judge_year.py`, which stops if the two don't fit. It needs the orbits in `raw/year/`.

Contains modified Copernicus Sentinel-5P data of 2021, processed by SRON.

## What it says

- At new places the network finds 69 % of the plumes with 1 % of the empty tiles, the loudest spot 31 %. It flags 70 % of the published plumes of 2021, the loudest spot 45 %. Half of the planted leaks are seen at about 40 t/h. On giants the loudest spot is better.
- All 2,242 empty tiles of the training set come from six orbits, and only four of the tiles lie on Greenland. A third of the finds lie on its ice.
- The second model has 92 % of pairs in the right order, the misfit of the retrieval alone 84 %. 27 % of the finds on Greenland still pass.
- The average of many days stops at a false leak of 4.4 t/h. Without the pattern of the ground it goes on to 1.6 t/h with 160 days.
- 200 looks down TROPOMI's list find 44 % of the methane at 3,480 places, looks anywhere 5 %. Scaled up, the same list is 8.1 times too high.
- TROPOMI's plumes carry 11.4 Tg a year, about 16 above 25 t/h with the missed ones. Small leaks add about 8 to 150.

## The files

| File | What it is |
|---|---|
| `orbits.py` | An orbit as a picture, cut into tiles |
| `eye.py` | The first network, and the rule without one |
| `clues.py` | The 25 clues of the second model |
| `stack.py`, `cue.py`, `sky.py`, `scores.py` | Turning and averaging; places and looks; clear looks for each square; scores |
| `world.js`, `drawing.py` | What the figures share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-planet-plumes
pixi run dvc repro reports/ftm-planet-plumes/dvc.yaml   # about twenty minutes on four cores
cp reports/ftm-planet-plumes/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
