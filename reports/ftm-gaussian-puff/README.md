# The Gaussian puff

The fits and figures of chapter 4 of the methane series in plumax (`docs/methane/`): when a row of puffs is a plume, what puffs say of a real film in a wind that changes, and which random paths wave as real plumes do.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 4.1 One puff, then many (`ftm_one_puff.md`) | `fit_rows.py`, `draw_one_puff.py`, `one_puff.js` | `methane-one-puff` |
| 4.2 Wind and leak that change with time (`ftm_film.md`) | `fit_film.py`, `fit_turns.py`, `draw_film.py`, `film.js` | `methane-film` |
| 4.3 Random puff paths (`ftm_random_paths.md`) | `fit_paths.py`, `draw_random_paths.py`, `random_paths.js` | `methane-random-paths` |

## The data

`data.dvc` holds both files. The script that wrote them, `fetch_film.py`, is not a stage.

| File | What it is | From |
|---|---|---|
| `data/film.npz` | Three pictures of a metered leak of 150 kg/h within 29 s, on cells of 5 m, and ten minutes of wind from a mast and a lidar | Eastwood and others (2025): AVIRIS-3, CC BY 4.0, and the winds, Apache 2.0, on Zenodo |
| `data/winds.npz` | The wind at METEC by the minute, 28 January to 16 May 2022 | The test data of FastGaussianPuff (Jia and others 2025), MIT |

`fit_paths.py` also reads the landfill plumes and the 400 simulated pictures of chapter 3 from `../ftm-gaussian-plume`.

## What it says

- Equal puffs two widths apart swing by 1.4 % around the plume's formula, three widths apart by 22 %. Puffs that grow swing by 2 % (F), 4 % (D), 11 % (B) and 20 % (A) at two widths, and by 3 % (B) and 7 % (A) at 1.5. A dense row is the formula to within 0.2 %, for all letters from 50 m to 5 km.
- The first picture of the film has 9 to 13 g of gas a metre near the pipe and 33 and 41 g at 825 and 975 m. Puffs in the mast's wind miss the gas per metre by a factor of 1.60, a steady plume by 1.81 (one scale for each, 19 steps of 150 m). On the 13 steps that every wind record reaches, near the pipe, the steady plume is as good or better: 1.61 against 1.71, and 1.87 with the wind at 2 m. The puffs need a scale of 1.46, and we don't know why.
- A plume as wide as Briggs' curve for D, cut off at 130 ppm m as the picture is, looks as narrow as the real ribbon. So the film can't say how wide a puff is.
- The gas 700 to 1,200 m away went at 3.2 m/s while the mast had 6.6 m/s.

| Gas beside a straight plume, middle case of 8,793 looks, m | Last minute's wind | Mean of 10 minutes | Mean of an hour |
|---|---|---|---|
| at 300 m | 8 | 31 | 59 |
| at 1 km | 93 | 39 | 173 |
| at 3 km | 422 | 141 | 345 |

- Gusts at METEC are 25 % of the wind and last 4.8 minutes. With Taylor's law that gives a swing of 212 m at 1 km, and the 400 simulated pictures have 215 m. At 4 km it's 605 against 412 m. Without the loss from taking out each hour's mean the gusts last for 7 minutes, and the law says 249 and 770 m.
- On 545 real plumes, gusts that all puffs share are ahead of one push at the start by 0.6 nats a plume, of a gust that each puff keeps by 5.2, of METEC's own numbers by 23 and of a straight line by 59. But the learned gust is 2.2 times the wind and lasts for 8 to 10 m: a plain random walk. Held at METEC's memory of 1,000 m it is 5.4 behind. In the simulation one push at the start is 30 behind, each puff's own gust 37, and METEC's own gusts for all 98.
- One picture is 142 % off the mean of 400 at 1 km, the mean of 16 is 54 % off.

| File | What it is |
|---|---|
| `puffs.py` | What the scripts share: the settings, the widths of a puff, and how the numbers are saved |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-gaussian-puff
pixi run dvc repro reports/ftm-gaussian-puff/dvc.yaml   # about a minute and a half
cp reports/ftm-gaussian-puff/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
