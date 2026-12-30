# Spatial GPs on the parameters

The fits and figures of chapter 13 of the extremes series in pyrox (`docs/xtreme/`): the numbers of a GEV as Gaussian processes on a map. Each page has its own scripts to fit, script to draw and drawing code. The 110 stations that teach are those of chapter 12 ([`xev-iberia-stations`](../xev-iberia-stations/README.md)), with shared code from it. The law's axis comes from [`xev-three-tails`](../xev-three-tails/README.md), and the map from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 13.1 A GP on the location (`xev_gp_location.md`) | `fit_location.py`, `fit_storms.py`, `draw_gp_location.py`, `gp_location.js` | `iberia-gp-location` |
| 13.2 GPs on location, scale and shape (`xev_three_fields.md`) | `fit_three.py`, `fit_three_nuts.py`, `draw_three_fields.py`, `three_fields.js` | `iberia-three-fields` |
| 13.3 Covariates in space (`xev_space_covariates.md`) | `fit_covariates.py`, `draw_space_covariates.py`, `space_covariates.js` | `alps-space-covariates` |
| 13.4 Return-level maps with uncertainty (`xev_level_maps.md`) | `fit_levels.py`, `draw_level_maps.py`, `level_maps.js` | `iberia-level-maps` |

The tests of 13.1, 13.2 and 13.4 are 596 gauges with 5 or more whole years that chapter 12 left out, 7,081 gauge-years. No fit sees them.

## What it says

**13.1 A GP on the location**

- **The location is a smooth map plus a part of each place**: the map goes up and down by 0.32 in the logarithm and forgets itself over 202 km (121 to 405), and two neighbours differ by 0.18 each for reasons of their own.
- **At unseen gauges** it beats a group without a map by 13 nats in 100 years, and the law of the nearest station by 4.
- **It has never heard of mountains.** Above 900 m, 18 % of the years pass a height that 10 % should.
- **Shared storms do little harm here.** On made-up networks the 90 % ranges hold the truth in 89 % of the cases, with storms of their own and with shared ones.

**13.2 GPs on location, scale and shape**

- **The relative spread σ/μ has a map**, worth 136 nats of evidence. It finds the Mediterranean without being told where the sea is.
- **The shape hardly has one**: 3 nats, and nothing at the unseen gauges.
- NUTS on the exact law gives the same dials as the shortcut that turns each record into a Gaussian (6 of its 1,600 steps diverged).

**13.3 Covariates in space**

- **Height comes first.** The hottest day of the summer in the Alps falls by 7.9 °C per km (7.7 to 8.1). With it, the typical error at a station that the map hasn't seen goes from 4.4 to 1.1 °C. A plain line in the height without a map does it as well, with 1.0 °C. The map earns its place in the evidence, not in these guesses.
- **The leftovers say what is missing**: the distance to the sea and the depth of the valley take it to 0.9 °C. Forest and towns add nothing.
- **From the valleys to the peaks**: a map that has only seen stations below 1,000 m is off by 2.1 °C above, and by 13.1 without the height.

**13.4 Return-level maps with uncertainty**

- **For rain the forest alone does more than the height alone**, a gauge that has stood there for a century. With height, valley, sea and forest the score at unseen gauges rises by 7.2 nats in 100 years.
- **The middle map is not a possible map**: its highest 100-year level is 270 mm, that of a possible map 288 (245 to 360).
- **Far out**, 86 of 7,081 unseen years pass their 1-in-100 height (71 should) and 9 their 1-in-1,000 height (7 should). Without the land it is 113 and 21.
- **Turís, 710.8 mm in a day**: once in 17,000 years at that gauge. If all 12,551 gauge-years of the table were at places like it, 0.7 such days would be due.

| File | What it is |
|---|---|
| `fetch_gauges.py`, `fetch_heat.py` | Cut AEMET's table to the unseen gauges, and to the hottest day of each summer (both need the storage variables of `.env.example`) |
| `fetch_alps.py` | The hottest day of each summer at stations in and around the Alps, from GHCN-Daily |
| `fetch_land.py` | Height, hills, distance to the sea, forest and towns at the stations and in the cells of the maps |
| `fields.py` | The shared model: numbers of a GEV as fields, records as Gaussian votes, weighted draws of the hyperparameters, joint draws at new places |
| `rain.py`, `heat.py` | The two examples: records, votes and scores |
| `show.py`, `spatial.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-iberia-space-maxima reports/xev-iberia-stations reports/xev-spatial-fields
pixi run dvc repro reports/xev-spatial-fields/dvc.yaml
cp reports/xev-spatial-fields/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Sources: AEMET (rain and heat in Spain), GHCN-Daily of NOAA (the Alps, public domain), Terrain Tiles on AWS (heights; Mapzen and others), ESA WorldCover 2021 (land cover, CC BY 4.0), Natural Earth (the coast, public domain).
