# Spatial GPs on the parameters

The fits and figures of chapter 13 of the extremes series in pyrox (`docs/xtreme/`): the numbers of a GEV as Gaussian processes on a map. Each page has its own scripts to fit, script to draw and drawing code. The 110 stations that teach are those of chapter 12 ([`xev-iberia-stations`](../xev-iberia-stations/README.md)), with shared code from it. The law's axis comes from [`xev-three-tails`](../xev-three-tails/README.md), and the map from [`xev-moving-heat`](../xev-moving-heat/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 13.1 A GP on the location (`xev_gp_location.md`) | `fit_location.py`, `fit_storms.py`, `draw_gp_location.py`, `gp_location.js` | `iberia-gp-location` |
| 13.2 GPs on location, scale and shape (`xev_three_fields.md`) | `fit_three.py`, `fit_three_nuts.py`, `draw_three_fields.py`, `three_fields.js` | `iberia-three-fields` |
| 13.3 Covariates in space (`xev_space_covariates.md`) | `fit_covariates.py`, `draw_space_covariates.py`, `space_covariates.js` | `alps-space-covariates` |
| 13.4 Return-level maps with uncertainty (`xev_level_maps.md`) | `fit_levels.py`, `draw_level_maps.py`, `level_maps.js` | `iberia-level-maps` |
| 13.5 Space and time (`xev_space_time.md`) | `fit_trend.py`, `fit_trend_tests.py`, `draw_space_time.py`, `space_time.js` | `iberia-space-time` |
| 13.6 Many stations (`xev_many_places.md`) | `fit_many.py`, `draw_many_places.py`, `many_places.js` | `iberia-many-places` |
| 13.7 Slope and facing (`xev_hillsides.md`) | `fit_hillsides.py`, `fit_hillside_widths.py`, `draw_hillsides.py`, `hillsides.js` | `iberia-hillsides` |

The tests of 13.1, 13.2 and 13.4 are 596 gauges with 5 or more whole years that chapter 12 left out, 7,081 gauge-years. No fit of 13.1 to 13.4 sees them.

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

**13.5 Space and time**

- **The hottest day of the summer warms by 2.7 °C for each °C of the globe** (2.2 to 3.1) over mainland Spain and the Balearic Islands. The map of it is hardly known: from 2.4 to 3.2, with ranges as wide as that.
- **A summer is a push of whole regions**: 1.2 °C strong, with a lengthscale of 325 km. Without it the 90 % range of the mean slope over the stations is 3 times as narrow.
- **Told in 2005**: the mean over the stations in 2006 to 2025 falls inside its 90 % range in 19 of 20 summers with the push and in 8 without. Asked about one station at a time the two are alike. A law that stands still sees 33 % of the years above its 1-in-10 height.

**13.6 Many stations**

- **The short records help**: the score at hidden gauges rises by 8 nats in 100 years when all others teach and not the long records alone (the dials are the same in both cases, learned from all). A part of it is storms that neighbours share. The lengthscale of the location is 53 km (43 to 66) with all 706 gauges, and about 200 km with 110.
- **400 inducing points** reach the exact evidence to 8 nats and the map to 0.2 of its own spread. 400 random features miss 141 nats.
- **They fail on different sides**: with too few random features the map is wrong and sure, with too few inducing points rough and unsure.
- **The cost**: 10 s per evidence for 4,000 stations with the full kernel, 0.7 s for 16,000 with 200 shapes.

**13.7 Slope and facing**

- **One effect of the facing for all of Iberia does nothing** (−1 nat of evidence), since the rain comes from another side in each region. The steepness gives 5 nats and no better score.
- **A rain wind that is a field** gives 28 nats, and 2.6 nats in 100 years where a whole block of about 110 km is hidden. At single hidden gauges its gain can't be told from zero. Shuffled hillsides gain nothing.
- **It is a wind**: it points within 45° of the mean wind of ERA5 on the wettest days at 88 % of the gauges, though the model has seen only rain and terrain.
- **The lift of the real wind** does the same with one number: 6.8 % (5.7 to 7.9) on the wettest day for each cm/s, 43 nats of evidence, 2.6 nats in 100 years at hidden blocks and 0.6 at hidden gauges.
- **The hillside is wide**: up to a blur of 5 km the facing is worth nothing, and most at 20 km. That width was picked with all gauges in view, so the tests are not fully blind to it.

| File | What it is |
|---|---|
| `fetch_gauges.py`, `fetch_heat.py` | Cut AEMET's table to the unseen gauges, and to the hottest day of each summer (both need the storage variables of `.env.example`) |
| `fetch_alps.py` | The hottest day of each summer at stations in and around the Alps, from GHCN-Daily |
| `fetch_land.py` | Height, hills, distance to the sea, forest and towns at the stations and in the cells of the maps |
| `fields.py` | The shared model: numbers of a GEV as fields, records as Gaussian votes, weighted draws of the hyperparameters, joint draws at new places |
| `rain.py`, `heat.py` | The two examples: records, votes and scores |
| `trend.py` | The model of 13.5: a level and a slope as fields, and a map for each summer, by NUTS |
| `many.py` | The fields of 13.6 from a few shapes: random Fourier features and inducing points |
| `fetch_hillsides.py` | The rise of the land after blurs of eight widths, and the wind of ERA5 on the wettest days (needs the storage variables, too) |
| `hillside.py` | The model of 13.7: a rain wind that is a field, its posterior, and the lift |
| `show.py`, `spatial.js` | What the figures of the pages share |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-seville-hottest-day reports/xev-iberia-space-maxima reports/xev-iberia-stations reports/xev-spatial-fields
pixi run dvc repro reports/xev-spatial-fields/dvc.yaml
cp reports/xev-spatial-fields/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

Sources: AEMET (rain and heat in Spain), GHCN-Daily of NOAA (the Alps, public domain), Terrain Tiles on AWS (heights; Mapzen and others), ESA WorldCover 2021 (land cover, CC BY 4.0), Natural Earth (the coast, public domain), ERA5 (the wind, Copernicus Climate Change Service) in the open copy of Open-Meteo.
