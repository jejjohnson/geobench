# From detections to one map

The data and figures of chapter 23 of the methane series in plumax (`docs/methane/`): thousands of finds of well pads become one list of sites, with what it misses and what is new.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 23.1 One site seen many times (`ftm_one_site.md`) | `merging.py`, `fit_one_site.py`, `draw_one_site.py`, `one_site.js` | `methane-one-site` |
| 23.2 How complete is it? (`ftm_how_complete.md`) | `lists.py`, `fit_how_complete.py`, `draw_how_complete.py`, `how_complete.js` | `methane-how-complete` |
| 23.3 New since last year (`ftm_since_last_year.md`) | `history.py`, `fit_since.py`, `draw_since_last_year.py`, `since_last_year.js` | `methane-since-last-year` |

`read_dates.py` reads 32 Sentinel-2 pictures with the network `field_0` of `ftm-infrastructure`, and `list_sites.py` writes the final list. The report borrows the modules, the networks and the pads of `ftm-infrastructure`, which must be pulled too.

## The truth, and what stands in for it

- Settings are chosen on the practice ground of chapter 22 (10 by 15 km), and lists are judged on its test ground (30 by 15 km). The judge is the open map, which lacks pads.
- So 23.2 and 23.3 also use our eyes: one observer (Claude), on the pictures at 10 m, with no second opinion. `looked/lists.json` has 132 places drawn at random from the seven ways to be on three lists, looked at without knowing which. `looked/squares.json` has the pads that no list has in 48 random squares of 1 km (row and column inside the square), and the number of spots that were unclear. `looked/years.json` has 110 places with the year in which a pad came or went.
- The places of `years.json` were drawn from three groups: those where the model or the lists saw a change were drawn more often. The scores weigh them back. The lines for the jumps of 23.3 are read off the same places; the model never saw them.
- The fits stop if a place that we looked at is no longer on the lists. Then the looking has to be done again.

| File | What it is |
|---|---|
| `dates/<scene>.npz` | The finds of a picture (boxes in pixels of the field, scores) and its map of hills |
| `years.npz` | The middle picture of each year, red, green and blue, in 255 steps of the logarithm of reflectance |
| `fits/<name>.json`, `fits/since.npz` | Every number of a page; the scores and chances of 1,248 places in nine years |
| `sites.csv` | One row for each of 1,083 places: where, how large, which lists have it, in how many of eight pictures, its score, the chance that the map has it, and its first year (empty if unknown; 2018 means 2018 or before) |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-site-map reports/ftm-infrastructure
pixi run dvc repro reports/ftm-site-map/dvc.yaml
cp reports/ftm-site-map/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Copernicus Sentinel-2 data, 2018 to 2026, modified; outlines © OpenStreetMap contributors (ODbL), through the Overture Maps Foundation, release 2026-12-16.0; pads of Ramachandran and others 2024 (CC BY 4.0); plumes of Cusworth and others 2026, from the Global Airborne Observatory.
