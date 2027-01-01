# Find the infrastructure

The data, networks and figures of chapter 22 of the methane series in plumax (`docs/methane/`): where the sites stand that could leak, found in satellite pictures with labels from the open map.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 22.1 Sites from above (`ftm_from_above.md`) | `fit_above.py`, `draw_from_above.py`, `from_above.js` | `methane-from-above` |
| 22.2 Labels from open maps (`ftm_open_maps.md`) | `fit_maps.py`, `fit_worse.py`, `draw_open_maps.py`, `open_maps.js` | `methane-open-maps` |
| 22.3 What is in this tile? (`ftm_tile.md`) | `judge_tile.py`, `fit_tiles.py`, `fit_kinds.py`, `draw_tile.py`, `tile.js` | `methane-tile` |
| 22.4 Where exactly? (`ftm_where.md`) | `finder.py`, `fit_nets.py`, `read_fields.py`, `scores.py`, `fit_where.py`, `draw_where.py`, `where.js` | `methane-where` |
| 22.5 Outlines and tanks (`ftm_count_tanks.md`) | `fit_count.py`, `draw_count_tanks.py`, `count_tanks.js` | `methane-count-tanks` |
| 22.6 Radar, heat, lights (`ftm_beyond_colour.md`) | `fit_beyond.py`, `draw_beyond_colour.py`, `beyond_colour.js` | `methane-beyond-colour` |
| 22.7 A new country (`ftm_new_country.md`) | `fit_regions.py`, `fit_country.py`, `draw_new_country.py`, `new_country.js` | `methane-new-country` |

## The truth, and what stands in for it

- The judge is the open map, and it has holes: 22.2 measures them against pads that experts drew. `looked.json` holds what we saw by eye at 40 finds and 40 misses of 22.4, one person, at 10 m.
- The Delaware field is cut into squares of 5 km. Networks learn from 40 of them, lines and the settings of the rival are chosen on 6, and 18 in the north-east judge. Nobody searched for better settings of the network itself (steps, rate, the parts of the loss).
- The eight other fields are judged on a strip of 10 by 20 km. Networks with a few labels learn from the strip west of it.
- 22.3 holds out whole Sentinel-2 scenes, and takes a second look at places that the experts of METER-ML checked: 803 were fetched, and the 726 that lie at least 2 km from any tile to learn from are judged. Some scenes overlap, so a few places are in two folds: `fit_kinds.py` also scores without them (`twice`).
- `fetch_tiles.py`, `fetch_checked.py` and `fetch_guide.py` take the clearest scene that the archive's search gives on that day. A later run may get others, so the tiles in DVC are the record; `tiles.npz` names its scenes.
- `looked.json` is by eye, on 40 finds and 40 misses drawn at random from `field_0`. `draw_where.py` stops if that network's finds change.

| File | What it is |
|---|---|
| `fields/<name>.npz`, `.json` | Six bands of Sentinel-2 at 10 m, and the outlines there |
| `fields/radar.npz`, `lights.npz` | Five passes of Sentinel-1 over the Delaware field; light and heat of five nights from VIIRS |
| `tiles.npz`, `checked.npz`, `guide.npz` | Tiles of seven kinds of sites; the places that experts checked; the pictures of 22.1 |
| `experts.json` | Pads that experts drew in three fields, and those that their network found |
| `nets/`, `maps/` | The trained networks, and what each says about its fields |
| `fits/<name>.json` | Every number of a page |
| `detected.csv` | The pads found on ground that no network learned from, for the chapters that come after |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-infrastructure
pixi run dvc repro reports/ftm-infrastructure/dvc.yaml   # from nothing: about five hours on four cores, most of it training
cp reports/ftm-infrastructure/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Copernicus Sentinel-1 and Sentinel-2 data, 2026, modified; VIIRS on NOAA-20, by NOAA; outlines © OpenStreetMap contributors (ODbL), through the Overture Maps Foundation, release 2026-12-16.0; places of METER-ML (Zhu and others 2022, CC BY 4.0); pads of Ramachandran and others 2024 (CC BY 4.0).
