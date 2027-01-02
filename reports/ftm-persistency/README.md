# How often does a site leak?

The data and figures of chapter 26 of the methane series in plumax (`docs/methane/`): from a few looks at a site to the share of the time it leaks, the leaks a day, the wait for the next one, and the sites that only look like leaks.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 26.1 Seen k times out of n (`ftm_seen_k_of_n.md`) | `counts.py`, `fit_share.py`, `draw_seen_k_of_n.py`, `seen_k_of_n.js` | `methane-seen-k-of-n` |
| 26.2 Clear looks, misses and false alarms (`ftm_clear_looks.md`) | `watch.py`, `plant.py`, `fit_looks.py`, `draw_clear_looks.py`, `clear_looks.js` | `methane-clear-looks` |
| 26.3 From a fraction to a rate (`ftm_share_to_rate.md`) | `fit_rate.py`, `draw_share_to_rate.py`, `share_to_rate.js` | `methane-share-to-rate` |
| 26.4 Wait time, occurrence, survival and hazard (`ftm_next_leak.md`) | `fit_wait.py`, `draw_next_leak.py`, `next_leak.js` | `methane-next-leak` |
| 26.5 False alarms that come back (`ftm_fools_back.md`) | `read_field.py`, `fit_fools.py`, `draw_fools_back.py`, `fools_back.js` | `methane-fools-back` |

`watch.py` is the detector of every page: it compares the two short-wave bands of Sentinel-2 with days without gas, and looks for a plume in 24 directions. The report borrows the passes over the well from `ftm-band-ratios`, the response of the bands from `ftm-full-light`, the looks of the aircraft from `xev-permian-looks`, and the list of pads from `ftm-site-map`. All of them must be pulled too.

## The truth, and what stands in for it

- Nobody measured the leaks on the ground. So misses and false alarms are measured with leaks of our own, put into the same pictures (`plant.py`, 2,000 at the well; `read_field.py`, 240 at pads), and with places where nothing leaks.
- `data/looked.json` has what one observer (Claude) saw on the 145 pictures of the well, with no second opinion: `p` a plume, `n` none, `u` unsure, `f` a flame, `x` can't be used.
- At the gas field the other 685 pads count as pads without a leak. Some of them may have leaked in 2026.

| File | What it is |
|---|---|
| `data/field.npz` | The log ratio of bands 11 and 12 over 40 by 15 km on 51 days of 2026 (`fetch_field.py`) |
| `fits/well.npz` | What the detector reads in each pass, at the well and at 180 places without a leak |
| `fits/torn.npz`, `fits/planted.npy` | 48 torn plumes of 1 t/h, and the reading of every leak that we put in |
| `fits/field.npz`, `fits/field_planted.npz` | Plumes and their mirror images at 925 pads and 925 empty places, and at 240 pads with a leak of ours |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-persistency reports/ftm-band-ratios reports/ftm-full-light reports/ftm-site-map data/raw
pixi run dvc repro reports/ftm-persistency/dvc.yaml
cp reports/ftm-persistency/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: Copernicus Sentinel-2 data, 2019 to 2026, modified; plumes and looks of Cusworth and others 2026, from the Global Airborne Observatory; pads from `ftm-site-map`, partly © OpenStreetMap contributors (ODbL), through the Overture Maps Foundation.
