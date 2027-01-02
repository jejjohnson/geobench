# Invert the planet

The long runs, the fits and the figures of chapter 33 of the methane series in plumax (`docs/methane/`): from the methane that a satellite and flasks measured in 2019 back to its sources, with the model of chapter 32 ([`ftm-around-the-planet`](../ftm-around-the-planet/README.md)).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 33.1 Regions and responses (`ftm_regions.md`) | `fit_regions.py`, `draw_regions.py`, `regions.js` | `methane-regions` |
| 33.2 Global 4D-Var (`ftm_backwards.md`) | `run_footprints.py`, `run_window.py`, `fit_backwards.py`, `draw_backwards.py`, `backwards.js` | `methane-backwards` |
| 33.3 The ensemble way (`ftm_local_filter.md`) | `run_filter.py`, `fit_local_filter.py`, `draw_local_filter.py`, `local_filter.js` | `methane-local-filter` |
| 33.4 Sources and OH together (`ftm_sources_and_oh.md`) | `fit_sources_and_oh.py`, `draw_sources_and_oh.py`, `sources_and_oh.js` | `methane-sources-and-oh` |
| 33.5 Bright deserts, stripes (`ftm_bright_deserts.md`) | `fit_bright_deserts.py`, `draw_bright_deserts.py`, `bright_deserts.js` | `methane-bright-deserts` |
| 33.6 Wetlands and a late peak (`ftm_late_peak.md`) | `fit_late_peak.py`, `draw_late_peak.py`, `late_peak.js` | `methane-late-peak` |

## How it fits together

`straight.py` takes the model of chapter 32 and leaves out the limiter of its transport, so that twice the gas gives exactly twice the answer, and JAX gives the same day backwards. `eyes.py` turns every reading of the satellite into weights on the model's layers, with the satellite's own guess for the top two of its twelve layers.

`run_responses.py` carries 1 Tg of each of 24 sources (14 regions, with wetlands apart where there are any) from each month to the end of the year, and the same for the air on 1 January, OH in 16 belts and seasons, and rival maps. What the instruments would read is the matrix **H** that 33.1 and 33.3 to 33.6 share (`inverse.py`). `beliefs.py` says how wrong the maps may be and `trust.py` how wrong the readings may be. `truth.py` makes a world with other maps, whose sources are known.

`run_window.py` (33.2) solves for a flux in every box and month with conjugate gradients, and `run_filter.py` (33.3) with a crowd of worlds and a localised ensemble filter.

## The data

`data/` (DVC, `data.dvc`) is written by `fetch_more.py`, which isn't a stage. The winds, maps, flasks and columns are those of `ftm-around-the-planet`.

| File | What it holds | Source |
|---|---|---|
| `water.npz` | the area of wet ground in each box and month of 2019 | WAD2M 2.0, Zhang and others (2021), CC BY 4.0 |
| `others.npz` | another group's sources for 2019, by month | CarbonTracker Europe-CH4, Erkkilä and others (2023), CC BY-SA 4.0 |
| `pixels.npz` | single pixels over Algeria on five days of July 2019, as they came and corrected | Balasus and others (2023); contains modified Copernicus Sentinel data [2019] |

## What it says

Ranges hold 90 %.

- The 24 sources of 2019 add up to 580 Tg (572 to 587) if OH is taken as known. The maps say 592. Small wetlands and islands let out another 4 Tg, which stay as the maps have them.
- About 40 readings of the satellite count as one, because the misses of neighbours and of months next to each other are alike. Without that the satellite misses flasks that it never saw by 46 ppb, and with it by 20.
- In a made-up world the sum is right, but the truth of 8 of 24 sources lies outside of their ranges: the pattern inside a region is fixed.
- With a flux for every box and month the same readings give 581 Tg, and a made-up world is missed by 4.6 Tg a source instead of 5.0. Twelve rounds, no range.
- An ensemble filter with 32 worlds and the satellite alone agrees with the closed answer for each source (555 Tg in all, 530 to 580, against 573). Without a limit to how far a box may look it is too sure of itself.
- With OH free the range of the sum grows from 7 to 18 Tg on either side. For 2019 the answer then slides to 512 Tg and 15 % less OH, which is hard to believe.
- 10 ppb too much over North Africa and the Middle East make 9 Tg of false sources, and 10 Tg of false sinks downwind.
- The wetlands of the north are centred 25 days after mid-July (18 to 32), 11 days later than in WetCHARTs. We can't tell the season of the tropics.

## The files

| File | What it is |
|---|---|
| `world.py`, `drawing.py`, `shared.js` | What the scripts and the figures share |
| `window.py` | The whole year forwards and backwards, for 33.2 |
| `fits/<name>.json` | Every number of a page; `fits/<run>.npz` holds a long run |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-around-the-planet reports/ftm-invert-the-planet
pixi run dvc repro reports/ftm-invert-the-planet/dvc.yaml   # about three hours on four cores, five minutes of it without the long runs
cp reports/ftm-invert-the-planet/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```
