# Twenty years of CO₂ from ships, in one solve

The data, fits and figures of tutorial 8.1 of the GP series in pyrox (`docs/gp/gp_cg.md`): the CO₂ in the surface water of the North Atlantic, 55,456 hourly readings from 1,095 cruises (SOCAT version 2025, 2005 to 2024). The table of the exact GP has 24.6 GB. Here it is solved by preconditioned conjugate gradients, which only multiply with the table and never store it.

The GP is a yearly rhythm, a weather of some weeks and a detail of some hours. Its nine settings are fitted with dense scores on eight parts of the record, without the 110 hidden cruises.

| Typical error, µatm | 110 hidden cruises (5,929 readings) | No ships in 2016 (4,772 readings) |
|---|--:|--:|
| The trend alone | 25.7 | 26.9 |
| One wave a year per box of 5° | 18.6 | 15.5 |
| Two waves a year per box of 5° | 15.8 | 13.1 |
| A GP that sees one year only, dense | 14.2 | nothing to work with |
| The GP on all years, from products | 14.1 | 12.1 |

**Twenty years are not better than one if there are other ships in the same year** (−1.1 to 1.0 µatm). They are needed for a year without ships, and there the gain over the best cycle per box is small (0.3 to 1.7 µatm, 95 % of the draws of whole cruises).

| File | What it is |
|---|---|
| `data/hourly.npz` | One mean per ship and hour, from `fetch_ships.py` |
| `data/land.json` | The coast for the maps, from `cut_coast.js` |
| `data/times.csv` | Seconds and memory of pyrox-gp, from `in_pyrox.py`: the map, the score and its slopes on the first 10,000 readings, and the map on all. A measurement, run once |
| `fits/settings.json` | The settings, and those from whole cruises and from single years only. The two agree on the size of the rhythm, the detail and the noise, but not on the reach of the rhythm (1,450 and 930 km), nor on the weather: from single years its memory stops at the lower limit, one day |
| `fits/explain.json`, `explain.npz` | 2016 alone against the dense solve: steps, condition numbers, errors of the map and probes of the log-determinant |
| `fits/hidden.json`, `hidden.csv` | The 110 hidden cruises, by method and by reading |
| `fits/quiet.json` | All of 2016 from the 19 other years, with settings that are fitted again without 2016 |
| `fits/maps.json`, `maps.npz` | Two days of 2016 from all readings, and how much the maps still move from a residual of 1 % to one of 0.01 % |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/cg.mjs` | Every figure in one module: what the tutorial's page loads |
| `cg.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/) and [`gp-two-coasts/`](../gp-two-coasts/) |
| `model.py` | The kernel, the products in tiles, the preconditioner and the solver |
| `check.py` | All of these against dense algebra, on 700 readings |

```bash
pixi run data-pull --recursive reports/gp-preconditioned-cg
pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml      # the fits (about an hour on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-preconditioned-cg/html/cg.mjs ../pyrox/docs/gp/figures/
```
