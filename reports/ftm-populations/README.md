# How many leaks are there, and how big?

The data and figures of chapter 28 of the methane series in plumax (`docs/methane/`): from a table of plumes back to all the leaks that flew by below, with those that the camera missed and with what it misread.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 28.1 When, how big, seen or not (`ftm_seen_or_not.md`) | `fit_eye.py`, `fit_thinned.py`, `draw_seen_or_not.py`, `seen_or_not.js` | `methane-seen-or-not` |
| 28.2 Heavy tails (`ftm_few_leaks.md`) | `fetch_laser.py`, `fit_few.py`, `draw_few_leaks.py`, `few_leaks.js` | `methane-few-leaks` |
| 28.3 The missing-mass paradox (`ftm_missing_mass.md`) | `fit_missing.py`, `fit_repair.py`, `draw_missing_mass.py`, `missing_mass.js` | `methane-missing-mass` |
| 28.4 The next blowout (`ftm_next_blowout.md`) | `fit_blowout.py`, `draw_next_blowout.py`, `next_blowout.js` | `methane-next-blowout` |
| 28.5 Can you trust it? (`ftm_trust_it.md`) | `fit_flights.py`, `fit_trust.py`, `draw_trust_it.py`, `trust_it.js` | `methane-trust-it` |

`machine.py` is the model of every page: leaks with log-normal sizes, a chance to be seen that depends on the real size and the wind, a reading that is off by a random factor, and a pace that is summed over. `grids.py` finds its posterior on a grid, for many records at once. `leaks.js` is what the figures share. The report borrows the looks of the aircraft from `xev-permian-looks` and the flights of 2019 to 2021 from `xev-permian-marks`.

## The truth, and what stands in for it

- Nobody measured the leaks on the ground. What the camera sees and how it misreads comes from 753 pairs of looks at one source some minutes apart (`fit_eye.py`). Both looks of a pair use the same wind and the same method, so what they get wrong together is not in it. A test that hides strips or flights has an eye that hasn't seen their looks either.
- The list of strips comes from the plumes, so a strip without any plume is missing, or its time counts for the strip before it.
- The laser survey is from some years before the flights of 2024 (its paper gives no dates), over other parts of the basin. They are two samples of leaks, not two looks at the same ones.

| File | What it is |
|---|---|
| `data/laser_facilities.csv`, `data/laser_sources.csv` | Emission in kg/h of each facility and each source in the laser survey of Kunkel and others 2023 (`fetch_laser.py`, by hand: the archive is slow) |
| `fits/eye.json` | The camera's eye, with draws that the other fits use |
| `fits/<name>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/ftm-populations data/raw
pixi run dvc repro reports/ftm-populations/dvc.yaml
cp reports/ftm-populations/html/*/*.mjs ../plumax/docs/methane/figures/   # plumax holds a copy of each module
```

Sources: plumes and looks of the Permian Basin in 2019 to 2021 (Cusworth and others 2021 and 2022) and in 2024 (Cusworth and others 2026), from the Global Airborne Observatory and NASA's AVIRIS-NG; facilities of Kunkel and others 2023, doi:10.1021/acs.est.3c00229 (CC BY 4.0).
