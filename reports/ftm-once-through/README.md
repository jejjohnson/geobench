# One leak, once through

The fits and figures of chapter 1 of the methane series in plumax (`docs/methane/`): a leak goes from the valve to a picture and back to kilograms an hour, and the units and sizes on the way.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 1.1 From a valve to kilograms an hour (`ftm_one_pass.md`) | `make_ground.py`, `fit_chain.py`, `fit_teams.py`, `draw_one_pass.py`, `one_pass.js` | `methane-one-pass` |
| 1.2 The units and the sizes (`ftm_units_and_sizes.md`) | `fit_units.py`, `draw_units_and_sizes.py`, `units_and_sizes.js` | `methane-units-and-sizes` |

`chain.py` holds the links of the chain, `units.py` the units. The masks are those of `../ftm-mass-balance`. The ground is the desert of `../ftm-matched-filter`, the torn plumes are those of `../ftm-mass-balance`, and the weather is that of `../ftm-near-ground`. `data/tests.csv` holds the metered leaks of Stanford's satellite test of 2021 and the answers of five teams (`fetch_tests.py`).

## What it says

| Rate at the end over the true one, 8 of 10 | 1,000 kg/h | 5,000 kg/h |
|---|---|---|
| real ground, no outline | -1.90 to 4.81 | 0.42 to 1.56 |
| with an outline | 0.68 to 1.63 | 0.77 to 1.09 |
| and a plume torn by gusts | 0.88 to 2.11 | 0.76 to 1.18 |
| and the wind of ERA5 | 0.61 to 2.45 | 0.48 to 1.58 |

- 31 answers of five teams on 14 passes over a metered leak: the middle of their rates is 0.94 of the truth, with winds of 0.76 of the mast's. Told the wind, their rates go to 1.19.
- 1 ppm m weighs 0.88 of its value at sea level and 15 °C in the middling hour of 2024 in the Permian Basin (0.83 to 0.94 in 9 of 10 hours).
