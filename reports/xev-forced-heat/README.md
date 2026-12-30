# Heat that is driven

The fits and figures of chapter 11 of the extremes series in pyrox (`docs/xtreme/`): a GEV whose location solves an ODE. Each page has its own script to fit, script to draw, drawing code and checks. The hottest days are those of tutorial 2.2, in [`xev-iberia-space-maxima`](../xev-iberia-space-maxima/README.md), and the maps and small tools those of chapter 7, in [`xev-iberia-drivers`](../xev-iberia-drivers/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 11.1 A trend from a neural ODE (`xev_neural_ode.md`) | `fit_neural_ode.py`, `draw_neural_ode.py`, `neural_ode.js`, `check_neural_ode.py` | `madrid-neural-ode` |
| 11.2 An energy-balance ODE drives the location (`xev_energy_balance.md`) | `fetch_forcing.py` (by hand), `fit_energy_balance.py`, `draw_energy_balance.py`, `energy_balance.js`, `check_energy_balance.py` | `iberia-heat-box` |
| 11.3 One latent ODE shared by many stations (`xev_shared_ode.md`) | `fit_shared_ode.py`, `draw_shared_ode.py`, `shared_ode.js`, `check_shared_ode.py` | `aemet-shared-ode` |

## What it says

**11.1 A trend from a neural ODE**

- **The network learns a line.** The location of Madrid's hottest day climbs by 0.53 °C (0.42 to 0.64) in ten years, and the evidence is −130.6 nats, against −130.1 for a line and −153.9 for a law that stands still.
- **What the network may look at hardly matters here**, but a slope that only knows the location can never turn round.
- **The prior does the work.** Two units or 32 give the same curve and the same evidence. The size of the slopes counts: a push of 0.3 or 3 instead of 1 costs 1.4 to 1.9 nats, and changes the range of 2075. Trained without a prior on the years until 2000, four networks of four call a later year impossible after 3,000 steps, and put 2025 at 28.8 to 34.0 °C.
- **On the 25 years after 1980, 1990 and 2000 the line is ahead** by 0.3, 0.8 and 1.0 nats.
- **On made-up records** the network loses little where nothing moves or a line does, wins where the warming begins half-way (0.6 °C against 1.6 for the level 25 years later), and fails where a swing of 50 years sits on the trend (1.6 °C, and its 90 % range holds the truth once in 100).

**11.2 An energy-balance ODE drives the location**

- **One box, heated by the measured forcing, explains Zaragoza's record a bit better than a line:** −152.3 nats with the delay that the globe suggests, and −153.4 for the line. Three numbers can be learned, the level, the size of the answer and its delay, and not the feedback or the heat capacity.
- **The delay is hardly known.** Zaragoza says 4 years or more, the globe since 1850 5 to 82 years, and both 6 years or more, with one hump near 10 years and one at the end of the prior.
- **The delay decides the future.** If the forcing stays where it is, the location still rises until 2075 by 0.2 °C with a delay of 3 years, 1.2 with 12, and 4.2 with 60.
- **In all of Iberia the box is ahead of the line in 64 % of the cells**, by 0.8 nats in the middle one. On the years after 2000 it is ahead in 43 %.
- **Made-up records of 76 years** give ranges like 2 to 75 years for a delay of 8. With 176 years it would be 3 to 20.

**11.3 One latent ODE shared by many stations**

- **Many stations don't add up for what they share.** A hot summer is hot everywhere: a push of 0.96 (0.84 to 1.11) °C a year on all stations. Without it the model says that the delay of the box is 29 years or more, with it 9 years or more.
- **On made-up stations** with a known delay of 12 years, the 90 % range holds it in 20 of 20 sets with the push and in 7 without.
- **For each station's own warming the gain is small:** the middle values go from 0.7 to 5.0 °C alone and from 1.5 to 4.8 together, and the ranges stay about as wide.
- **After 2000** the push is worth 126 nats for all stations at once, and nothing for one at a time. A line is ahead of the box by 35.

| File | What it is |
|---|---|
| `weigh.py` | A posterior without a chain: a million curves from the prior, each weighed by a record |
| `node.py` | The network, the ODE and its prior |
| `rivals.py` | A law that stands still, a line, and a Gaussian process round a line |
| `box.py` | The box, its forcing with three futures, and what the globe says about the delay |
| `stations.py` | The records of 41 stations, the curve they share, their loadings and the push of a hot year, with NUTS |
| `data/` | The radiative forcing of each year since 1750 (`data.dvc`) |
| `sheets.py`, `forced.js` | What the figures of the pages share |
| `fits/<page>.json`, `fits/<page>.npz` | Every number of a page, and its maps |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-drivers reports/xev-two-climates reports/xev-forced-heat
pixi run dvc repro reports/xev-forced-heat/dvc.yaml
cp reports/xev-forced-heat/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

The 41 stations of 11.3 are those of AEMET, from [`xev-two-climates`](../xev-two-climates/README.md). We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial. The forcing is from the Indicators of Global Climate Change 2025 (doi:10.5281/zenodo.21494229, CC BY 4.0), and the temperature of the globe is NOAAGlobalTemp 6.1 (Vose et al., 2021).
