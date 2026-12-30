# Heat that is driven

The fits and figures of chapter 11 of the extremes series in pyrox (`docs/xtreme/`): a GEV whose location solves an ODE. Each page has its own script to fit, script to draw, drawing code and checks. The hottest days are those of tutorial 2.2, in [`xev-iberia-space-maxima`](../xev-iberia-space-maxima/README.md), and the maps and small tools those of chapter 7, in [`xev-iberia-drivers`](../xev-iberia-drivers/README.md).

| Page | Scripts | Bench in the browser |
|---|---|---|
| 11.1 A trend from a neural ODE (`xev_neural_ode.md`) | `fit_neural_ode.py`, `draw_neural_ode.py`, `neural_ode.js`, `check_neural_ode.py` | `madrid-neural-ode` |

## What it says

**11.1 A trend from a neural ODE**

- **The network learns a line.** The location of Madrid's hottest day climbs by 0.53 °C (0.42 to 0.64) in ten years, and the evidence is −130.6 nats, against −130.1 for a line and −153.9 for a law that stands still.
- **What the network may look at hardly matters here**, but a slope that only knows the location can never turn round.
- **The prior does the work.** Two units or 32 give the same curve and the same evidence. The size of the slopes counts: a push of 0.3 or 3 instead of 1 costs 1.4 to 1.9 nats, and changes the range of 2075. Trained without a prior on the years until 2000, four networks of four call a later year impossible after 3,000 steps, and put 2025 at 28.8 to 34.0 °C.
- **On the 25 years after 1980, 1990 and 2000 the line is ahead** by 0.3, 0.8 and 1.0 nats.
- **On made-up records** the network loses little where nothing moves or a line does, wins where the warming begins half-way (0.6 °C against 1.6 for the level 25 years later), and fails where a swing of 50 years sits on the trend (1.6 °C, and its 90 % range holds the truth once in 100).

| File | What it is |
|---|---|
| `weigh.py` | A posterior without a chain: a million curves from the prior, each weighed by a record |
| `node.py` | The network, the ODE and its prior |
| `rivals.py` | A law that stands still, a line, and a Gaussian process round a line |
| `sheets.py`, `forced.js` | What the figures of the pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run data-pull --recursive reports/xev-iberia-space-maxima reports/xev-iberia-drivers reports/xev-forced-heat
pixi run dvc repro reports/xev-forced-heat/dvc.yaml
cp reports/xev-forced-heat/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```

We acknowledge the E-OBS dataset and the data providers in the ECA&D project (https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
