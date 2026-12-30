# Quakes that bring quakes

The fits and figures of chapter 16 of the extremes series in pyrox (`docs/xtreme/`): self-exciting events. Each page has its own scripts to fit and to draw, its drawing code and its checks, and all of them share the quakes, the likelihood and the way to make events.

| Page | Scripts | Bench in the browser |
|---|---|---|
| 16.1 Hawkes: events that trigger events (`xev_hawkes.md`) | `fit_hawkes.py`, `judge_hawkes.py`, `draw_hawkes.py`, `hawkes.js`, `check_hawkes.py` | `central-italy-hawkes` |

The data is a year of quakes in Central Italy, from 15 August 2016 on (Tan and others 2021, [Zenodo](https://zenodo.org/records/4736089), CC BY 4.0). An event is a quake of moment magnitude 3 or more: 1,038 of them. The second copies that the authors marked are left out. The program behind the catalogue still sometimes counts one quake twice, a few seconds apart, so of quakes less than 10 seconds apart only the first is kept. The models are fitted to the first 62 days and scored on the other 304.

What came out of 16.1:

- **One number says how much is triggered.** Each quake brings 0.75 others on average, so three out of four quakes were set off by another one.
- **On hidden days it's far better than a constant rate:** 2.29 nats a quake. A rate that repeats the last day gets 1.82.
- **It knows its odds for the next hour.** In the 50 hours it was surest of, it said 91 %, and a quake came in 90 %.
- **It doesn't see the large ones coming.** Just before the shock of 30 October, fitted to the whole year, it gave 3 % for any quake in the next hour.
- **Its made years are too calm.** The busiest day has 49 quakes (30 to 87), and the record had 280.
- **50 events are few:** the number of children is then off by 0.14, and with 1,000 by 0.03.

| File | What it is |
|---|---|
| `fetch_data.py` | The quakes from magnitude 2.5 on. By hand |
| `quakes.py` | The events, the likelihood for any kernel, its fit, and how to make events family by family |
| `figures.py`, `quakes.js` | What the figures of all pages share |
| `fits/<page>.json` | Every number of a page |
| `html/<page>/<page>.mjs` | Every figure of a page in one module: what the page loads. Beside it, one HTML file a figure |

```bash
pixi run dvc repro reports/xev-central-italy/dvc.yaml
cp reports/xev-central-italy/html/*/*.mjs ../pyrox/docs/xtreme/figures/   # pyrox holds a copy of each module
```
