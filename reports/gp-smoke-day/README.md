# How far one could see, and one report at a time

The data, fits and figures of tutorial 11.4 of the GP series in pyrox (`docs/gp/gp_ep.md`): expectation propagation (EP). From 5 to 9 June 2023 the smoke of fires in Québec crossed the north-east of the USA. 352 airports report the visibility, but the sensor stops at 10 miles, so many reports only say "10 miles or more". The question is where one could not see 3 miles on 7 June, 2 pm in New York, and how far EP and Laplace are from the exact answer. A second, harder record keeps only the yes or no to "can one see 3 miles?".

| 7 June, 348 stations | f off by | At worst | log p(y) | km² with less than 3 miles |
|---|--:|--:|--:|--:|
| Full reports, exact | | | −538.23 | 158,000 (137,000 to 184,000) |
| Full reports, EP | 0.002 | 0.014 | −538.36 | 158,000 (136,000 to 185,000) |
| Full reports, Laplace | 0.086 | 0.30 | −538.94 | 158,000 (136,000 to 185,000) |
| Yes or no, exact | | | −66.04 | 147,000 (130,000 to 166,000) |
| Yes or no, EP | 0.13 | 0.27 | −66.82 | 148,000 (129,000 to 184,000) |
| Yes or no, Laplace | 0.99 | 1.64 | −65.19 | 191,000 (135,000 to 386,000) |

f is the logarithm of the visibility, so 1.64 is a factor of five.

What came out:

- **Laplace is too low where a report has an open end**, because the likelihood is flat behind the limit. With full reports this doesn't matter for the 3 miles, with yes or no it does.
- **Laplace's evidence runs away** in 3 of 40 moments with full reports and in 10 of 25 with yes or no, to a tiny reach or a tiny noise. There it claims −16 where the exact value is −161.
- **Settling:** all sites together with full steps never settle in 3 of the 25 yes-or-no moments. Steps of 0.7 or less, or one site after the other, always do.
- **Negative precisions:** on 372 ship temperatures with Student-t noise, EP with a floor on the precision and the information left as it is, as in pyrox before its PR 755, is up to 1.2 °C off. It is 1.9 °C if the site loses its reading, and at most 0.02 °C if the information is computed from the floored precision, as in pyrox now, or without a floor.
- **The seven surveys of tutorial 11.3 where EP gave no number** have nothing to do with negative precisions. A count of 100 to 751 birds fits between two of the 40 nodes that stand on the cavity. With a fine grid all seven settle.
- **Hidden squares of 150 km:** EP −1.373 nats per report, Laplace −1.386, "10 miles or more" taken for 10 miles −1.684, open reports left out −1.967. For the chance of less than 3 miles the ten nearest stations are as good as the GP (Brier score 0.044). With only yes or no, Laplace has 0.113 and EP 0.059.

| File | What it is |
|---|---|
| `data/` | The reports, the coast and the places on land, from `fetch_data.py`, which names the sources |
| `fits/hours.json`, `told.npz` | 40 moments: settings by EP and by Laplace, rounds of each rule, both Gaussians against exact draws; and what each station reported |
| `fits/maps.json`, `maps.npz` | The main moment: exact draws, the evidence along three settings, the map and the area |
| `fits/others.json`, `others.npz` | The ships with three ways to keep a precision at the floor and with negative precisions, and the seven seabird surveys. Uses the data and fits of [`gp-winter-birds/`](../gp-winter-birds/) |
| `fits/hidden.json` | Hidden squares at 20 moments with refitted settings, and sensors that stop at 5 miles |
| `fits/cost.json` | Seconds and rounds for 250 to 2,000 stations |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/ep.mjs` | Every figure in one module: what the tutorial's page loads |
| `ep.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The reports as intervals, the prior, EP in both orders, Laplace, both evidences, and the exact sampler |
| `check.py` | All of these against integrals on a grid, automatic derivatives, dense algebra and scipy |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx` |

```bash
pixi run data-pull --recursive reports/gp-smoke-day reports/gp-winter-birds
pixi run dvc repro reports/gp-smoke-day/dvc.yaml      # the fits (about 50 minutes on four cores, 5 GB) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-smoke-day/html/ep.mjs ../pyrox/docs/gp/figures/
```
