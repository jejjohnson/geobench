# Will there be a cloud on the picture, and a score that is always below the true one

The data, fits and figures of tutorial 11.5 of the GP series in pyrox (`docs/gp/gp_vi.md`): variational inference (VI) for a likelihood that isn't Gaussian. Sentinel-2 passes over each place in Costa Rica every five days, and often there is only a cloud. The looks are the real passes with their real outlines, and the cloud mask of GOES-16 says what the sky was like at that minute (2 km pixels). GOES also knows the days in between, so it judges the maps. Over 248 images its cloud cover and the one that Sentinel-2 reports itself have a correlation of 0.96.

| January 2024, 599 looks at 108 places | f off by | At worst | Error bar of one look | Error bar of the sum | log p(y) |
|---|--:|--:|--:|--:|--:|
| Exact | | | | | −243.50 |
| VI | 0.03 | 0.10 | 0.97 | 0.91 | −245.34 |
| EP | 0.02 | 0.06 | 0.99 | 0.94 | −244.11 |
| Laplace | 0.70 | 1.80 | 0.96 | 0.95 | −246.79 |
| VI without correlations | 0.63 | 1.62 | 0.30 | 0.10 | −565.63 |

The error bars are relative to the exact ones, and everything is at the settings with the highest bound.

What came out:

- **The sky was open on 69 % of the January mornings** (60 to 78 %). VI, EP and exact draws agree, Laplace says 68 %. GOES saw 67 % in January and 64 % from January to March.
- **Natural steps:** 7 of them with a step size of 0.7 come within 0.1 nats of the top. Adam needs 228 in round coordinates, and on a mean and a Cholesky factor it isn't there after 2,000.
- **The length of a step:** in 88 maps of a single morning, full steps never settle in 18. With 0.7 the bound never falls. With fields five times larger it is too long in 50 of 88.
- **The bound can't run away.** In none of the 88 mornings it is above the exact score. Laplace's evidence is 22 to 39 nats too high in 9 of them, and its share of the country is then up to 28 points off.
- **What the bound costs:** its gap grows with the size of the field, from 0.5 to 12 nats, so it chooses sizes 10 to 13 % below EP's. On 14 mornings EP takes a size above 10, where the exact score is really a bit higher.
- **All other mornings:** VI, EP and Laplace are equally good (−0.620, −0.620 and −0.613 nats per pixel). The five nearest places have −0.636 and one chance for the whole country −0.670. Without the weather in the model the interval for the country misses the truth in all three months.
- **For the share of the country on one morning, counting the clear places is as good as a map** (2.6 against 2.4 points).

| File | What it is |
|---|---|
| `data/` | The clear and cloudy pixels of January to March 2024, the passes and the coast, from `fetch_data.py`, which names the sources |
| `fits/days.json` | 88 mornings: settings by each of the three scores, the exact score there, the clear share, and how each step size settles |
| `fits/month.json`, `month.npz` | January: the three fits against exact draws, both ways up, the scores along two settings, the map, the test on all other mornings, and the forecast for February and March |
| `fits/cost.json` | Seconds and rounds for 250 to 1,878 looks |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/vi.mjs` | Every figure in one module: what the tutorial's page loads |
| `vi.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The looks, the prior, the bound, the natural steps and the search for the settings. EP, Laplace and the exact sampler are from [`gp-smoke-day/`](../gp-smoke-day/) |
| `check.py` | The bound against draws and integrals, its slopes, power EP with a tiny power, and Adam |
| `needs.txt` | The environment of the fits, which DVC builds with `uvx` |

```bash
pixi run data-pull --recursive reports/gp-clear-sky
pixi run dvc repro reports/gp-clear-sky/dvc.yaml      # the fits (about 45 minutes on four cores) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-clear-sky/html/vi.mjs ../pyrox/docs/gp/figures/
```
