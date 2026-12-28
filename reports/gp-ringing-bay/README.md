# The swings of Monterey Bay after three tsunamis, and many starts

The data, fits and figures of tutorial 13.4 of the GP series in pyrox (`docs/gp/gp_tops.md`): what to do when the evidence of the settings has many tops. The readings are the sea level in Monterey harbour (NOAA station 9413450, every six minutes) after the tsunamis from Chile (2010), Japan (2011) and Tonga (2022). In 15 windows of twelve hours we fit three swings with unknown periods from 48 starts each, and forecast the next three hours.

| 450 hidden readings | Typical error | Inside, should be 95 % | Nats for a reading |
|---|--:|--:|--:|
| Only the tide | 12.6 cm | | |
| One start, on average | | | −3.65 |
| All 48 the same | 10.3 cm | 99 % | −3.64 |
| Tops by weight | 10.4 cm | 98 % | −3.60 |
| Best top | 10.6 cm | 98 % | −3.59 |

The two averages are scored as one Gaussian with the mean and the variance of the mixture. For the tops by weight, the score of the mixture itself differs by less than 0.001 nats.

What came out:

- **One start finds the best top with a chance of 25 %**, eight starts with 72 %, 32 with 93 %.
- **The most popular end isn't the best one in 9 of 15 windows.** In eight of these it is 3 to 13 nats worse, and three times it has three swings of the same period.
- **The best top of the first window has the periods 27.3, 35.2 and 57.0 minutes.** [Breaker and others (2011)](https://doaj.org/article/298f955a98744303a2c64180c03930a4) found 26 to 27, 34 to 35 and 52 to 57 (and 21 to 22) for the same tsunami with other methods.
- **NUTS doesn't jump between the tops**: four chains stay on three of them, with an R-hat of 4.5.
- **For the forecast it hardly matters which top one takes.**

| File | What it is |
|---|---|
| `data/` | The three tsunamis, from `fetch_data.py`, which names the source |
| `fits/<tsunami>.json`, `.npz` | The tops of every window, how many starts end there, their weights, and the forecasts |
| `fits/one.json`, `one.npz` | The first window: the map over two periods, and NUTS |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/tops.mjs` | Every figure in one module: what the tutorial's page loads |
| `starts.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/), [`gp-many-functions/`](../gp-many-functions/), [`gp-two-coasts/`](../gp-two-coasts/), [`gp-ozone-hole/`](../gp-ozone-hole/) and [`gp-red-tide/`](../gp-red-tide/) |
| `model.py` | The windows, the prior and the kernel |
| `check.py` | The scores against dense algebra, the starts against the map, and NUTS against the tops |

```bash
pixi run data-pull --recursive reports/gp-ringing-bay
pixi run dvc repro reports/gp-ringing-bay/dvc.yaml      # the fits (about 13 minutes) and every figure
```

The fits use the environment of [`gp-ships-and-drifters/`](../gp-ships-and-drifters/). pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-ringing-bay/html/tops.mjs ../pyrox/docs/gp/figures/
```
