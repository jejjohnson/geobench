# The NAO and the lows of the North Atlantic

The fits and figures of tutorial 15.3 of the extremes series in pyrox (`docs/xtreme/xev_covariate_poisson.md`): a Poisson rate with covariates. We count the lows whose centre comes within 400 km of a place, in the 296 months from December to March of 1950/51 to 2023/24, and let the logarithm of their rate depend on the month of the year and on the NAO.

The tracks are those of Li (2026), found in ERA5 (CC BY 4.0). `fetch_data.py` cuts the ocean out of the 195 MB archive, and adds NOAA's monthly NAO and East Atlantic pattern.

| | Iceland | Ireland | Portugal |
|---|--:|--:|--:|
| lows | 1,988 | 971 | 358 |
| one more unit of the NAO | +27 % (+23 to +32) | 0 % (−5 to +5) | −35 % (−40 to −30) |
| gain on hidden winters, nats | 63.5 | −2.2 | 43.0 |
| the same with the NAO of the month before | 11.6 | −3.3 | 18.4 |
| the same with the East Atlantic pattern as well | 67.7 | 16.9 | 42.3 |
| variance over mean, without the NAO | 1.45 | 1.37 | 1.34 |
| variance over mean, with it | 1.08 | 1.38 | 1.03 |

What came out:

- **The NAO moves lows and doesn't make them.** All 23,204 lows of the box together change by 0 % (−1 to +1) for one unit.
- **Two bands.** On a grid of 178 places the effect goes from +31 % between Iceland and Norway to −39 % near the Azores, with a hinge over Ireland.
- **The extra spread is gone where the NAO matters**, and stays where it doesn't. Near Ireland the East Atlantic pattern takes a part of it.
- **The NAO of the same month explains, it doesn't forecast.** It is made from the pressure of the month, lows included.
- **With a cause that the model doesn't know, a 90 % range holds the truth in 78 to 84 % of the simulated records**, and more winters don't repair it.

| File | What it does |
|---|---|
| `fetch_data.py` | Gets the lows and the two indices, by hand |
| `lows.py` | The lows that pass a place, the design matrix, the likelihood, and a fit by Newton's method |
| `fit.py` | Everything the page says about the record. Half a minute |
| `judge.py` | How many winters it takes, on simulated records with and without a hidden cause |
| `check.py` | pyrox-xtreme's process, with the time of each low, against the fit of the counts. By hand |
| `draw.py`, `lows.js` | The four figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-nao-storm-counts/html/covariate_poisson.mjs ../pyrox/docs/xtreme/figures/
```

Contains modified Copernicus Climate Change Service information (1950 to 2024).
