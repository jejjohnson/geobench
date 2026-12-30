# The season of València's storms

The fits and figures of tutorial 15.2 of the extremes series in pyrox (`docs/xtreme/xev_seasonal_poisson.md`): the inhomogeneous Poisson process. A storm is a day with 30 mm or more; heavy days that follow each other are one storm. There are 226 of them in the 88 years from 1938 to 2025, and their rate follows the time of year: constant, one a month, or a sum of waves.

The rain is NOAA's daily record of `xev-valencia-wettest-day`, which stores it. 330 days are missing, but its monthly totals agree with AEMET's, so no storm is among them.

| Rate | Numbers | Gain on hidden years, nats |
|---|--:|--:|
| constant | 1 | 0 |
| one a month | 12 | 35.9 |
| 1, 2, **3**, 4, 5 waves | 3, 5, **7**, 9, 11 | 23.6, 37.4, **41.4**, 41.4, 39.8 |

| At least one storm in | 3 waves | One a month | Constant | Years that had one |
|---|--:|--:|--:|--:|
| October | 41 % (35 to 48) | 39 % (32 to 46) | 20 % | 30 of 88 |
| May | 15 % (11 to 20) | 17 % (12 to 24) | 20 % | 15 of 88 |
| July | 5 % (3 to 7) | 6 % (3 to 11) | 20 % | 5 of 88 |

What came out:

- **The rate is highest on 6 October** (30 September to 14 October), 14 times (8 to 25) that of the quietest days in July.
- **Within the season there is no memory.** The counts of the months spread 1.00 times as much as a Poisson law, and on the clock of the season the gaps are exponential (distance 3.7 points, 3.0 to 7.3 is usual; by the calendar 7.8).
- **On simulated records the waves have a sixth to a quarter less error than the months.** That is in part because the records are drawn from waves; the hidden years above are the fair test.
- **The two halves of the record are alike** within their ranges: 103 and 123 storms, with the peak on 5 and 8 October.

| File | What it does |
|---|---|
| `season.py` | The storms, the waves, the likelihood, and a fit by Newton's method |
| `fit.py` | Everything the page says about the record. Forty seconds |
| `judge.py` | The chances from the three rates, on simulated records of 22 and 88 years |
| `check.py` | pyrox-xtreme's own likelihood and sampler against the fit. By hand |
| `draw.py`, `storms.js` | The four figures |

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-valencia-rain-season/html/seasonal_poisson.mjs ../pyrox/docs/xtreme/figures/
```
