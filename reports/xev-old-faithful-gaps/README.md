# The gaps of Old Faithful

The fits and figures of tutorial 15.5 of the extremes series in pyrox (`docs/xtreme/xev_renewal.md`): the renewal process. The record is every eruption of the geyser from 1 to 15 August 1985 (Azzalini and Bowman 1990): 298 gaps, with a mean of 72.3 minutes, the shortest 43 and the longest 108.

| Law of a gap | Numbers | Gain on hidden days, nats a gap | 90 % range, minutes | Hidden gaps inside |
|---|--:|--:|--:|--:|
| exponential, no memory | 1 | 0 | 213 | 100 % |
| log-normal | 2 | 1.19 | 49 | 91 % |
| gamma | 2 | 1.21 | 48 | 91 % |
| Weibull | 2 | 1.25 | 45 | 93 % |
| two groups | 5 | 1.40 | 42 | 90 % |
| **depends on the last eruption** | 4 | **1.99** | 22 | 92 % |

| Simulated records of a gamma law with shape 2 | 5 gaps | 20 gaps | 100 gaps |
|---|--:|--:|--:|
| error of the mean gap | 32 % | 15 % | 7 % |
| error of the shape | 45 % | 28 % | 13 % |
| clearly not exponential | 10 % | 67 % | 100 % |

What came out:

- **The gaps are far from exponential.** The counts of six hours spread 0.05 times as much as a Poisson law.
- **They aren't independent.** After an eruption shorter than 3 minutes the next one comes after 56 minutes on average, and after a longer one after 81. A short eruption was always followed by a long one. The correlation of a gap with the next one is −0.70, where independent gaps give −0.10 to 0.09.
- **The last law doesn't explain all of it:** its records have −0.41 (−0.50 to −0.32).
- **The last, open gap matters only in short records.** Without it the mean gap comes out 6 % shorter with five gaps (4 % below the truth in place of 3 % above), and 2 % with twenty. The typical errors are about the same with and without it.

| File | What it does |
|---|---|
| `fetch_data.py` | The table of the eruptions. By hand |
| `gaps.py` | The gaps, the six laws and their priors |
| `fit.py` | NUTS on the whole record and on five sets of hidden days at once, and what each law says about the next eruption. A minute |
| `judge.py` | How long a record has to be, with and without the open gap |
| `check.py` | pyrox-xtreme's `RenewalProcess` against the fits. By hand |
| `draw.py`, `geyser.js` | The five figures |

`RenewalProcess` has no gradient when the window ends exactly at the last event: NUTS then gets lost without an error. `check.py` ends the window a minute later.

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/xev-old-faithful-gaps/html/renewal.mjs ../pyrox/docs/xtreme/figures/
```
