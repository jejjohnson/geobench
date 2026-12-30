# Four new methods on small records

Do the newest methods of the [knowledge base](https://github.com/jejjohnson/geoknowledge) and of [systemax](https://github.com/jejjohnson/systemax) hold on real data? This report puts four of them to small public records, each against a simple rival. What each comparison should show was committed before the first score (`verdicts` in `configs/reports/new-methods-small-records.yaml`), and no verdict was changed after it.

The plots are on the pages of the four benches in the browser of the docs: [the carbon dioxide pressure off Bermuda](https://jejjohnson.github.io/geobench/apps/browser/#b-bermuda-carbon-pressure), [the growth of plankton off Bermuda](https://jejjohnson.github.io/geobench/apps/browser/#b-bermuda-plankton-growth), [how far a stock market moves on the next day](https://jejjohnson.github.io/geobench/apps/browser/#b-markets-next-day) and [the warming of the next ten years](https://jejjohnson.github.io/geobench/apps/browser/#b-planet-ten-years-ahead).

| Method | Record | What it has to answer |
|---|---|---|
| `carbonate_system_from_alkalinity` | 47 cruises to the station off Bermuda (BATS) | the pressure of carbon dioxide that an instrument read |
| `depth_integrated_production` (the VGPM) | 406 profiles at the same station | the carbon that plankton fixed in a day |
| `Roughness` of systemax | four stock markets, 1991 to 1998 | the size of the next day's move |
| One store of heat, as in the knowledge base's climate | the planet's temperature and forcing since 1850 | the next ten years |

| Comparison | Error | Rival's error | Expected | Came out |
|---|--:|--:|---|---|
| Carbon: chemistry against a line through temperature and time | 10.0 µatm | 13.4 µatm | win | win |
| Carbon: the whole alkalinity read as the carbonate's | 144 µatm | 13.4 µatm | no win | no win |
| Plankton: the model against the usual month | 0.79 | 0.46 | no win | no win |
| Plankton: the model times one fitted factor | 0.67 | 0.46 | no win | no win |
| Plankton: one rate for all temperatures as the rival | 0.67 | 0.58 | no win | no win |
| Plankton: the chlorophyll of half a year away | 0.72 | 0.46 | no win | no win |
| Markets: roughness against "as rough as usual" | 0.664 % | 0.688 % | win | win, narrowly |
| Markets: the mean move of the last month as the rival | 0.664 % | 0.665 % | no win | no win |
| Markets: yesterday alone | 0.913 % | 0.688 % | no win | no win |
| Warming: one store of heat against "it stays" | 0.13 °C | 0.21 °C | win | **no win** |
| Warming: a line through the last 30 years as the rival | 0.13 °C | 0.14 °C | no win | no win |
| Warming: a planet that never cools, against the line | 0.14 °C | 0.14 °C | no win | no win |

The plankton errors are of the natural logarithm of the growth. A win is a lower error whose gain is larger than it varies between the held-out parts (`geobench.scores.rules.beyond_spread`).

What came out:

- **The carbonate chemistry holds.** It is better than the line in all five periods, with no number fitted to a pressure. Without borate and the water's own ions it is off by two fifths, as the knowledge base says.
- **The plankton model does not hold off Bermuda.** It is too low by about a third, and its rate, which falls above 20 °C, makes it worse there and not better.
- **The roughness wins by little.** The win also holds when the numbers are fitted to the first 900, 1,100 or 1,200 days in place of 1,000, but not with 800, where the gain is 0.04 ± 0.05. The mean of the last month is as good, with nothing to fit.
- **One store of heat misses its margin, which we did not expect.** Its error is a third lower than that of "it stays", but the gain varies more between the decades (0.58) than it amounts to (0.29). Ten years also cannot tell a planet that cools from one that never does.
- **One claim was not seen.** The knowledge base says that one store of heat understates the warming of the last decades. After 1995 it is 0.03 °C too warm on average, less than one year differs from the next (0.09 °C on average). The model starts from the climate assessment of 2021, which knew those decades, so this is no test of what could have been said in 1995.

After the first score, these things changed, and no verdict of the table did:

- the forcing is counted from the mean of 1850 to 1900, as the temperature is, and no longer from 1750, which had left the planet out of balance at the start;
- the fit of the roughness keeps the best of five starts, since its likelihood has more than one valley. The start is chosen by the days of the fit alone. With the first start alone the gain is 0.04 ± 0.03, a win too;
- the chlorophyll of the wrong season is now that of half a year later or earlier. It was only later, and the last profiles have none, so they got a wrong season that was not wrong. The error went from 0.70 to 0.72;
- the errors of the spring bloom are reported on their own.

Two new pieces have no test here. For the gas that crosses the surface with the wind we found no small record of a measured flux, and the `Account` of systemax is bookkeeping that makes no claim about the world.

| File | What it is |
|---|---|
| `fetch_data.py` | The stage `fetch_data`: downloads 11 MB, checks each file against its sum, and keeps 2 MB |
| `carbon.py`, `plankton.py`, `savings.py`, `warming.py` | A stage for each method |
| `pyproject.toml`, `uv.lock` | The environment, with systemax at one commit |
| `../../results/metrics/browser/<bench>.json` | Every score |

The four tests take less than a minute together on one core. The records are of the Bermuda Atlantic Time-series Study (Simons CMAP, CC BY 4.0), NOAA's archive of ocean carbon data, R's `EuStockMarkets`, and the Indicators of Global Climate Change 2025 (CC BY 4.0). The market test is research on a method and no advice.
