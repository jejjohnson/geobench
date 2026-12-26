# A tide, one reading at a time

The data, fits and figures of tutorial 6.1 of the GP series in pyrox (`docs/gp/gp_stream.md`): a Kalman filter listens to deep-ocean pressure recorders of NOAA's DART network, one reading every 15 seconds, from 1 to 20 March 2011. It keeps the tide as a note of 30 numbers, and rings when the readings leave it. The settings are fitted on ten quiet days at one recorder, 46411, and tested on 19 (it is one of them). The two settings of the wave are fitted on the 12 hours after the alarm of 11 March at the same recorder.

A method that rings already in the hour before the shaking or the wave has not found it. This is why the tide table finds so few.

| Recorders that ring, out of 19 | Tide table | NOAA's cubic rule | Filter |
|---|--:|--:|--:|
| For the shaking of 11 March, magnitude 9.1 | 6 | 13 | 0 |
| For the tsunami of 11 March | 8 | 19 | 19, 9 minutes before the cubic rule in the median |
| For the tsunami of 9 March, magnitude 7.3 (5 to 7 mm) | 1 | 0 | 6 |
| For nothing, all recorders together | 103 times in 100 days | 0 in 175 days | 3 times in 175 days, two of them a jump of the sensor |
| Error of the first crest, median | 1.5 cm | 7.7 cm | 0.4 cm |

| Typical error of a forecast on quiet days, median | Tide table | NOAA's cubic rule | Filter |
|---|--:|--:|--:|
| 10 minutes | 2.2 cm | 0.34 cm | 0.15 cm |
| 1 hour | 2.2 cm | 3.1 cm | 0.58 cm |
| 6 hours | 2.2 cm | 256 cm | 3.3 cm |

After an alarm, `explain.py` asks what it was. A bank of 64 filters (gaussx's `filter_bank_step`) starts from the note of ten minutes before, and 30 minutes after the alarm it names one of four explanations, if it is 99 % sure.

| Alarm of the filter | A wave | A jump of the sensor | Not sure |
|---|--:|--:|--:|
| Tsunami of 11 March | 19 | 0 | 0 |
| Tsunami of 9 March (5 to 7 mm) | 1 | 4 | 1 |
| The sensor jumps | 0 | 2 | 0 |
| Unknown | 0 | 0 | 1 |
| 152 added jumps of 1 to 8 cm that take one minute | 6 | 146 | 0 |

A jump may take 8 readings at most. In the first version it could take as long as it wanted, and three waves of 11 March were called jumps; the added jumps were drawn after this change. A jump of 8 cm that takes three minutes is always called a wave (38 of 38).

Two parts of the model decide the result. Ripples of half a minute (0.08 cm) are worth 13,000 nats: without them the surprises of the filter are correlated (0.57) and it rings for nothing 7 times. And after an alarm the tsunami needs two numbers of its own in the state. If the filter goes on without them, the wave ends up in the tide, and if it stops listening, the tide is lost after a few hours. For six hours ahead the tide table is better than the filter.

| File | What it is |
|---|---|
| `data/dart.npz` | 19 recorders with a reading every 15 s: metres of water in tenths of a millimetre, NOAA's height without the tide, and the positions. 46407 is left out, since 36,000 of its quiet readings are zero |
| `fits/settings.csv` | The settings with and without ripples, and the two of the wave, with the error bar of their logarithm and the score |
| `fits/static.csv` | The correlation of a surprise with the next ones, for both models |
| `fits/settle.csv` | The error bar of a forecast against the time since the recorder was switched on |
| `fits/quiet.csv` | The error of each method on 6 to 10 March, by recorder and lead time |
| `fits/rings.csv` | Every alarm of every method, and its cause |
| `fits/crests.csv`, `hours.csv` | The first crest, and the distance from NOAA's version for 12 hours |
| `fits/named.csv` | What each alarm of the filter was, with the chance of each explanation after 30 minutes |
| `fits/jumps.csv` | The same for jumps added to quiet readings, and the error one hour ahead after them |
| `fits/figure.npz`, `named.npz` | What the figures show |
| `fits/timing.csv` | Seconds for one reading and for 19 days, on the machine that ran it |
| `html/<figure>.html` | One figure a file, that needs no network |
| `html/stream.mjs` | Every figure in one module: what the tutorial's page loads |
| `stream.js` | The drawing code, without the numbers. The small tools and the styles are from [`gp-four-forms/`](../gp-four-forms/) and [`gp-many-functions/`](../gp-many-functions/) |
| `model.py` | The sea as a state, the filter, the way back and the alarm |
| `explain.py` | The bank of filters that names an alarm |
| `needs.txt` | The environment of `explain.py`, apart from the default one: gaussx and JAX |
| `fetch_data.py` | How `data/` was made: NOAA's NCEI, without an account |

```bash
pixi run data-pull --recursive reports/gp-tide-stream
pixi run dvc repro reports/gp-tide-stream/dvc.yaml      # the fits (four minutes on four cores, and ten for `explain`) and every figure
```

pyrox holds a copy of the module. After a change here, copy it over:

```bash
cp reports/gp-tide-stream/html/stream.mjs ../pyrox/docs/gp/figures/
```
