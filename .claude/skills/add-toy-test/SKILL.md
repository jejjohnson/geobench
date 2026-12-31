---
name: add-toy-test
description: Add a toy test to the bench — one claim of the knowledge base, put to a tiny real dataset against one simple rival, in under a minute — from the test card to the scenario, the run, the report and the evidence that goes back to geoknowledge. Use when asked for a toy test or toy model, to check a method or a claim on small real data, to try a method before building a larger model on it, or to add a small real record to the bench.
---

# Add a toy test

The protocol (the limits, the test card, what a result decides) is `docs/toy/protocol.md`. Read it first: this recipe only says how to carry it out here. The mechanics of a scenario are the `add-scenario` recipe, and are not repeated below.

Stop and ask the person when the test cannot meet a limit, the data needs an account or costs money, or the claim is not in the knowledge base in any form. Do not ask about anything the card can settle.

## 1. Fill in the card

- Find the claim: `python -m geokb lookup <words>` in geoknowledge, then the strategy's `hides:` line. Check `docs/kb/results.md` for a result that already answers it.
- Look first in `docs/toy/candidates.md`, which has nine small datasets and tests for each, with their claims and rivals. A larger problem with its rating is in `docs/toy/complexity.md`, and full chains of steps are in `docs/toy/walkthrough_spain.md`, `walkthrough_methane.md` and `walkthrough_ocean.md`.
- Prefer a record that is already in `configs/records/`. A new one is real and under 50 MB: never a simulated system.
- Fill in the ten lines of the card, with the rating (Data and Engineering at 2 or less). The rival is a strategy of the knowledge base where one exists.
- Show the card to the person, then carry on. It is cheap to change until the scenario has run.

## 2. Put the question in geoknowledge, if it is not there

A scenario runs the plan the knowledge base chose for a sentence. If no sentence asks the card's question, add one in geoknowledge in its own pull request (its `decipher` and `fill-gap` recipes). After it is merged, move the pin here in a commit of its own ("Known traps" in `AGENTS.md`). Moving the pin reruns every scenario, so put the questions of several tests on one dataset in one pull request.

## 3. Pin the record

`configs/records/<id>.yaml`: each file's address, what to `keep`, and the `sha256` of what was kept, with the licence and the citation in the header comment. An archive that adds to its files needs an `until` date. Add the id to `record` in `dvc.yaml`. Look at the data before trusting it: missing values, quality flags, coordinates with a wrong sign, stations crowded in one corner.

## 4. Write the scenario before seeing a score

- `realism: real_truth`, the `record`, the way of holding out with several splits, and `expected` with the card's pass limits: `skill_above`, and `margin_spreads: 1.0`, the margin a win needs between the held-out parts.
- `variants`: the method as the baseline variant, and at least one with a broken assumption and `expect: fail`.
- Commit the file locally before the first run, so that the history shows what was predicted.
- Add the id with its record to `kb_scenario_records` in `dvc.yaml`, or to `kb_scenario_records_libraries` when the plan needs a package that only the `libraries` environment has (scikit-learn, statsmodels, NumPyro), and `kb_scenario_fields_libraries` when it also saves its maps.

`configs/scenarios/madrid_rain_tomorrow_v1.yaml` is the one to copy. `held_out_years.score_splits` turns the scores of each split into an outcome.

## 5. Run it and time it

```bash
/usr/bin/time -v pixi run python scripts/run_scenario.py <scenario>               # run time and peak memory
/usr/bin/time -v pixi run -e libraries python scripts/run_scenario.py <scenario>  # a plan from the libraries environment
```

- Where a variant does the opposite of its prediction, find out why. If the code was wrong, fix it. If the prediction was, keep it in `predicted:`, set `expect:` to what happened, and give the reason in a comment.
- Change what is arbitrary (the seed, where the periods or the grid start) and run again. If the verdict changes, repeat over that choice inside the scenario.
- Over a minute: fewer random starts, then less data. Say what was cut.

## 6. Test, write up, review

Follow steps 5 to 8 of `add-scenario`: tests with a known answer, `pixi run dvc repro`, the tables and the prose on the results page, and the page in the browser. Run the two reviewers of `.claude/agents/` once, then open the pull request.

## 7. Report

Use the template in the protocol, with the run time, the download and the peak memory every time.

## 8. Send the result back

Once the pull request is merged, open one in geoknowledge: copy the metrics of the new scenarios with `python -m geokb evidence --geobench <checkout of main>`, and point each strategy's `exercised_in` at its scenario. Do this also when the claim failed. If a claim should change, propose the wording and leave the decision to the person.

## Before calling it done

- [ ] The card's ten lines are answered in the scenario file.
- [ ] Data under 50 MB, run under a minute, both measured.
- [ ] The predictions were committed before the first score, and the wrong ones are still there.
- [ ] A variant that should fail does.
- [ ] Nothing was fitted on what was held out.
- [ ] The verdict survives another seed or another place to start.
- [ ] The report gives the run time, the download and the peak memory.
- [ ] The result is in geoknowledge, or the pull request that puts it there is open.
