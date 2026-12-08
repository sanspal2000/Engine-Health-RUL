Uses simulated turbofan data. Not for real maintenance decisions.

**[▶ Try the live app](https://engine-health-rul.streamlit.app/)**: pick a NASA test engine, see its remaining-life estimate, and raise the attack slider to watch the defences react. *(Free hosting: if it is asleep, click to wake it; it takes about a minute.)*

# Engine Health: Remaining Useful Life Predictor

Predicts how many cycles a turbofan engine has left before failure, from its sensor readings, and checks the result against engine physics.

**Status:** complete (Dec 2026): 6 notebooks, 9 iterations, live web app. Data: NASA C-MAPSS (FD001–FD004) and N-CMAPSS (DS02), all **SIMULATED**.

## Results

Split by engine (80/20 validation, official 100-engine test set), mean ± std over 5 seeds.

| Model | Val RMSE (cycles) | Test RMSE (cycles) |
|---|---|---|
| Baseline 1: average remaining life | 41.72 ± 0.17 | 43.09 ± 0.11 |
| Baseline 2: one sensor trend | 25.18 ± 1.68 | 24.33 ± 1.22 |
| Random Forest | 19.29 ± 2.85 | 20.86 ± 0.45 |

- The Random Forest beat the best single-sensor baseline on the test set in **5 of 5 seeds**, by 3.5 cycles RMSE on average.

![Test predictions](results/test_predictions.png)

## How this project evolved

Each result raised the next question. Predictions were committed to Git **before** each run, so the commit history shows what I expected before I saw the data.

![Iteration log](docs/iteration_log.svg)

| # | Question | Found | Prediction |
|---|---|---|---|
| 1 | Does a Random Forest beat simple baselines on FD001? | Yes, 20.6 vs 23.0 cycles, but a modest margin on one seed | – |
| 2 | Is the margin real? | Yes: 5 of 5 seeds (20.9 ± 0.5 vs 24.3 ± 1.2); the first run understated it | – |
| 3 | Do sensor trends match HPC-wear physics? | 3 of 5 matched; static Ps30 rose while total P30 fell, i.e. slower exit flow | 3 of 5 held |
| 4 | Does the method hold on harder subsets? | Yes, 20 of 20 runs; flight conditions cost ~8 cycles, a second fault mode ~1 | Held |
| 5 | Does a severity-weighted life-used feature help? | Cycle count helps ~1 cycle; weighting adds nothing, because every engine flies the same condition mix | Failed |
| 6 | Why is test error above validation error in FD002/FD004? | The label cap at 125: 22–27% of their test engines have more life left | Held |
| 7 | Is engine life counted in flights or hours (N-CMAPSS)? | Flights: engines last ~74 flights whatever the flight length; a counting rule nearly matches the forest | Held (row 2); row 1 failed |
| 8 | Is the model safe, reliable, robust and hard to fool? | Late in the last 100 cycles; noise barely matters, a failed key sensor does; a 0.5-std attack doubles late predictions and a range check misses most | 2 of 5 held |
| 9 | Can it be deployed safely? | Consistency check catches 94% of attacks (range check 24%); the fixed margin cuts late predictions 29% → 5% but makes 55% too early; the life-stage margin was rejected | 2 of 4 held |

## Engineering check

Before analysing the sensor trends, I wrote down physics predictions for how 5 sensors should move as the high-pressure compressor (HPC) wears. These were committed before the run. **3 of 5 matched** (T30, T50, Nc). The two misses share one cause: static pressure Ps30 at the HPC exit rises while total pressure P30 falls, which points to slower exit flow. Phi = fuel / Ps30 falls because Ps30 is its denominator. Full table in the notebook.

![Sensor trends vs remaining life](results/sensor_correlation.png)

## All four subsets

The same method on FD001–FD004 (notebook 02). One step is new: in FD002 and FD004 the engines fly in 6 flight conditions, which move sensor readings far more than wear does. K-Means groups each cycle by its operating settings, and each sensor is then z-scored within its own condition.

![Notebook 02 flowchart](docs/notebook02_flowchart.svg)

![Before and after condition correction](results/fd002_before_after.png)

| Subset | Flight conditions | Fault modes | Best baseline | Random Forest |
|---|---|---|---|---|
| FD001 | 1 | 1 | 24.33 ± 1.22 | **20.88 ± 0.45** |
| FD002 | 6 | 1 | 33.24 ± 0.04 | **28.69 ± 0.19** |
| FD003 | 1 | 2 | 25.11 ± 0.29 | **21.65 ± 0.84** |
| FD004 | 6 | 2 | 36.17 ± 0.08 | **29.88 ± 0.14** |

*Test RMSE in cycles, mean ± std over 5 seeds. SIMULATED.*

Before running, I predicted that flight conditions would hurt accuracy more than a second fault mode. They did, by about 8 cycles vs 1. The Random Forest beat the best baseline in all 20 runs.

![All subsets](results/all_subsets_rmse.png)

**Why test error is higher in FD002/FD004:** the model was trained on remaining life capped at 125, so engines with more life left are under-predicted, and FD002/FD004 have the most of them (22% and 27% of test engines).

![Gap check](results/fd002_gap_check.png)

## Life used: a Miner's-rule feature

Sensors show the *symptoms* of wear; a maintenance logbook shows the *exposure*. Notebook 03 adds two logbook-style features: a plain cycle count (B), and a severity-weighted count (C) in which each flight condition counts by its mean turbine exit temperature, like Miner's rule with harsh cycles counting more. From tractor implement testing I expected severe cycles to dominate wear.

![Notebook 03 flowchart](docs/notebook03_flowchart.svg)

| Subset | A: sensors only | B: + cycles so far | C: + weighted life used |
|---|---|---|---|
| FD001 | **20.88 ± 0.45** | 21.65 ± 0.72 | 21.65 ± 0.72 |
| FD002 | 28.69 ± 0.19 | **27.76 ± 0.49** | 27.77 ± 0.54 |
| FD003 | 21.65 ± 0.84 | **20.62 ± 0.60** | 20.62 ± 0.60 |
| FD004 | 29.88 ± 0.14 | **28.80 ± 0.30** | 28.82 ± 0.28 |

*Random Forest test RMSE in cycles, mean ± std over 5 seeds. SIMULATED.*

- **The cycle count helped** in FD002, FD003 and FD004 (about 1 cycle, every seed), but not in FD001.
- **Severity weighting did not help,** contrary to my prediction. Every engine flies almost the same mix of conditions: weighted ÷ plain count is 1.128–1.165 across all 260 FD002 engines. So the weighted count is a fixed multiple of the plain count and carries no new information.

![Condition mix per engine](results/fd002_condition_mix.png)

**Engineering takeaway:** severity weighting only helps when machines do *different* work, such as one fleet on harsh duty and another on mild duty. C-MAPSS does not simulate that, so the idea is untested here rather than disproved.

## Flights or hours? (NASA N-CMAPSS)

Notebook 03's severity weighting could not be tested on C-MAPSS, because every engine flew the same mix. N-CMAPSS feeds real recorded flight profiles into the engine model, and its engines fly short, medium or long flights. Notebook 04 asks whether engine life is better counted in flights or in hours flown.

![Notebook 04 flowchart](docs/notebook04_flowchart.svg)

![Flights vs hours to failure](results/ncmapss_flights_vs_hours.png)

**Life is counted in flights.** Engines lasted 59–89 flights whatever the flight length, while hours to failure ranged from 44 to 287. Each take-off and landing uses up a roughly fixed share of life, as in low-cycle fatigue.

| Model | Test RMSE (flights) |
|---|---|
| Average remaining life | 20.38 |
| Average life − flights flown (counting rule) | 9.36 |
| Random Forest, sensors only | 20.13 ± 0.67 |
| Random Forest + flights so far | **8.60 ± 0.08** |
| Random Forest + hours so far | 26.58 ± 0.26 |

*3 test engines, SIMULATED. The forest with a flight count comes within 0.8 flights of a pure counting rule, which is not a meaningful difference on 3 engines. All 6 training engines flew long flights, so the hours model never saw a short-flight engine.*

![Test engines](results/ncmapss_engines.png)

## Is it safe, reliable, robust and hard to fool?

RMSE treats early and late warnings alike; in maintenance, a late warning means an engine flies past its service point. Notebook 05 scores the model with established prognostic metrics and stress tests.

![Notebook 05 flowchart](docs/notebook05_flowchart.svg)

| Question | Metric | Result (Random Forest, 4 subsets) |
|---|---|---|
| Safety | % of engines > 10 cycles late | 22–34% (one-sensor baseline: 40–46%) |
| Safety | Bias in the last 100 cycles of life | Late by +3 to +13 cycles |
| Reliability | α-λ: within ±20% at 50% / 90% of life | 44–55% / 33–41% |
| Reliability | Prognostic horizon | ~58–70 cycles before failure |
| Robustness | RMSE change, sensor noise 0.5 std | −1% to +5% |
| Robustness | RMSE change, top sensor failed | +6% to +35% |
| Security | Late engines under a 0.5-std attack | 56–66% |
| Security | Attacks caught by a range check | 15–25% |

![Robustness and security](results/robustness_security.png)

![Error by life stage](results/error_by_life_stage.png)

Mapped (not certified) to the NIST AI RMF and MITRE ATLAS: see Phase 8 of notebook 05.

## Deployed: a live web app with defences

**[engine-health-rul.streamlit.app](https://engine-health-rul.streamlit.app/)**: notebook 06 trains the model the app uses (FD001) and calibrates its defences against what notebook 05 found.

![Notebook 06 flowchart](docs/notebook06_flowchart.svg)

| Defence | Result on the 100 FD001 test engines |
|---|---|
| Physics-consistency check (linked sensors must agree) | Caught 94% of attacked inputs, 1% false alarms |
| Range check | Caught 24%, 0% false alarms |
| Fixed safety margin, 34.6 cycles (deployed) | Late predictions 29% → 5%, but too-early 7% → 55% |
| Life-stage margin (tested, rejected) | Left 18% late: it skips the engines the model wrongly thinks are healthy |
| Model fingerprint (SHA-256) | Checked before every load; a tampered file is refused |

![Margin trade-off](results/margin_tradeoff.png)

![Defences](results/deploy_defences.png)

The app's attack slider shows, step by step, what an attacker changes, how the estimate moves, and when the consistency check raises the alarm. Run locally: `streamlit run app/streamlit_app.py`. NASA's test engines are downloaded at run time; no data is stored in this repo.

## Engine and sensors

![Sensor locations](docs/turbofan_sensors.svg)

## How it works

```mermaid
flowchart LR
  subgraph A["Job cards in"]
    direction TB
    P1["1 Load and name"] --> P2["2 Check and plot"] --> P3["3 Label RUL"]
  end
  subgraph B["Prepare the cards"]
    direction TB
    P4["4 Drop flat sensors, add trend"] --> P5["5 Sensor check vs RUL"] --> P6["6 Split by engine 80/20"] --> P7["7 Test set + true RUL"]
  end
  subgraph C["Judge the mechanics"]
    direction TB
    P8["8 Two baselines"] --> P9["9 Random forest"] --> P10["10 Sensor importance"] --> P11["11 Results: MAE, RMSE, R²"]
  end
  A --> B --> C
  classDef mech fill:#dbe9f7,stroke:#2f6fae
  class P5,P10 mech
```

## Data ledger

| Dataset | Label | Source | Licence | Citation |
|---|---|---|---|---|
| NASA C-MAPSS, FD001–FD004 | SIMULATED | data.nasa.gov | None stated; public access | Saxena, Goebel, Simon & Eklund (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08 |
| NASA N-CMAPSS, DS02 | SIMULATED (real flight profiles as input) | Figshare copy (NASA's official link returned "Access Denied" on 4 Dec 2026) | CC0 1.0 per the dataset's paper; NASA's page lists no licence and asks users to acknowledge the repository | Arias Chao, Kulkarni, Goebel & Fink (2021), "Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions for Prognostics and Diagnostics", *Data* 6(1), 5 |

Data files are not stored in this repo.

## Assumptions and limits

- C-MAPSS remaining-life labels capped at 125 cycles; test scored against the true, uncapped value (this explains the higher FD002/FD004 test error, see Phase 7 of notebook 02).
- Model settings are common starting values, not tuned. 5 random seeds per result.
- N-CMAPSS: 9 engines, 3 in test, so its results are indicative; all 6 training engines flew long flights.
- Simulated data only: nothing here applies to real engines.
- Correlation and feature importance show association, not cause.

## How to run (Windows)

1. `python -m venv .enginevenv` then `.enginevenv\Scripts\activate.bat`
2. `pip install -r requirements.txt`
3. C-MAPSS: download `CMAPSSData.zip` from data.nasa.gov and unzip it into `data/raw/`
4. N-CMAPSS (notebook 04 only): put `N-CMAPSS_DS02-006.h5` into `data/raw/ncmapss/` (see the data ledger for the source)
5. Run the notebooks in order: `01_rul_fd001` → `02_all_subsets` → `03_life_used` → `04_ncmapss`. Notebook 04's first run takes several minutes and needs about 2 GB of free memory.

## Next

- N-CMAPSS with a training fleet that mixes short, medium and long flights (other subsets)
- Sensor features per flight phase (climb, cruise, descent) instead of whole-flight averages
- Try other label caps on C-MAPSS