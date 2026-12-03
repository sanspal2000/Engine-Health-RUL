Uses simulated turbofan data. Not for real maintenance decisions.

# Engine Health: Remaining Useful Life Predictor

Predicts how many cycles a turbofan engine has left before failure, from its sensor readings, and checks the result against engine physics.

**Status:** Phase 1 complete (Dec 2026). Data: NASA C-MAPSS FD001, **SIMULATED**.

## Results

Split by engine (80/20 validation, official 100-engine test set), mean ± std over 5 seeds.

| Model | Val RMSE (cycles) | Test RMSE (cycles) |
|---|---|---|
| Baseline 1: average remaining life | 41.72 ± 0.17 | 43.09 ± 0.11 |
| Baseline 2: one sensor trend | 25.18 ± 1.68 | 24.33 ± 1.22 |
| Random Forest | 19.29 ± 2.85 | 20.86 ± 0.45 |

- The Random Forest beat the best single-sensor baseline on the test set in **5 of 5 seeds**, by 3.5 cycles RMSE on average.

![Test predictions](results/test_predictions.png)

## Engineering check

Before analysing the sensor trends, I wrote down physics predictions for how 5 sensors should move as the high-pressure compressor (HPC) wears. These were committed before the run. **3 of 5 matched** (T30, T50, Nc). The two misses share one cause: static pressure Ps30 at the HPC exit rises while total pressure P30 falls, which points to slower exit flow. Phi = fuel / Ps30 falls because Ps30 is its denominator. Full table in the notebook.

![Sensor trends vs remaining life](results/sensor_correlation.png)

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
| NASA C-MAPSS, FD001 | SIMULATED | data.nasa.gov | None stated; public access | Saxena, Goebel, Simon & Eklund (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08 |

Data files are not stored in this repo.

## Assumptions and limits

- Remaining-life labels capped at 125 cycles; test scored against the true, uncapped value.
- Model settings are common starting values, not tuned. One random seed.
- One operating condition, one fault mode (HPC degradation). Simulated data: nothing here applies to real engines.
- Correlation and feature importance show association, not cause.

## How to run (Windows)

1. `python -m venv .enginevenv` then `.enginevenv\Scripts\activate.bat`
2. `pip install -r requirements.txt`
3. Download `CMAPSSData.zip` from data.nasa.gov and unzip it into `data/raw/`
4. Open `notebooks/01_rul_fd001.ipynb` and Run All

## Next

- Repeat with 5 random seeds and report the spread
- Harder subsets FD002–FD004 (several operating conditions and fault modes)