# Engine-Health-RUL
Remaining-useful-life prediction for turbofan engines on NASA C-MAPSS (SIMULATED data). Engine-level train/test split, baselines first, measured results only.
Uses simulated turbofan data. Not for real maintenance decisions.

**Status:** work in progress. No results yet.

## What this is
Each row of the data is one flight (cycle) of one engine: a few operating
settings and 21 sensor readings. The goal is to estimate how many flights an
engine has left before failure (remaining useful life, RUL), and to check
whether a model does better than simple rules.

## Data ledger
| Dataset | Label | Source | Licence | Citation |
|---|---|---|---|---|
| NASA C-MAPSS, subset FD001 | SIMULATED | data.nasa.gov | None stated; public access | Saxena, Goebel, Simon & Eklund (2008), "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08 |

Data files are not stored in this repo. See "How to run".

## Plan
- [ ] Load FD001, name columns, plot three engines
- [ ] Create RUL labels; split train/test by engine
- [ ] Score two baselines (average life; one-sensor rule)
- [ ] Train one gradient-boosting model (LightGBM) and compare to baselines
- [ ] Results table and one chart

## How it is scored
- Whole engines go to either training or testing, never both.
- A model counts only if it beats both baselines. If it does not, that is reported.
- Metric: RMSE in flights. No accuracy target was set in advance.

## Results
None yet. This section will hold one table with the split used and the
SIMULATED label next to it.

## Limitations
- C-MAPSS is simulated. Results here say nothing about real engines.

## How to run (Windows)
1. `python -m venv .enginevenv` then `.enginevenv\Scripts\activate.bat`
2. `pip install -r requirements.txt`
3. Download CMAPSSData.zip from data.nasa.gov and unzip it into `data/raw/`

## Repo layout
- `data/raw/`: dataset files (ignored by git)
- `notebooks/`: analysis notebooks
- `src/`: reusable code (later)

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