"""
Shared logic for the Engine Health deployed model (notebook 06 and the Streamlit app).

Data: NASA C-MAPSS FD001, SIMULATED. Not for real maintenance decisions.

Job-card view: one row = one visit (cycle) of one engine. The model reads an engine's
cards up to now and estimates how many cycles are left before failure.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

SENSORS = ["T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30",
           "phi", "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32"]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
COLS = ["unit", "cycle"] + SETTINGS + SENSORS
WINDOW = 10
RUL_CAP = 125
SIMULATED_WARNING = ("SIMULATED DATA (NASA C-MAPSS FD001). For learning and portfolio use only. "
                     "Not for real maintenance decisions.")


# ---------- reading and preparing job cards ----------
def read_cards(source):
    """Read C-MAPSS-format text (26 space-separated numbers per row, no header)."""
    df = pd.read_csv(source, sep=r"\s+", header=None)
    if df.shape[1] != len(COLS):
        raise ValueError(f"Expected {len(COLS)} columns per row, found {df.shape[1]}.")
    df.columns = COLS
    try:
        df[SETTINGS + SENSORS] = df[SETTINGS + SENSORS].astype(float)   # some sensors are stored as whole numbers
    except (TypeError, ValueError):
        raise ValueError("The file contains non-numeric values.")
    if not np.isfinite(df[SETTINGS + SENSORS].to_numpy()).all():
        raise ValueError("The file contains missing or non-numeric values.")
    return df


def add_trends(df, useful):
    """10-cycle rolling average of each useful sensor, per engine."""
    df = df.sort_values(["unit", "cycle"]).copy()
    for s in useful:
        df[s + "_avg"] = df.groupby("unit")[s].transform(lambda x: x.rolling(WINDOW, min_periods=1).mean())
    return df


def normalise(df, card):
    """Express each sensor in standard deviations from its training mean (FD001 has one flight condition)."""
    df = df.copy()
    mu, sd = pd.Series(card["sensor_mean"]), pd.Series(card["sensor_std"])
    df[SENSORS] = (df[SENSORS] - mu[SENSORS]) / sd[SENSORS]
    return df


def features_for(df, card):
    """Normalise, add trends, return the frame with the model's feature columns."""
    return add_trends(normalise(df, card), card["useful"])


# ---------- saving and loading with a fingerprint check ----------
def sha256(path):
    """SHA-256 fingerprint of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_bundle(model, card, folder):
    """Save the model and its model card; record the model file's fingerprint in the card."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "rf_fd001.joblib"
    joblib.dump(model, model_path, compress=3)
    card = dict(card, model_file=model_path.name, model_sha256=sha256(model_path))
    (folder / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def load_bundle(folder):
    """Load the model card, check the model file's fingerprint BEFORE loading it, then load."""
    folder = Path(folder)
    card = json.loads((folder / "model_card.json").read_text())
    model_path = folder / card["model_file"]
    actual = sha256(model_path)
    if actual != card["model_sha256"]:
        raise RuntimeError("Model file fingerprint does not match the model card. Refusing to load it.")
    return joblib.load(model_path), card


# ---------- defences ----------
def fit_consistency(train_feats, useful):
    """For each sensor trend, a straight-line model predicting it from the other sensor trends."""
    cols = [s + "_avg" for s in useful]
    models = {}
    for c in cols:
        others = [o for o in cols if o != c]
        lr = LinearRegression().fit(train_feats[others], train_feats[c])
        resid = train_feats[c] - lr.predict(train_feats[others])
        models[c] = {"others": others, "coef": lr.coef_.tolist(), "intercept": float(lr.intercept_),
                     "resid_std": float(resid.std())}
    return models


def consistency_score(feats, card):
    """Largest disagreement (in residual standard deviations) between a sensor trend and what its partners imply."""
    worst = np.zeros(len(feats))
    for c, m in card["consistency"].items():
        pred = feats[m["others"]].to_numpy() @ np.array(m["coef"]) + m["intercept"]
        z = np.abs(feats[c].to_numpy() - pred) / m["resid_std"]
        worst = np.maximum(worst, z)
    return worst


def run_checks(raw, feats, card):
    """All input checks for an engine's latest card. Returns a list of (check, passed, message)."""
    last_raw, last = raw.sort_values("cycle").iloc[[-1]], feats.iloc[[-1]]
    checks = []
    lo, hi = pd.Series(card["settings_min"]), pd.Series(card["settings_max"])
    ok = bool(((last_raw[SETTINGS] >= lo - 1e-9) & (last_raw[SETTINGS] <= hi + 1e-9)).all(axis=None))
    checks.append(("Flight condition", ok, "Within FD001's training conditions (sea level)." if ok else
                   "Outside FD001's training conditions: the model was never trained on this. Treat with extra caution."))
    flo, fhi = pd.Series(card["feature_min"]), pd.Series(card["feature_max"])
    f = card["features"]
    out = ((last[f] < flo[f]) | (last[f] > fhi[f])).iloc[0]
    ok = not out.any()
    checks.append(("Range check", ok, "All readings within the range seen in training." if ok else
                   f"Outside the training range: {', '.join(out[out].index[:5])}"))
    score = float(consistency_score(last, card)[0])
    ok = score <= card["consistency_threshold"]
    checks.append(("Physics-consistency check", ok,
                   f"Linked sensors agree (worst disagreement {score:.1f} vs limit {card['consistency_threshold']:.1f})." if ok else
                   f"Linked sensors disagree (worst {score:.1f} vs limit {card['consistency_threshold']:.1f}): "
                   "possible sensor fault or tampered input."))
    return checks


# ---------- prediction ----------
def conservative(estimate, card):
    """
    Conservative estimate. Life-stage margin: subtract the safety margin only when the estimate is
    below the zone where the model was found to be late (card['margin_applies_below'] cycles).
    Works on one number or an array.
    """
    est = np.asarray(estimate, dtype=float)
    below = card.get("margin_applies_below")
    below = np.inf if below is None else below          # None = fixed margin, applied to every estimate
    out = np.where(est < below, np.maximum(0.0, est - card["safety_margin"]), est)
    return float(out) if out.ndim == 0 else out


def predict_engine(model, card, raw):
    """Remaining life at every cycle of one engine's history, plus the latest estimate with its band and checks."""
    if raw["unit"].nunique() != 1:
        raise ValueError("Please upload the history of exactly one engine (one unit number).")
    feats = features_for(raw, card)
    X = feats[card["features"]]
    history = model.predict(X)
    trees = np.stack([t.predict(X.iloc[[-1]].to_numpy()) for t in model.estimators_])[:, 0]
    latest = float(history[-1])
    return {
        "cycles": feats["cycle"].to_numpy(),
        "history": history,
        "latest": latest,
        "conservative": conservative(latest, card),
        "band": (float(np.percentile(trees, 10)), float(np.percentile(trees, 90))),
        "checks": run_checks(raw, feats, card),
        "feats": feats,
    }


# ---------- attack (used only to test the defences) ----------
def attack_late(model, last, useful, features, eps=0.5):
    """Evasion attack: shift each sensor (reading and trend) by ±eps, whichever raises predicted life the most."""
    base = model.predict(last[features])
    adv = last.copy()
    for s in useful:
        best_gain, best_shift = np.zeros(len(last)), np.zeros(len(last))
        for shift in (eps, -eps):
            trial = last.copy()
            trial[[s, s + "_avg"]] = trial[[s, s + "_avg"]] + shift
            gain = model.predict(trial[features]) - base
            better = gain > best_gain
            best_gain[better], best_shift[better] = gain[better], shift
        adv[s] = adv[s] + best_shift
        adv[s + "_avg"] = adv[s + "_avg"] + best_shift
    return adv


def tamper_last_window(model, card, raw, eps=0.5):
    """
    Demo only: apply the notebook 05 attack to an engine's raw readings.
    Shifting the last WINDOW raw readings of a sensor by δ shifts both its current reading and its
    10-cycle average by δ, which is exactly the attack the notebooks tested.
    """
    raw = raw.sort_values("cycle").copy()
    feats = features_for(raw, card)
    last = feats.iloc[[-1]].reset_index(drop=True)
    adv = attack_late(model, last, card["useful"], card["features"], eps)
    shifts = {s: float(adv[s].iloc[0] - last[s].iloc[0]) for s in card["useful"]}
    idx = raw.index[-WINDOW:]
    for s, sh in shifts.items():
        raw.loc[idx, s] = raw.loc[idx, s] + sh * card["sensor_std"][s]
    return raw, {s: sh for s, sh in shifts.items() if sh != 0}


SENSOR_INFO = {
    "T2": "fan inlet temp", "T24": "LPC outlet temp", "T30": "HPC outlet temp", "T50": "LPT outlet temp",
    "P2": "fan inlet pressure", "P15": "bypass duct pressure", "P30": "HPC outlet pressure",
    "Nf": "fan speed", "Nc": "core speed", "epr": "engine pressure ratio", "Ps30": "HPC outlet static pressure",
    "phi": "fuel flow / Ps30", "NRf": "corrected fan speed", "NRc": "corrected core speed",
    "BPR": "bypass ratio", "farB": "burner fuel-air ratio", "htBleed": "bleed enthalpy",
    "Nf_dmd": "demanded fan speed", "PCNfR_dmd": "demanded corrected fan speed",
    "W31": "HPT coolant bleed", "W32": "LPT coolant bleed",
}


def consistency_history(feats, card):
    """Physics-consistency score at every cycle of an engine's history."""
    return consistency_score(feats, card)


def attack_sweep(model, card, raw, strengths):
    """Estimate and consistency score of the latest card as attack strength rises."""
    rows = []
    for eps in strengths:
        attacked = raw if eps == 0 else tamper_last_window(model, card, raw, eps)[0]
        feats = features_for(attacked, card)
        rows.append({"strength": eps,
                     "estimate": float(model.predict(feats[card["features"]].iloc[[-1]])[0]),
                     "consistency": float(consistency_score(feats.iloc[[-1]], card)[0])})
    return pd.DataFrame(rows)
