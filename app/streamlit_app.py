"""
Engine Health: remaining-life estimator (Streamlit app).
Data: NASA C-MAPSS FD001, SIMULATED. Not for real maintenance decisions.
Run locally from the repo folder:  streamlit run app/streamlit_app.py
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src import engine_health as eh  # noqa: E402

NASA_ZIP = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
MAX_UPLOAD_MB = 5
REPO = "https://github.com/sanspal2000/Engine-Health-RUL"

st.set_page_config(page_title="Engine Health: remaining life", layout="wide")
st.title("Engine Health: remaining-life estimator")
st.warning(eh.SIMULATED_WARNING)


@st.cache_resource
def _load_verified(sha: str):
    """Loads the model; cached per fingerprint, so a changed file can never reuse an old cached model."""
    return eh.load_bundle(ROOT / "models")


def get_model():
    """Check the model file's fingerprint on every run, before anything else uses it."""
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    actual = eh.sha256(ROOT / "models" / card["model_file"])
    if actual != card["model_sha256"]:
        raise RuntimeError("model file fingerprint does not match the model card. Refusing to load it.")
    return _load_verified(actual)


@st.cache_data(show_spinner="Getting NASA's FD001 test engines...")
def get_nasa_test():
    """FD001 test engines and their true remaining life: local copy if present, else NASA's public zip."""
    local = ROOT / "data" / "raw"
    if (local / "test_FD001.txt").exists():
        return eh.read_cards(local / "test_FD001.txt"), pd.read_csv(local / "RUL_FD001.txt", sep=r"\s+", header=None)[0]
    with urllib.request.urlopen(NASA_ZIP, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    find = lambda name: next(n for n in z.namelist() if n.endswith(name))
    test = eh.read_cards(io.StringIO(z.read(find("test_FD001.txt")).decode()))
    rul = pd.read_csv(io.StringIO(z.read(find("RUL_FD001.txt")).decode()), sep=r"\s+", header=None)[0]
    return test, rul


try:
    model, card = get_model()
except Exception as e:  # fingerprint mismatch or missing files: refuse to run
    st.error(f"Model not loaded: {e}")
    st.stop()

with st.sidebar:
    st.header("Engine to assess")
    source = st.radio("Source", ["A NASA FD001 test engine", "Upload one engine's history"])
    raw, true_rul = None, None
    if source == "A NASA FD001 test engine":
        try:
            test, rul = get_nasa_test()
            unit = st.number_input("Engine number (1–100)", 1, int(test["unit"].max()), 1)
            raw, true_rul = test[test["unit"] == unit], int(rul.iloc[unit - 1])
        except Exception as e:
            st.error(f"Could not get NASA's data: {e}")
    else:
        st.caption("Plain text, 26 numbers per row separated by spaces, no header: unit, cycle, "
                   "3 settings, 21 sensors (the C-MAPSS format). One engine only.")
        up = st.file_uploader("Engine history", type=["txt", "csv"])
        if up is not None:
            if up.size > MAX_UPLOAD_MB * 1e6:
                st.error(f"File larger than {MAX_UPLOAD_MB} MB.")
            else:
                try:
                    raw = eh.read_cards(io.StringIO(up.getvalue().decode("utf-8", errors="strict")))
                except Exception as e:
                    st.error(f"File not accepted: {e}")
    st.divider()
    st.header("Attack simulation")
    strength = st.slider("Attack strength (standard deviations per sensor)", 0.0, 0.5, 0.0, 0.05,
                         help="0 = no attack. The attacker shifts each sensor's last 10 readings by up to this "
                              "amount, in whichever direction makes the engine look healthier.")

if raw is None:
    st.info("Choose a NASA test engine or upload one engine's history in the sidebar.")
    st.stop()

clean_raw = raw.sort_values("cycle").copy()
shifts = {}
if strength > 0:
    raw, shifts = eh.tamper_last_window(model, card, clean_raw, strength)

try:
    out = eh.predict_engine(model, card, raw)
except Exception as e:
    st.error(f"Could not assess this engine: {e}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Estimated remaining life", f"{out['latest']:.0f} cycles")
c2.metric("Conservative estimate", f"{out['conservative']:.0f} cycles",
          help=(f"Estimate minus a safety margin of {card['safety_margin']:.0f} cycles, calibrated on validation engines: "
                "the model tends to be late near failure (notebook 05). Plan maintenance on this number."
                if card.get("margin_applies_below") is None else
                f"When the estimate is below {card['margin_applies_below']:.0f} cycles, minus a safety margin of "
                f"{card['safety_margin']:.0f} cycles. Plan maintenance on this number."))
c3.metric("Tree spread (10–90%)", f"{out['band'][0]:.0f}–{out['band'][1]:.0f}")
c4.metric("True remaining life", f"{true_rul} cycles" if true_rul is not None else "unknown",
          help="From NASA's answer file, shown only for NASA test engines.")

st.subheader("Input checks")
for name, ok, msg in out["checks"]:
    (st.success if ok else st.error)(f"{'Passed' if ok else 'Warning'}: {name}. {msg}")
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(out["cycles"], out["history"], label="estimate")
    ax.plot(out["cycles"], eh.conservative(out["history"], card), "--", label="conservative")
    ax.set_xlabel("cycle")
    ax.set_ylabel("remaining life (cycles)")
    ax.set_title("Estimate through this engine's history")
    ax.legend()
    st.pyplot(fig)
with right:
    shown = [s for s in ["T30", "T50", "Ps30", "phi"] if s in card["useful"]]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for s in shown:
        ax.plot(out["feats"]["cycle"], out["feats"][s + "_avg"], label=s)
    ax.set_xlabel("cycle")
    ax.set_ylabel("10-cycle average (std from training mean)")
    ax.set_title("Key sensor trends")
    ax.legend()
    st.pyplot(fig)


if shifts:
    st.subheader(f"Attack simulation: strength {strength:.2f} standard deviations")
    clean_out = eh.predict_engine(model, card, clean_raw)
    st.markdown(
        f"The attacker changed **{len(shifts)} sensors** in the last {eh.WINDOW} readings. "
        f"Estimate: **{clean_out['latest']:.0f} → {out['latest']:.0f} cycles** "
        f"({out['latest'] - clean_out['latest']:+.0f}). "
        + (f"True remaining life: **{true_rul} cycles**." if true_rul is not None else ""))

    # 1. what the attacker changed
    st.markdown("**1. What the attacker changed**: clean readings (solid) vs attacked readings (dashed), last 40 cycles")
    names = list(shifts)[:6]
    ncol = 3
    fig, axes = plt.subplots((len(names) + ncol - 1) // ncol, ncol, figsize=(12, 2.6 * ((len(names) + ncol - 1) // ncol)), squeeze=False)
    tail = clean_raw["cycle"] > clean_raw["cycle"].max() - 40
    for ax, sname in zip(axes.ravel(), names):
        ax.plot(clean_raw.loc[tail, "cycle"], clean_raw.loc[tail, sname], "-", label="clean")
        ax.plot(raw.loc[tail, "cycle"], raw.loc[tail, sname], "--", label="attacked")
        ax.axvspan(clean_raw["cycle"].max() - eh.WINDOW + 0.5, clean_raw["cycle"].max() + 0.5, alpha=0.15, color="red")
        ax.set_title(f"{sname} ({eh.SENSOR_INFO.get(sname, '')}), shift {shifts[sname]:+.2f} std", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)

    c_left, c_right = st.columns(2)
    # 2. what the model then said
    with c_left:
        st.markdown("**2. What the model then said**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(clean_out["cycles"], clean_out["history"], "-", label="clean input")
        ax.plot(out["cycles"], out["history"], "--", label="attacked input")
        if true_rul is not None:
            last_c = clean_out["cycles"][-1]
            ax.plot(clean_out["cycles"], true_rul + last_c - clean_out["cycles"], "k:", label="true remaining life")
        ax.axvspan(clean_out["cycles"][-1] - eh.WINDOW + 0.5, clean_out["cycles"][-1] + 0.5, alpha=0.15, color="red", label="attacked window")
        ax.set_xlabel("cycle")
        ax.set_ylabel("remaining life (cycles)")
        ax.legend(fontsize=8)
        st.pyplot(fig)
    # 3. what the defence saw
    with c_right:
        st.markdown("**3. What the physics-consistency check saw**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(clean_out["cycles"], eh.consistency_history(clean_out["feats"], card), "-", label="clean input")
        ax.plot(out["cycles"], eh.consistency_history(out["feats"], card), "--", label="attacked input")
        ax.axhline(card["consistency_threshold"], color="red", label="alarm line")
        ax.set_xlabel("cycle")
        ax.set_ylabel("worst sensor disagreement")
        ax.legend(fontsize=8)
        st.pyplot(fig)

    # 4. the full sweep
    st.markdown("**4. The simulation**: what the attacker gains, and when the defence notices, as strength rises")
    sweep = eh.attack_sweep(model, card, clean_raw, np.round(np.arange(0, 0.501, 0.05), 2))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].plot(sweep["strength"], sweep["estimate"], "o-")
    if true_rul is not None:
        axes[0].axhline(true_rul, color="k", linestyle=":", label="true remaining life")
        axes[0].legend(fontsize=8)
    axes[0].set_xlabel("attack strength (std per sensor)")
    axes[0].set_ylabel("estimated remaining life (cycles)")
    axes[0].set_title("Attacker's gain")
    axes[1].plot(sweep["strength"], sweep["consistency"], "o-", color="tab:orange")
    axes[1].axhline(card["consistency_threshold"], color="red", label="alarm line")
    caught = sweep[sweep["consistency"] > card["consistency_threshold"]]
    if len(caught):
        axes[1].axvline(caught["strength"].min(), color="red", linestyle=":", label=f"caught from {caught['strength'].min():.2f} std")
    axes[1].set_xlabel("attack strength (std per sensor)")
    axes[1].set_ylabel("worst sensor disagreement")
    axes[1].set_title("Defence's view")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.axvline(strength, color="grey", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Grey line: the strength chosen in the sidebar. Synthetic attack on simulated data, for demonstration.")

with st.expander("How this works, and its limits"):
    st.markdown(f"""
- **Model:** Random Forest trained on NASA C-MAPSS FD001 (simulated, one flight condition). Evaluation in notebooks 01–05.
- **Conservative estimate:** prediction minus a {card['safety_margin']:.0f}-cycle safety margin, calibrated on validation engines (notebook 06). A margin applied only to low estimates was tested and rejected: it left 15% of engines late.
- **Range check:** flags readings outside what the model saw in training.
- **Physics-consistency check:** each sensor's trend is predicted from its partners; large disagreement suggests a faulty sensor or tampered input.
- **Fingerprint:** the model file's SHA-256 (`{card['model_sha256'][:16]}...`) is checked before loading.
- **Limits:** simulated data; FD001 conditions only; the checks catch only part of deliberate attacks (notebook 06); not for real maintenance decisions.
- Code and results: [{REPO}]({REPO})
""")
