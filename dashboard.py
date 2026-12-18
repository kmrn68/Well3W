"""Stage 3: dashboard. Pick a real 3W recording; a model that never saw that
well scores every one-hour window for oscillating flow.

Run:  streamlit run dashboard.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

from features import DS, STEP, WIN, window_features

ROOT = Path(__file__).resolve().parent
NAMES = {0: "Normal", 3: "Severe slugging", 4: "Flow instability"}
st.set_page_config(page_title="Well3W", layout="wide")


@st.cache_data
def feature_table():
    return pd.read_csv(ROOT / "results" / "features.csv")


@st.cache_resource
def model_without(well):
    """Random forest trained on every well except `well`."""
    df = feature_table()
    feats = [c for c in df.columns if c not in ("well", "file", "y", "cls")]
    tr = df[df.well != well]
    rf = RandomForestClassifier(300, min_samples_leaf=20, class_weight="balanced",
                                random_state=0, n_jobs=-1).fit(tr[feats], tr.y)
    return rf, feats


@st.cache_data
def load(folder, name):
    d = pd.read_parquet(ROOT / "data" / str(folder) / name, columns=["P-TPT", "T-TPT", "class"])
    d = d.dropna(subset=["P-TPT", "T-TPT"]).iloc[::DS]
    return d


def score(d, rf, feats):
    P, T = d["P-TPT"].values / 1e5, d["T-TPT"].values
    n = WIN // DS
    t, pr = [], []
    for s in range(0, len(d) - n + 1, STEP // DS):
        f = window_features(P[s:s + n], T[s:s + n])
        pr.append(rf.predict_proba(pd.DataFrame([f])[feats])[0, 1])
        t.append((s + n) * DS / 3600)          # alarm time = end of the window
    return np.array(t), np.array(pr)


st.title("Well3W - oscillating-flow detector on Petrobras 3W data")
st.caption("Real offshore-well recordings (CC BY 4.0, Petrobras 3W). The model scoring a "
           "recording was trained on the other wells only.")

files = {}
for folder in (0, 3, 4):
    for p in sorted((ROOT / "data" / str(folder)).glob("WELL-*.parquet")):
        files.setdefault(re.search(r"WELL-\d+", p.name).group(), []).append((folder, p.name))
well = st.sidebar.selectbox("Well", sorted(files))
kind = st.sidebar.multiselect("Condition", list(NAMES.values()), default=list(NAMES.values()))
opts = [(f, n) for f, n in files[well] if NAMES[f] in kind]
if not opts:
    st.warning("No recordings of that kind for this well.")
    st.stop()
folder, name = st.sidebar.selectbox("Recording", opts, format_func=lambda o: f"{NAMES[o[0]]} - {o[1][5:-8]}")
thr = st.sidebar.slider("Alarm threshold", 0.1, 0.9, 0.5, 0.05)

d = load(folder, name)
if len(d) < WIN // DS:
    st.warning("Recording shorter than one hour.")
    st.stop()
rf, feats = model_without(well)
t, pr = score(d, rf, feats)
alarm = pr > thr

c1, c2, c3 = st.columns(3)
c1.metric("True condition", NAMES[folder])
c2.metric("Windows in alarm", f"{alarm.mean():.0%}")
c3.metric("Verdict", "OSCILLATING" if alarm.mean() > 0.5 else "normal")

hours = np.arange(len(d)) * DS / 3600
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(hours, d["P-TPT"].values / 1e5, lw=0.8, color="#1565c0")
ax[0].set_ylabel("P-TPT [bar]")
ax[0].grid(alpha=0.3)
ax[1].plot(t, pr, color="#c62828")
ax[1].axhline(thr, ls="--", color="k", lw=0.8)
ax[1].fill_between(t, 0, 1, where=alarm, color="#c62828", alpha=0.15)
ax[1].set_ylim(0, 1)
ax[1].set_ylabel("P(oscillation)")
ax[1].set_xlabel("Time [h]  (each score uses the previous hour)")
ax[1].grid(alpha=0.3)
fig.tight_layout()
st.pyplot(fig)

st.info("Reality check: with only 9 wells the detector is far from perfect "
        "(leave-one-well-out balanced accuracy 0.76). Wells 4 and 19 are mostly false alarms.")
