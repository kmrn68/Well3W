"""Stage 2b: detect oscillating flow (severe slugging / flow instability) vs normal.

Honest test: leave-one-well-out. Train on 8 wells, test on the 9th, which the
model has never seen. Compared with a one-line baseline (threshold on P-TPT std).

Run:  python train_model.py     (needs results/features.csv from features.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "results" / "features.csv")
ALL = [c for c in df.columns if c not in ("well", "file", "y", "cls")]
FEATS = ALL  # tested a scale-free subset too: same accuracy, no gain (see README)

MODELS = {
    "RandomForest": lambda: RandomForestClassifier(
        300, min_samples_leaf=20, class_weight="balanced", random_state=0, n_jobs=-1),
    "Logistic": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
}

preds = {m: pd.Series(np.nan, index=df.index) for m in MODELS}
preds["Baseline"] = pd.Series(np.nan, index=df.index)
for well in sorted(df.well.unique()):
    te = df.well == well
    tr = ~te
    for name, make in MODELS.items():
        mdl = make().fit(df.loc[tr, FEATS], df.loc[tr, "y"])
        preds[name][te] = mdl.predict_proba(df.loc[te, FEATS])[:, 1]
    # baseline: p_std above a threshold picked on the training wells
    ths = np.quantile(df.loc[tr, "p_std"], np.linspace(0.05, 0.95, 91))
    best = max(ths, key=lambda t: balanced_accuracy_score(
        df.loc[tr, "y"], df.loc[tr, "p_std"] > t))
    preds["Baseline"][te] = (df.loc[te, "p_std"] > best).astype(float)

print(f"{len(df)} windows, {df.well.nunique()} wells, "
      f"{int(df.y.sum())} oscillating / {int((1 - df.y).sum())} normal\n")
summary = []
for name, p in preds.items():
    yhat = (p > 0.5).astype(int)
    r = dict(model=name,
             balanced_acc=balanced_accuracy_score(df.y, yhat),
             auc=roc_auc_score(df.y, p) if name != "Baseline" else np.nan,
             recall=(yhat[df.y == 1] == 1).mean(),
             false_alarm=(yhat[df.y == 0] == 1).mean())
    summary.append(r)
S = pd.DataFrame(summary).set_index("model").round(3)
print("Pooled over all held-out wells:\n", S, "\n")

rows = []
for well in sorted(df.well.unique()):
    m = df.well == well
    yhat = (preds["RandomForest"][m] > 0.5).astype(int)
    y = df.y[m]
    rows.append(dict(well=well, normal=int((y == 0).sum()), osc=int((y == 1).sum()),
                     false_alarm=(yhat[y == 0] == 1).mean() if (y == 0).any() else np.nan,
                     recall=(yhat[y == 1] == 1).mean() if (y == 1).any() else np.nan))
W = pd.DataFrame(rows).set_index("well").round(3)
print("RandomForest, per unseen well:\n", W, "\n")

rf = MODELS["RandomForest"]().fit(df[FEATS], df.y)
imp = pd.Series(rf.feature_importances_, FEATS).sort_values()
print("Feature importance:\n", imp.round(3).sort_values(ascending=False))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
x = np.arange(len(W))
ax[0].bar(x - 0.2, W.recall, 0.4, label="detected (recall)", color="#c62828")
ax[0].bar(x + 0.2, 1 - W.false_alarm, 0.4, label="normal kept quiet", color="#2e7d32")
ax[0].set_xticks(x, [w[-2:] for w in W.index])
ax[0].set_xlabel("Held-out well (never seen in training)")
ax[0].set_ylim(0, 1.05)
ax[0].set_title("Per-well result (missing bar = no windows of that kind)")
ax[0].legend(loc="lower left")
imp.plot.barh(ax=ax[1], color="#455a64")
ax[1].set_title("What the model looks at")
fig.tight_layout()
fig.savefig(ROOT / "results" / "model_results.png", dpi=130)
S.to_csv(ROOT / "results" / "summary.csv")
W.to_csv(ROOT / "results" / "per_well.csv")
print("saved")
