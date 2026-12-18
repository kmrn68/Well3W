"""Stage 4: deep learning on the same task - a small 1D-CNN on the raw pressure and
temperature windows, tested leave-one-well-out and compared with the random forest.

    python deep_model.py --build    # cut raw windows from data/ -> data/windows.npz
    python deep_model.py --train --variant raw|shape
      raw   = CNN sees the window scaled by a global constant (amplitude included)
      shape = CNN sees each window divided by its own std (shape only); the two
              amplitudes enter separately as log-std numbers
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from features import DS, LABELS, STEP, WIN

ROOT = Path(os.environ.get("W3W_ROOT", Path(__file__).resolve().parent))
CACHE = ROOT / "data" / "windows.npz"
SEEDS, EPOCHS, BATCH = (0, 1, 2), 12, 128


def build():
    X, meta = [], []
    n = WIN // DS
    for folder in (0, 3, 4):
        for path in sorted((ROOT / "data" / str(folder)).glob("WELL-*.parquet")):
            well = re.search(r"WELL-\d+", path.name).group()
            d = pd.read_parquet(path, columns=["P-TPT", "T-TPT", "class"])
            d = d.dropna(subset=["P-TPT", "T-TPT"])
            d = d[d["class"].isin(LABELS)].iloc[::DS]
            if len(d) < n or d["P-TPT"].nunique() < 10:
                continue
            P, T, C = d["P-TPT"].values / 1e5, d["T-TPT"].values, d["class"].values
            for s in range(0, len(d) - n + 1, STEP // DS):
                c = C[s:s + n]
                if len(set(c)) != 1:
                    continue
                p, t = P[s:s + n], T[s:s + n]
                X.append(np.stack([p - p.mean(), t - t.mean()]).astype(np.float32))
                meta.append((well, LABELS[c[0]], int(c[0])))
    X = np.stack(X)
    well, y, cls = map(np.array, zip(*meta))
    np.savez_compressed(CACHE, X=X, well=well, y=y, cls=cls)
    print("windows:", X.shape, "saved", CACHE)


def metrics(y, p):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    yh = (p > 0.5).astype(int)
    return dict(balanced_acc=balanced_accuracy_score(y, yh), auc=roc_auc_score(y, p),
                recall=(yh[y == 1] == 1).mean(), false_alarm=(yh[y == 0] == 1).mean())


def per_well(well, y, p):
    rows = []
    for w in sorted(set(well)):
        m = well == w
        yh = (p[m] > 0.5).astype(int)
        rows.append(dict(well=w, normal=int((y[m] == 0).sum()), osc=int((y[m] == 1).sum()),
                         false_alarm=(yh[y[m] == 0] == 1).mean() if (y[m] == 0).any() else np.nan,
                         recall=(yh[y[m] == 1] == 1).mean() if (y[m] == 1).any() else np.nan))
    return pd.DataFrame(rows).set_index("well")


def train(variant):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    z = np.load(CACHE)
    X, well, y = z["X"], z["well"], z["y"].astype(np.float32)
    print("windows", X.shape, "wells", len(set(well)))

    def make():
        def blk(i, o, k, pool):
            layers = [nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU()]
            return layers + ([nn.MaxPool1d(4)] if pool else [])
        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.f = nn.Sequential(*blk(2, 16, 7, True), *blk(16, 32, 5, True), *blk(32, 64, 5, False))
                s.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128 + (2 if variant == 'shape' else 0), 1))
            def forward(s, x, a=None):
                f = s.f(x)
                z = [f.mean(-1), f.amax(-1)] + ([a] if a is not None else [])
                return s.h(torch.cat(z, 1)).squeeze(1)
        return Net()

    prob = np.zeros((len(SEEDS), len(y)))
    for w in sorted(set(well)):
        te = well == w
        tr = ~te
        if variant == "raw":
            sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6      # per-channel scale, train only
            Xtr, Xte = torch.tensor(X[tr] / sd), torch.tensor(X[te] / sd)
            Atr = Ate = None
        else:
            sw = X.std(axis=2, keepdims=True) + 1e-6               # each window's own std
            Xn, A = X / sw, np.log(sw[:, :, 0] + 1e-3)
            mu, sg = A[tr].mean(0), A[tr].std(0) + 1e-6            # train-only standardisation
            A = ((A - mu) / sg).astype(np.float32)
            Xtr, Xte = torch.tensor(Xn[tr]), torch.tensor(Xn[te])
            Atr, Ate = torch.tensor(A[tr]), torch.tensor(A[te])
        ytr = torch.tensor(y[tr])
        pw = (ytr == 0).sum() / (ytr == 1).sum()
        for si, seed in enumerate(SEEDS):
            torch.manual_seed(seed)
            net = make()
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
            lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
            for ep in range(EPOCHS):
                net.train()
                perm = torch.randperm(len(Xtr))
                for i in range(0, len(perm), BATCH):
                    b = perm[i:i + BATCH]
                    if variant == "raw":
                        xb = Xtr[b] * torch.empty(len(b), 1, 1).uniform_(0.7, 1.4)   # amplitude jitter
                        ab = None
                    else:
                        xb = Xtr[b]
                        ab = Atr[b] + 0.2 * torch.randn_like(Atr[b])                 # amplitude jitter
                    xb = xb + 0.05 * torch.randn_like(xb)
                    opt.zero_grad()
                    lossf(net(xb, ab), ytr[b]).backward()
                    opt.step()
            net.eval()
            with torch.no_grad():
                prob[si, te] = torch.sigmoid(net(Xte, Ate)).numpy()
        print("held out", w, "done", flush=True)

    for si, seed in enumerate(SEEDS):
        print(f"CNN seed {seed}: balanced acc {metrics(y, prob[si])['balanced_acc']:.3f}")
    p_cnn = prob.mean(0)

    from sklearn.ensemble import RandomForestClassifier
    df = pd.read_csv(ROOT / "results" / "features.csv")
    assert len(df) == len(y), (len(df), len(y))
    feats = [c for c in df.columns if c not in ("well", "file", "y", "cls")]
    p_rf = np.zeros(len(df))
    for w in sorted(df.well.unique()):
        te = (df.well == w).values
        rf = RandomForestClassifier(300, min_samples_leaf=20, class_weight="balanced",
                                    random_state=0, n_jobs=2).fit(df.loc[~te, feats], df.y[~te])
        p_rf[te] = rf.predict_proba(df.loc[te, feats])[:, 1]

    S = pd.DataFrame({f"CNN-{variant} (PyTorch, 3 seeds)": metrics(y, p_cnn),
                      "Random forest": metrics(df.y.values, p_rf)}).T.round(3)
    print("\nPooled over all held-out wells:\n", S)
    Wc, Wr = per_well(well, y, p_cnn).round(3), per_well(df.well.values, df.y.values, p_rf).round(3)
    print("\nCNN per unseen well:\n", Wc, "\n\nRF per unseen well:\n", Wr)
    out = ROOT / "results"
    S.to_csv(out / f"deep_summary_{variant}.csv")
    pd.concat({"cnn": Wc, "rf": Wr}, axis=1).to_csv(out / f"deep_per_well_{variant}.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    wl = [w[-2:] for w in Wc.index]
    x = np.arange(len(wl))
    for a, col, title in ((ax[0], "recall", "Oscillation detected (recall)"),
                          (ax[1], "false_alarm", "False alarms on normal (lower is better)")):
        a.bar(x - 0.2, Wr[col], 0.4, label="Random forest", color="#455a64")
        a.bar(x + 0.2, Wc[col], 0.4, label=f"1D-CNN ({variant})", color="#1565c0")
        a.set_xticks(x, wl)
        a.set_ylim(0, 1.05)
        a.set_xlabel("Held-out well (never seen in training)")
        a.set_title(title)
        a.grid(axis="y", alpha=0.3)
    ax[0].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / f"deep_vs_rf_{variant}.png", dpi=130)
    print("saved")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--variant", choices=["raw", "shape"], default="shape")
    a = ap.parse_args()
    if a.build:
        build()
    if a.train:
        train(a.variant)
