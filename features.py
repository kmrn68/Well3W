"""Stage 2a: turn raw 3W recordings into one-hour window features.

Only P-TPT and T-TPT are used (PDG is mostly empty). No absolute levels are
used (they identify the well, not the condition) - only shape/oscillation features.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WIN, STEP, DS = 3600, 900, 10          # seconds: window, hop, downsample
LABELS = {0: 0, 3: 1, 4: 1}            # 0 = normal, 1 = oscillating (slugging / instability)


def window_features(p, t):
    """p, t: arrays sampled every DS seconds."""
    p = p - p.mean()
    f = {"p_std": p.std(), "p_range": np.ptp(p), "p_absdiff": np.abs(np.diff(p)).mean()}
    spec = np.abs(np.fft.rfft(p * np.hanning(len(p)))) ** 2
    freq = np.fft.rfftfreq(len(p), d=DS)
    total = spec[1:].sum() + 1e-12
    band = (freq > 1 / (90 * 60)) & (freq < 1 / (10 * 60))     # periods 10-90 min
    f["band_frac"] = spec[band].sum() / total
    k = np.argmax(spec[1:]) + 1
    f["peak_frac"] = spec[k] / total
    f["peak_period_min"] = 1 / freq[k] / 60
    ac = np.correlate(p, p, "full")[len(p) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lo, hi = 10 * 60 // DS, 60 * 60 // DS - 1          # lags 10-60 min
    f["acf_peak"] = ac[lo:hi].max()
    f["smooth"] = f["p_absdiff"] / (p.std() + 1e-9)    # low = smooth wave
    f["t_std"] = t.std()
    f["t_range"] = np.ptp(t)
    return f


def build():
    rows = []
    for folder in (0, 3, 4):
        for path in sorted((ROOT / "data" / str(folder)).glob("WELL-*.parquet")):
            well = re.search(r"WELL-\d+", path.name).group()
            d = pd.read_parquet(path, columns=["P-TPT", "T-TPT", "class"])
            d = d.dropna(subset=["P-TPT", "T-TPT"])
            d = d[d["class"].isin(LABELS)]
            d = d.iloc[::DS]
            if len(d) < WIN // DS or d["P-TPT"].nunique() < 10:
                continue
            P, T, C = d["P-TPT"].values / 1e5, d["T-TPT"].values, d["class"].values
            n = WIN // DS
            for s in range(0, len(d) - n + 1, STEP // DS):
                c = C[s:s + n]
                if len(set(c)) != 1:
                    continue
                f = window_features(P[s:s + n], T[s:s + n])
                f.update(well=well, file=path.name, y=LABELS[c[0]], cls=int(c[0]))
                rows.append(f)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    out = ROOT / "results" / "features.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["well", "cls"]).size().unstack(fill_value=0))
    print("saved", out, len(df), "windows")
