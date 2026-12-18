"""Stage 1: compare normal operation, flow instability and severe slugging
on the same real well (WELL-00001) from the Petrobras 3W dataset (CC BY 4.0).

Run:  python explore.py      (or F5 in Spyder)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
WELL = "WELL-00001"
CLASSES = {0: "Normal", 4: "Flow instability", 3: "Severe slugging"}
COLORS = {0: "#2e7d32", 4: "#ef6c00", 3: "#c62828"}
SENSOR = "P-TPT"


def pick_instance(label):
    """Return the longest recording of this class with a working sensor."""
    best = None
    for path in sorted((ROOT / "data" / str(label)).glob(f"{WELL}_*.parquet")):
        s = pd.read_parquet(path, columns=[SENSOR])[SENSOR].dropna()
        if s.nunique() > 10 and (best is None or len(s) > len(best[1])):
            best = (path.name, s)
    if best is None:
        raise RuntimeError(f"No usable {SENSOR} recording for class {label}")
    return best


fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for ax, (label, title) in zip(axes, CLASSES.items()):
    name, s = pick_instance(label)
    s = s.iloc[: 6 * 3600]  # at most 6 hours
    hours = (s.index - s.index[0]).total_seconds() / 3600
    bar = s.values / 1e5
    ax.plot(hours, bar, color=COLORS[label], lw=0.9)
    ax.set_title(f"{title}   (swing: {bar.max() - bar.min():.1f} bar)", loc="left")
    ax.set_ylabel(f"{SENSOR} [bar]")
    ax.grid(alpha=0.3)
    print(f"{title:17s} {name}  {len(s) / 3600:5.1f} h   "
          f"min {bar.min():7.1f}   max {bar.max():7.1f} bar")

axes[-1].set_xlabel("Time [hours]")
fig.suptitle(f"Petrobras 3W - same offshore well ({WELL}), three conditions")
fig.tight_layout()
out = ROOT / "results" / "three_conditions.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=130)
print(f"Saved: {out}")
plt.show()
