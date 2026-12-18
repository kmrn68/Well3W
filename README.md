# Well3W - detecting oscillating flow in offshore oil wells

A small, honest machine-learning project on **real offshore-well data** from Petrobras' public
[3W dataset](https://github.com/petrobras/3W). It tells *normal* operation apart from
**severe slugging** and **flow instability** - the two oscillating-flow conditions that hurt
production and stress equipment - using only the subsea Xmas-tree pressure and temperature
sensors (`P-TPT`, `T-TPT`).

![Same well, three conditions](results/three_conditions.png)

*One real well (WELL-00001) in three conditions. Severe slugging and flow instability show the
slow, repeating pressure swings (period about one hour) typical of a limit cycle.*

## What it does

1. `features.py` cuts each recording into one-hour windows and computes shape features:
   oscillation amplitude, share of spectral power at 10-90 min periods, autocorrelation peak, ...
2. `train_model.py` trains a random forest and evaluates it **leave-one-well-out**: train on 8
   wells, test on the 9th, which the model has never seen.
3. `dashboard.py` is a Streamlit app: pick a recording, see the pressure and the model's
   window-by-window probability of oscillation.
4. `deep_model.py` tries a deep-learning alternative (1D-CNN in PyTorch) on the same task
   and the same test - see the next section for how that went.

## Results (never-seen wells)

| Model | Balanced accuracy | Oscillation detected | False alarms on normal |
|---|---|---|---|
| **Random forest** | **0.76** | 69% | 16% |
| Logistic regression | 0.72 | 70% | 26% |
| Baseline (threshold on pressure std) | 0.56 | 64% | 52% |

![Per-well results](results/model_results.png)

## Deep learning attempt: the 1D-CNN loses

I also trained a small 1D-CNN (PyTorch) directly on the raw one-hour windows, with the same
leave-one-well-out protocol and an ensemble of 3 seeds. Two variants: **raw** (windows scaled by
a global constant) and **shape** (each window divided by its own std, amplitude fed in separately).

| Model | Balanced accuracy | AUC | Oscillation detected | False alarms |
|---|---|---|---|---|
| Random forest (same run) | **0.76** | **0.82** | **70%** | 18% |
| 1D-CNN, raw | 0.54 | 0.57 | 33% | 25% |
| 1D-CNN, shape | 0.46 | 0.43 | 13% | 20% |

![RF vs CNN per well](results/deep_vs_rf_raw.png)

Why I think it loses: with 9 wells the network latches onto well-specific details instead of the
physics, while the hand-made spectral features (power at 10-90 min periods, autocorrelation) encode
what a limit cycle actually looks like. Caveats: only two variants, no hyperparameter search, and
the test wells were used to compare the two variants, so these CNN numbers are not a clean
estimate; more wells or other 3W event classes could change the picture. The random forest was
re-run for this table in a different environment (newer scikit-learn), hence tiny differences from the
table above (balanced accuracy is the same).

## Limitations - please read

- **Only 9 wells have usable data.** Each well behaves differently, so results vary a lot
  between wells: severe slugging in WELL-00014 is caught 81% of the time, but the normal
  operation of WELL-00004 and WELL-00019 is mostly flagged as oscillating (false alarms 88% and 99%).
- **Severe slugging is nearly one well:** 31 of its 32 real recordings come from WELL-00014.
  A random train/test split would report about 99% accuracy while only memorising that well.
  That is why the evaluation is leave-one-well-out. Severe slugging and flow instability are
  merged into one "oscillating" class for the same reason.
- The downhole gauge (`P-PDG`) is empty in most recordings, so the model does not use it.
- Features are hand-made and the model is simple on purpose; this is a baseline, not a
  production alarm system. Other 3W event types (hydrate, scaling, ...) are not covered.

## Run it

```bash
pip install -r requirements.txt
python download_data.py          # ~400 MB from the Petrobras repo, needs git
python features.py               # -> results/features.csv
python train_model.py            # -> metrics and results/model_results.png
python deep_model.py --build     # optional: raw windows for the CNN
python deep_model.py --train --variant shape   # needs PyTorch (pip install torch)
streamlit run dashboard.py
```

`explore.py` redraws the figure above.

## Data and license

Data: [Petrobras 3W dataset](https://github.com/petrobras/3W), CC BY 4.0 - see that repository
for the dataset papers to cite. This repository does not redistribute the data. Code: MIT.
