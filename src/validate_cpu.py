"""CPU validation study (classification: multinomial logistic regression on TF-IDF + metadata).

Used for: baseline comparison, noise estimates, selection-size sensitivity and the
id-order leakage check reported in NOTES.md. Run: python3 kaggle/src/validate_cpu.py
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold

from common import GAINS, load_test, load_train, score_split
from cpu_model import build, fit_predict

warnings.filterwarnings("ignore")
SEED = 42
tr, te = load_train(), load_test()
X, _, y, sw, groups = build(tr, te)
NTR = len(tr)

oof = np.zeros((NTR, 5))
cv = StratifiedGroupKFold(7, shuffle=True, random_state=SEED)
for a, b in cv.split(X, tr.venue + "_" + tr.Label.astype(str), groups):
    oof[b] = fit_predict(X[a], y[a], sw[a], X[b])
eg = oof @ GAINS

# Test-like evaluation splits: non-ICLP papers, venue mix of one hidden half of the test set.
mix = (te.venue.value_counts() / 2).round().astype(int).to_dict()
pools = {v: np.where(tr.venue.values == v)[0] for v in mix}
rng = np.random.default_rng(2026)
splits = [np.concatenate([rng.choice(pools[v], c, replace=False) for v, c in mix.items()]) for _ in range(400)]
ni = tr.venue.values != "iclp"
prior = pd.Series(y > 1).groupby(tr.venue.values).transform("mean").values

print("split venue mix:", mix)
for name, s in [("cpu_logreg_eg", eg), ("venue_prior", prior + 1e-6 * eg)]:
    for frac in (0.5, 0.565, 0.6, 0.65, 0.7, 1.0):
        thr = np.quantile(s[ni], 1 - frac) if frac < 1 else -1
        pri = np.where(s > thr, 1 + 9 * s, 0)
        res = np.array([score_split(tr.id.values[i], pri[i], y[i]) for i in splits])
        print(f"{name:14s} frac={frac:.3f} HM={res[:, 0].mean():.4f} Q={res[:, 1].mean():.4f} "
              f"R={res[:, 2].mean():.4f} sd={res[:, 0].std():.4f}")

# Id-order neighbour signal (cell 29 of the GPU notebook): raw vs. beyond the text model.
nb = np.zeros(NTR)
for _, g in tr.groupby("venue"):
    idx, ids = g.index.values, g.id.values
    for i, r in enumerate(idx):
        d = np.abs(ids - ids[i]).astype(float)
        d[i] = np.inf
        nb[r] = y[idx[np.argsort(d)[:8]]].mean()
resid = y[ni] - np.poly1d(np.polyfit(eg[ni], y[ni], 1))(eg[ni])
print("id-neighbour spearman raw:", round(spearmanr(nb[ni], y[ni])[0], 3),
      "| after text model:", round(spearmanr(resid, nb[ni])[0], 3))
