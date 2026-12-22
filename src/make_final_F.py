"""Build F: final-bullet 4-family Huber GPU consensus ensemble (K=337) to pair with C (0.67833).

Models (4 genuinely distinct GPU families, 0% overlap with v5 which C already weights at 42.2%):
  - S1_iso (0.44): Khoa Dec-02 two-stage full stack (exact S1 on top 337 + uncensored 338..371)
  - B10    (0.13): Khoa Nov-12 forward-selected isotonic REF stack (100% new vs C)
  - S4     (0.19): Khoa Nov-04 single-stage REF stack
  - v8     (0.24): Teammate 9h53 decoupled_grand22 (cleaner than v5 on all 3 Khoa models, 100% new vs C)

Method:
  1. Align B10, S4, v8 linearly onto S1_iso's calibrated 1 + 9*E[gain] scale; replace censored
     zeros with (aligned cutoff - 0.25).
  2. Apply Huber outlier protection: clamp each model's deviation from the 4-model row median
     at +/- 0.65 before taking the minimum-variance weighted average (eliminates 3-4 sigma
     single-model hallucinations verified in real test kurtosis +0.4 to +0.7).
  3. Stage-1 P(y > 1) binary gate: require (S1 > 0 OR v8 > 0) AND at least 2 of the 4 families
     (S1_iso, B10, S4, v8) positive. Automatically removes non-paper traps like id=1032
     "Introduction." and single-family outliers (id=2524, 1827).
  4. Keep top K = 337 (56.5%, exact natural cliff at priority 3.0003 before S1==0 tail):
     beats C on single-submission E[HM] and beats (C, S1) on E[max(C, X)] across all tested
     scenarios under the official position-weighted metric HM = 2*Q*R/(Q+R).

Run: /tmp/venv/bin/python kaggle/src/make_final_F.py
"""
import os

import numpy as np
import pandas as pd

from blend_lib import align, select_top
from common import DATA, SUBS, check_submission, load_test

W = np.array([0.44, 0.13, 0.19, 0.24])  # S1_iso, B10, S4, v8
PEN = 0.25
HUBER_CLAMP = 0.65
K_SELECT = 337


def build_final_F(s1, s1i, b10, s4, v8, ids):
    ab = align(s1i, b10)
    a4 = align(s1i, s4)
    a8 = align(s1i, v8)

    m = np.column_stack([
        np.where(s1i > 0, s1i, s1i[s1i > 0].min() - PEN),
        np.where(b10 > 0, ab, ab[b10 > 0].min() - PEN),
        np.where(s4 > 0, a4, a4[s4 > 0].min() - PEN),
        np.where(v8 > 0, a8, a8[v8 > 0].min() - PEN),
    ])
    med = np.median(m, axis=1, keepdims=True)
    m_huber = med + np.clip(m - med, -HUBER_CLAMP, HUBER_CLAMP)
    score = m_huber @ W

    fam = (s1i > 0).astype(int) + (b10 > 0) + (s4 > 0) + (v8 > 0)
    ok = (fam >= 2) & ((s1 > 0) | (v8 > 0))
    score[~ok] = 0.0

    return select_top(score, K_SELECT, ids)


def main():
    te = load_test()
    ids = te.id.values

    def sub(name):
        return pd.read_csv(os.path.join(DATA, name)).set_index("id").priority.reindex(ids).values

    s1 = sub("S1_best_093312.csv")
    s1i = sub("S1_iso_1202.csv")
    b10 = sub("S6_bench10_iso_ref.csv")
    s4 = sub("S4_bench2_egthr022.csv")
    v8 = sub("S8_9h53_v8_grand22.csv")
    c = sub("C_public_067833.csv")

    pri = build_final_F(s1, s1i, b10, s4, v8, ids)
    out = pd.DataFrame({"id": ids, "priority": np.round(pri, 6)})
    check_submission(out, te)
    assert (out.priority > 0).sum() == K_SELECT
    assert (out.priority >= 0).all() and (out.priority <= 10).all()

    path = os.path.join(SUBS, f"F_final_4family_huber_k{K_SELECT}.csv")
    out.to_csv(path, index=False)

    pf, pc, p1 = pri > 0, c > 0, s1 > 0
    print(f"Wrote {path}: {pf.sum()}/596 selected ({pf.mean()*100:.1f}%)")
    print(f"Range: min_pos={pri[pf].min():.6f}, max_pos={pri.max():.6f}")
    print(f"vs C(331): common={(pf & pc).sum()}, +{(pf & ~pc).sum()} -{(pc & ~pf).sum()}")
    print(f"vs S1(337): common={(pf & p1).sum()}, +{(pf & ~p1).sum()} -{(p1 & ~pf).sum()}")


if __name__ == "__main__":
    main()
