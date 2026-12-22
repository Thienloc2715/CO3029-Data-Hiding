"""Shared GPU-only blending utilities (pure numpy/scipy).

All inputs are priority arrays on the 1 + 9*E[gain] scale, with 0 meaning "not selected"
(a censored value below that model's own cutoff).
"""
import numpy as np
from scipy.stats import norm


def align(ref, x):
    """Linear map of x onto ref's priority scale, fitted on papers both models selected."""
    m = (ref > 0) & (x > 0)
    b, a = np.polyfit(x[m], ref[m], 1)
    return np.where(x > 0, a + b * x, 0.0)


def impute_censored(models):
    """Replace censored zeros by E[value | observed models, value < own cutoff].

    Regressions are fitted on papers every model selected; the conditional mean is then
    truncated at the model's minimum positive value (its cutoff). Papers no model
    selected stay at 0 and can never be chosen.
    """
    M = np.column_stack(models).astype(float)
    n, k = M.shape
    pos = M > 0
    common = pos.all(1)
    thr = np.array([M[pos[:, j], j].min() for j in range(k)])
    out = M.copy()
    cache = {}
    for i in range(n):
        obs = tuple(np.where(pos[i])[0])
        if not obs or len(obs) == k:
            continue
        for j in range(k):
            if pos[i, j]:
                continue
            key = (j, obs)
            if key not in cache:
                X = np.c_[np.ones(common.sum()), M[common][:, list(obs)]]
                beta, *_ = np.linalg.lstsq(X, M[common, j], rcond=None)
                sd = (M[common, j] - X @ beta).std()
                cache[key] = (beta, sd)
            beta, sd = cache[key]
            mu = beta[0] + M[i, list(obs)] @ beta[1:]
            a = (thr[j] - mu) / sd
            out[i, j] = mu - sd * norm.pdf(a) / max(norm.cdf(a), 1e-12)
    out[~pos.any(1)] = 0.0
    return out


def select_top(score, k, ids=None):
    """Keep the top-k positive scores (stable tie-break by id) with strictly unique priorities."""
    order = np.lexsort((np.asarray(ids if ids is not None else np.arange(len(score))).astype(str), -score))
    order = [i for i in order if score[i] > 0][:k]
    out = np.zeros(len(score))
    prev = np.inf
    for i in order:
        v = round(float(score[i]), 6)
        if v >= prev:
            v = round(prev - 1e-6, 6)
        out[i] = v
        prev = v
    return out


def consensus_blend_D(s1, s3, s4, w=(0.36, 0.22, 0.42), k=339, ids=None, s2=None, min_votes=1):
    """H2-optimal hedge: imputed linear pool of S1, S3, S4 (no S2 residual).

    With s2 and min_votes=2, only papers selected by at least two of S1-S4 are eligible.
    S1's zeros come from its mix rule (0.75*E[gain] + 0.25*P(y>1) > 0.31), so on test they are
    2.3x more frequent among S4-selected papers than a pure-threshold Gaussian predicts;
    imputing them for single-vote papers is therefore too optimistic.
    """
    a3, a4 = align(s1, s3), align(s1, s4)
    V = impute_censored([s1, a3, a4])
    score = V @ np.asarray(w, float)
    score[V.sum(1) == 0] = 0.0
    if min_votes > 1:
        votes = (s1 > 0).astype(int) + (s3 > 0) + (s4 > 0) + ((s2 > 0) if s2 is not None else 0)
        score[votes < min_votes] = 0.0
    return select_top(score, k, ids), score


def team_blend_C(s1, s2, s3, s4, ids=None, k=331, lam=0.60, w4=0.20, pen=0.25, clamp=0.65):
    """Re-implementation of the submitted C file (public 0.67833) for simulation use."""
    a2, a3, a4 = align(s1, s2), align(s1, s3), align(s1, s4)
    thr = [s1[s1 > 0].min(), a2[s2 > 0].min(), a3[s3 > 0].min(), a4[s4 > 0].min()]
    v1 = np.where(s1 > 0, s1, thr[0] - pen)
    v2 = np.where(s2 > 0, a2, thr[1] - pen)
    v3 = np.where(s3 > 0, a3, thr[2] - pen)
    v4 = np.where(s4 > 0, a4, thr[3] - pen)
    both = (s1 > 0) & (s2 > 0)
    amp = v2 + lam * np.clip(v2 - v1, -clamp, clamp)
    score = np.where(both, (1 - w4) * amp + w4 * v4, 0.20 * v1 + 0.55 * v2 + 0.08 * v3 + 0.17 * v4)
    score[(s1 == 0) & (s2 == 0)] = 0.0
    return select_top(score, k, ids), score
