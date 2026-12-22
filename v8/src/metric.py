"""Official Assignment Data Mining - 261 evaluation metric and decoupled policy optimizer."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

DEFAULT_TEST_VENUE_COUNTS: Dict[str, int] = {
    "cav": 221,
    "lics": 187,
    "kr": 151,
    "lpnmr": 37,
}
DEFAULT_SPLIT_COUNTS_298: Dict[str, int] = {
    "cav": 111,
    "lics": 94,
    "kr": 75,
    "lpnmr": 18,
}
GAIN_WEIGHTS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def compute_competition_metric(
    ids: Sequence,
    y_true: Sequence[int],
    priorities: Sequence[float],
) -> Dict[str, float]:
    """Compute exact competition Relevance (Q), Coverage (R), and Harmonic Mean Score."""
    ids_list = [str(x) for x in ids]
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(priorities, dtype=np.float64)

    if not (len(ids_list) == len(y_arr) == len(p_arr)):
        raise ValueError("ids, y_true, and priorities must have the same length.")
    if not np.all(np.isfinite(p_arr)):
        raise ValueError("All priorities must be finite.")
    if np.any(p_arr < 0.0):
        raise ValueError("All priorities must be nonnegative.")

    total_worthwhile = int(np.sum(y_arr >= 2))
    rec_indices = [i for i, p in enumerate(p_arr) if p > 0.0]
    m = len(rec_indices)

    if m == 0:
        return {
            "score": 0.0,
            "relevance": 0.0,
            "coverage": 0.0,
            "n_recommended": 0,
            "n_total": len(y_arr),
        }

    # Sort descending by priority, breaking ties by ascending paper ID treated as text.
    rec_indices.sort(key=lambda i: (-p_arr[i], ids_list[i]))

    ranks = np.arange(1, m + 1, dtype=np.float64)
    weights = 1.0 / np.log2(ranks + 1.0)
    ordered_y = y_arr[rec_indices]
    gains = (ordered_y.astype(np.float64) - 1.0) / 4.0

    q = float(np.sum(weights * gains) / np.sum(weights))
    r = float(np.sum(ordered_y >= 2) / total_worthwhile) if total_worthwhile > 0 else 0.0
    score = (2.0 * q * r / (q + r)) if (q > 0.0 and r > 0.0) else 0.0

    return {
        "score": float(score),
        "relevance": q,
        "coverage": r,
        "n_recommended": m,
        "n_total": int(len(y_arr)),
    }


def _allocate_split_counts(
    venue_counts: Dict[str, int],
    split_size: int,
    available_by_venue: Dict[str, int],
) -> Dict[str, int]:
    """Allocate target per-venue sample counts summing to split_size (or max available)."""
    if venue_counts == DEFAULT_TEST_VENUE_COUNTS and split_size == 298:
        alloc = dict(DEFAULT_SPLIT_COUNTS_298)
    else:
        total = sum(venue_counts.values())
        raw = {v: (c * split_size / total) for v, c in venue_counts.items()}
        alloc = {v: int(math.floor(x)) for v, x in raw.items()}
        rem = split_size - sum(alloc.values())
        order = sorted(raw.keys(), key=lambda v: -(raw[v] - alloc[v]))
        for v in order[:rem]:
            alloc[v] += 1

    return {v: min(cnt, available_by_venue.get(v, 0)) for v, cnt in alloc.items() if available_by_venue.get(v, 0) > 0}


def evaluate_test_matched_splits(
    ids: Sequence,
    y_true: Sequence[int],
    venues: Sequence[str],
    priorities: Sequence[float],
    test_venue_counts: Optional[Dict[str, int]] = None,
    n_splits: int = 200,
    split_size: int = 298,
    seed: int = 42,
) -> Dict[str, float]:
    """Simulate 298-paper Private/Public splits matching test venue proportions."""
    if test_venue_counts is None:
        test_venue_counts = DEFAULT_TEST_VENUE_COUNTS

    ids_arr = np.asarray([str(x) for x in ids])
    y_arr = np.asarray(y_true, dtype=np.int64)
    v_arr = np.asarray([str(v).strip().lower() for v in venues])
    p_arr = np.asarray(priorities, dtype=np.float64)

    venue_indices = {v: np.where(v_arr == v)[0] for v in test_venue_counts}
    available = {v: len(idx) for v, idx in venue_indices.items()}
    alloc = _allocate_split_counts(test_venue_counts, split_size, available)
    if not alloc:
        raise ValueError("No samples match target test venues for split evaluation.")

    rng = np.random.default_rng(seed)
    scores = np.empty(n_splits, dtype=np.float64)
    relevances = np.empty(n_splits, dtype=np.float64)
    coverages = np.empty(n_splits, dtype=np.float64)

    for s in range(n_splits):
        chosen = np.concatenate(
            [rng.choice(venue_indices[v], size=cnt, replace=False) for v, cnt in alloc.items()]
        )
        res = compute_competition_metric(ids_arr[chosen], y_arr[chosen], p_arr[chosen])
        scores[s] = res["score"]
        relevances[s] = res["relevance"]
        coverages[s] = res["coverage"]

    return {
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "mean_q": float(np.mean(relevances)),
        "mean_r": float(np.mean(coverages)),
        "p10_score": float(np.percentile(scores, 10)),
        "p90_score": float(np.percentile(scores, 90)),
    }


def apply_decoupled_policy(
    probs_5class: np.ndarray,
    lam: float,
    tau: float,
    force_zero_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rank by expected gain g_hat; filter by s_sel = g_hat + lam * P(y >= 2) >= tau."""
    probs = np.asarray(probs_5class, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 5:
        raise ValueError("probs_5class must have shape (N, 5).")

    g_hat = probs @ GAIN_WEIGHTS
    z_hat = 1.0 - probs[:, 0]
    s_sel = g_hat + lam * z_hat

    keep = s_sel >= tau
    if force_zero_mask is not None:
        keep = keep & (~np.asarray(force_zero_mask, dtype=bool))

    priorities = np.zeros(len(probs), dtype=np.float64)
    priorities[keep] = np.clip(0.01 + 9.99 * g_hat[keep], 0.01, 10.0)
    return priorities


def optimize_decoupled_policy(
    ids: Sequence,
    y_true: Sequence[int],
    venues: Sequence[str],
    probs_5class: np.ndarray,
    force_zero_mask: Optional[np.ndarray] = None,
    n_splits: int = 100,
    seed: int = 42,
    lambdas: Iterable[float] = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5),
) -> Dict[str, float]:
    """Grid search (lam, tau) to maximize test-matched 298-split harmonic mean score."""
    probs = np.asarray(probs_5class, dtype=np.float64)
    g_hat = probs @ GAIN_WEIGHTS
    z_hat = 1.0 - probs[:, 0]

    best: Optional[Dict[str, float]] = None
    quantiles = np.linspace(0.05, 0.65, 25)

    for lam in lambdas:
        s_sel = g_hat + lam * z_hat
        # Evaluate candidate thresholds at quantiles of s_sel (plus 0.0 for keep-all).
        taus = np.unique(np.concatenate([[0.0], np.quantile(s_sel, quantiles)]))
        for tau in taus:
            prio = apply_decoupled_policy(probs, float(lam), float(tau), force_zero_mask)
            stats = evaluate_test_matched_splits(
                ids, y_true, venues, prio, n_splits=n_splits, seed=seed
            )
            if best is None or stats["mean_score"] > best["mean_score"]:
                best = {
                    "lam": float(lam),
                    "tau": float(tau),
                    "mean_score": stats["mean_score"],
                    "std_score": stats["std_score"],
                    "mean_q": stats["mean_q"],
                    "mean_r": stats["mean_r"],
                    "keep_rate": float(np.mean(prio > 0.0)),
                }
    assert best is not None
    return best


def nested_oof_evaluate(
    folds: Sequence[int],
    ids: Sequence,
    y_true: Sequence[int],
    venues: Sequence[str],
    probs_5class: np.ndarray,
    force_zero_mask: Optional[np.ndarray] = None,
    n_splits_inner: int = 60,
    n_splits_outer: int = 200,
    seed: int = 42,
) -> Dict[str, object]:
    """Tune (lam, tau) strictly on 4 training folds and evaluate on the held-out fold."""
    fold_arr = np.asarray(folds)
    ids_arr = np.asarray([str(x) for x in ids])
    y_arr = np.asarray(y_true, dtype=np.int64)
    v_arr = np.asarray([str(v).strip().lower() for v in venues])
    probs = np.asarray(probs_5class, dtype=np.float64)
    fz = np.asarray(force_zero_mask, dtype=bool) if force_zero_mask is not None else np.zeros(len(y_arr), dtype=bool)

    oof_priorities = np.zeros(len(y_arr), dtype=np.float64)
    fold_params = []

    for f in np.unique(fold_arr):
        tr_mask = fold_arr != f
        va_mask = fold_arr == f
        opt = optimize_decoupled_policy(
            ids_arr[tr_mask],
            y_arr[tr_mask],
            v_arr[tr_mask],
            probs[tr_mask],
            force_zero_mask=fz[tr_mask],
            n_splits=n_splits_inner,
            seed=seed,
        )
        oof_priorities[va_mask] = apply_decoupled_policy(
            probs[va_mask], opt["lam"], opt["tau"], force_zero_mask=fz[va_mask]
        )
        fold_params.append({"fold": int(f), "lam": opt["lam"], "tau": opt["tau"]})

    cv_stats = evaluate_test_matched_splits(
        ids_arr, y_arr, v_arr, oof_priorities, n_splits=n_splits_outer, seed=seed
    )
    overall = compute_competition_metric(ids_arr, y_arr, oof_priorities)
    return {
        "test_matched": cv_stats,
        "overall_oof": overall,
        "fold_params": fold_params,
        "oof_priorities": oof_priorities,
    }
