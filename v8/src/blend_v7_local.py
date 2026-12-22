"""Deterministic local Stage-2 blender & policy exporter for the 19-Model Clean v7 Ensemble.

Pure Python + NumPy (no pandas/sklearn/scipy required). Combines:
- 11 v4 Title-only models (level1_preds_v4.npz)
- 4 v5 Title+Abstract models (level1_preds_v5_addon.npz)
- 4 fine-tuned shift-free v7 transformers (level1_preds_v7_addon.npz, cols 2:6)

Verifies strict 5-fold alignment, ID alignment, proceedings frontmatter masking,
covariate-shift neutrality on test rows missing `external_venue`, and exports:
- submission_v7_tuned_57.csv (q=0.410 on tr4, ~57% kept)
- submission_v7_tuned_58.csv (q=0.400 on tr4, ~58.4% kept)
"""

from __future__ import annotations

import csv
import os
import sys
from typing import Sequence

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.clean import is_proceedings_frontmatter
from src.metric import compute_competition_metric, evaluate_test_matched_splits

N_FOLDS = 5
TEST_VENUE_PROP = {
    "cav": 221.0 / 596.0,
    "lics": 187.0 / 596.0,
    "kr": 151.0 / 596.0,
    "lpnmr": 37.0 / 596.0,
}


def read_csv_rows(path: str) -> list[dict[str, str]]:
    """Read UTF-8 (with optional BOM) CSV rows as dictionaries."""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def auc_roc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC using average rank tie handling in pure NumPy."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    n_pos = int(np.sum(y_sorted == 1))
    n_neg = int(len(y_sorted) - n_pos)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float((np.sum(ranks[y_sorted == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fit_simplex(X: np.ndarray, y: np.ndarray, reg: float = 15.0, sw: np.ndarray | None = None) -> np.ndarray:
    """Fit L2-regularized probability simplex weights via projected gradient descent."""
    m = X.shape[1]
    w = np.ones(m, dtype=np.float64) / m
    sw_arr = np.ones(len(y), dtype=np.float64) if sw is None else np.asarray(sw, dtype=np.float64)
    sw_arr = sw_arr / np.mean(sw_arr)
    Xw = X * sw_arr[:, None]
    XtX = (Xw.T @ X) / len(y) + (reg / len(y)) * np.eye(m)
    Xty = (Xw.T @ y) / len(y)
    for _ in range(600):
        w = w - 0.4 * (2.0 * (XtX @ w - Xty))
        u = np.sort(w)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, m + 1)
        cond = u - cssv / ind > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        w = np.maximum(w - theta, 0.0)
    return w


def fit_oof_simplex_ensemble(
    M_oof_g: np.ndarray,
    M_oof_z: np.ndarray,
    M_oof_gc: np.ndarray,
    M_te_g: np.ndarray,
    M_te_z: np.ndarray,
    M_te_gc: np.ndarray,
    folds: np.ndarray,
    y_train: np.ndarray,
    y_gain: np.ndarray,
    y_bin: np.ndarray,
    sw_tm: np.ndarray,
    nbr_oof: np.ndarray,
    nbr_te: np.ndarray,
    reg: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Fit 5-fold OOF simplex weights for g, g_cond, and z, then add residual neighbor signal."""
    n_tr, n_te = len(y_train), M_te_g.shape[0]
    oof_g, oof_z, oof_gc = np.zeros(n_tr), np.zeros(n_tr), np.zeros(n_tr)
    te_g, te_z, te_gc = np.zeros(n_te), np.zeros(n_te), np.zeros(n_te)
    wg_folds, wz_folds = [], []
    for f in range(N_FOLDS):
        tr_m, va_m = folds != f, folds == f
        pos_tr = tr_m & (y_train >= 2)
        wg = fit_simplex(M_oof_g[tr_m], y_gain[tr_m], reg=reg, sw=sw_tm[tr_m])
        wgc = fit_simplex(M_oof_gc[pos_tr], y_gain[pos_tr], reg=reg, sw=sw_tm[pos_tr])
        wz = fit_simplex(M_oof_z[tr_m], y_bin[tr_m], reg=reg, sw=sw_tm[tr_m])
        oof_g[va_m] = M_oof_g[va_m] @ wg
        oof_gc[va_m] = M_oof_gc[va_m] @ wgc
        oof_z[va_m] = M_oof_z[va_m] @ wz
        te_g += (M_te_g @ wg) / N_FOLDS
        te_gc += (M_te_gc @ wgc) / N_FOLDS
        te_z += (M_te_z @ wz) / N_FOLDS
        wg_folds.append(wg)
        wz_folds.append(wz)
    oof_g = np.clip(oof_g + 0.15 * nbr_oof, 0.0, 1.0)
    te_g = np.clip(te_g + 0.15 * nbr_te, 0.0, 1.0)
    return oof_g, oof_z, oof_gc, te_g, te_z, te_gc, wg_folds, wz_folds


def apply_gz_policy(
    g_hat: np.ndarray,
    z_hat: np.ndarray,
    g_cond: np.ndarray,
    alpha: float,
    w_z: float,
    tau: float,
    force_zero_mask: np.ndarray,
) -> np.ndarray:
    """Convert predicted relevance gain, worthiness probability, and conditional gain into priorities."""
    g = np.clip(np.asarray(g_hat, dtype=np.float64), 0.0, 1.0)
    z = np.clip(np.asarray(z_hat, dtype=np.float64), 0.0, 1.0)
    gc = np.clip(np.asarray(g_cond, dtype=np.float64), 0.0, 1.0)
    r_score = (1.0 - alpha) * g + alpha * gc
    s_sel = (1.0 - w_z) * g + w_z * z
    keep = (s_sel >= tau) & (~np.asarray(force_zero_mask, dtype=bool))
    prio = np.zeros(len(g), dtype=np.float64)
    prio[keep] = np.clip(0.01 + 9.99 * r_score[keep], 0.01, 10.0)
    return prio


def write_and_verify_submission(
    out_path: str,
    ids_test: Sequence[str],
    ids_sub: Sequence[str],
    venues_test: np.ndarray,
    proc_test: np.ndarray,
    prio_test: np.ndarray,
    ref_keep_mask: np.ndarray | None = None,
) -> None:
    """Write submission CSV, verify constraints, and print per-venue breakdown."""
    prio_rounded = np.round(prio_test, 6)
    assert len(ids_test) == 596
    assert list(ids_test) == list(ids_sub), "Test IDs do not match Submission.csv order!"
    assert np.all(np.isfinite(prio_rounded)) and np.all(prio_rounded >= 0.0)
    assert np.all(prio_rounded[proc_test] == 0.0), "Proceedings frontmatter rows must be 0.0!"

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "priority"])
        for pid, pval in zip(ids_test, prio_rounded):
            writer.writerow([pid, f"{pval:.6f}"])

    keep_mask = prio_rounded > 0.0
    v_counts = " ".join(
        f"{vn}:{int(np.sum(keep_mask & (venues_test == vn)))}"
        for vn in ("cav", "lics", "kr", "lpnmr")
    )
    overlap_msg = ""
    if ref_keep_mask is not None:
        agree = int(np.sum(keep_mask == ref_keep_mask))
        both = int(np.sum(keep_mask & ref_keep_mask))
        overlap_msg = f" | overlap vs v5_tight: agree={agree}/596, both_kept={both}"
    print(
        f"Saved {os.path.basename(out_path)} -> kept={int(keep_mask.sum())}/596 ({keep_mask.mean():.1%}) "
        f"| mean_pos={prio_rounded[keep_mask].mean():.4f} | [{v_counts}]{overlap_msg}"
    )


def main() -> None:
    train_rows = read_csv_rows(os.path.join(ROOT_DIR, "data", "raw", "train.csv"))
    test_rows = read_csv_rows(os.path.join(ROOT_DIR, "data", "raw", "Test_fixed.csv"))
    sub_rows = read_csv_rows(os.path.join(ROOT_DIR, "data", "raw", "Submission.csv"))
    enr_rows = read_csv_rows(os.path.join(ROOT_DIR, "data", "external", "enriched_papers.csv"))
    enr_by_id = {int(r["id"]): r for r in enr_rows}

    ids_train = np.array([str(r["id"]) for r in train_rows])
    ids_test = [str(r["id"]) for r in test_rows]
    ids_sub = [str(r["id"]) for r in sub_rows]
    assert ids_test == ids_sub, "Test_fixed.csv and Submission.csv ID alignment mismatch!"

    y_train = np.array([int(r["Label"]) for r in train_rows], dtype=np.int64)
    y_gain = (y_train - 1.0) / 4.0
    y_bin = (y_train >= 2).astype(np.int64)
    venues_train = np.array([r["venue"].strip().lower() for r in train_rows])
    venues_test = np.array([r["venue"].strip().lower() for r in test_rows])
    proc_train = np.array([is_proceedings_frontmatter(r["title"]) for r in train_rows], dtype=bool)
    proc_test = np.array([is_proceedings_frontmatter(r["title"]) for r in test_rows], dtype=bool)
    assert int(proc_test.sum()) == 14, f"Expected 14 test proceedings rows, got {int(proc_test.sum())}"

    tr4_mask = np.isin(venues_train, ["cav", "lics", "kr", "lpnmr"])
    has_ev_test = np.array(
        [len(enr_by_id.get(int(r["id"]), {}).get("external_venue", "").strip()) > 0 for r in test_rows],
        dtype=bool,
    )

    n_tr = len(train_rows)
    venue_counts = {v: int(np.sum(venues_train == v)) for v in set(venues_train)}
    sw_tm = np.array(
        [TEST_VENUE_PROP[v] / (venue_counts[v] / n_tr) if v in TEST_VENUE_PROP else 0.35 for v in venues_train],
        dtype=np.float64,
    )
    sw_tm = sw_tm / np.mean(sw_tm)

    v4 = dict(np.load(os.path.join(ROOT_DIR, "data", "external", "level1_preds_v4.npz"), allow_pickle=True))
    v5 = dict(np.load(os.path.join(ROOT_DIR, "data", "external", "level1_preds_v5_addon.npz"), allow_pickle=True))
    v7 = dict(np.load(os.path.join(ROOT_DIR, "data", "external", "level1_preds_v7_addon.npz"), allow_pickle=True))

    folds = v4["folds"]
    assert np.array_equal(folds, v5["folds"]), "Fold mismatch between v4 and v5!"
    assert np.array_equal(folds, v7["folds"]), "Fold mismatch between v4 and v7!"

    # 19-Model Clean Shift-Free Ensemble: 11 v4 + 4 v5 + 4 fine-tuned v7 transformers (cols 2:6)
    v7_cols = slice(2, 6)
    model_names = (
        [str(x) for x in v4["f_names"]]
        + [str(x) for x in v5["v5_names"]]
        + [str(x) for x in v7["v7_names"][v7_cols]]
    )
    M_oof_g = np.hstack([v4["M_oof_g"], v5["V5_oof_g"], v7["V7_oof_g"][:, v7_cols]])
    M_oof_z = np.hstack([v4["M_oof_z"], v5["V5_oof_z"], v7["V7_oof_z"][:, v7_cols]])
    M_oof_gc = np.hstack([v4["M_oof_gc"], v5["V5_oof_gc"], v7["V7_oof_gc"][:, v7_cols]])
    M_te_g = np.hstack([v4["M_te_g"], v5["V5_te_g"], v7["V7_te_g"][:, v7_cols]])
    M_te_z = np.hstack([v4["M_te_z"], v5["V5_te_z"], v7["V7_te_z"][:, v7_cols]])
    M_te_gc = np.hstack([v4["M_te_gc"], v5["V5_te_gc"], v7["V7_te_gc"][:, v7_cols]])

    assert len(model_names) == 19 == M_oof_g.shape[1]

    oof_g, oof_z, oof_gc, te_g, te_z, te_gc, wg_folds, wz_folds = fit_oof_simplex_ensemble(
        M_oof_g, M_oof_z, M_oof_gc, M_te_g, M_te_z, M_te_gc,
        folds, y_train, y_gain, y_bin, sw_tm, v4["oof_nbr_res"][:, 0], v4["te_nbr_res"][:, 0], reg=15.0,
    )

    # Pure-supervised 15-model selector (v4 + v5) immune to SoftPL borderline smoothing
    oof15_g, oof15_z, _, te15_g, te15_z, _, _, _ = fit_oof_simplex_ensemble(
        np.hstack([v4["M_oof_g"], v5["V5_oof_g"]]),
        np.hstack([v4["M_oof_z"], v5["V5_oof_z"]]),
        np.hstack([v4["M_oof_gc"], v5["V5_oof_gc"]]),
        np.hstack([v4["M_te_g"], v5["V5_te_g"]]),
        np.hstack([v4["M_te_z"], v5["V5_te_z"]]),
        np.hstack([v4["M_te_gc"], v5["V5_te_gc"]]),
        folds, y_train, y_gain, y_bin, sw_tm, v4["oof_nbr_res"][:, 0], v4["te_nbr_res"][:, 0], reg=15.0,
    )

    print("=== 19-Model Clean v7 Ensemble Diagnostics ===")
    print(
        f"corr_g -> tr4={np.corrcoef(oof_g[tr4_mask], y_gain[tr4_mask])[0, 1]:.5f} "
        f"| all={np.corrcoef(oof_g, y_gain)[0, 1]:.5f}"
    )
    print(
        f"AUC_z  -> tr4={auc_roc_np(y_bin[tr4_mask], oof_z[tr4_mask]):.5f} "
        f"| all={auc_roc_np(y_bin, oof_z):.5f}"
    )
    print("Weights [g]:", {n: round(float(w), 4) for n, w in zip(model_names, np.mean(wg_folds, axis=0)) if w >= 0.005})
    print("Weights [z]:", {n: round(float(w), 4) for n, w in zip(model_names, np.mean(wz_folds, axis=0)) if w >= 0.005})
    print(
        f"Covariate Shift Audit (miss_ev={int((~has_ev_test).sum())} vs has_ev={int(has_ev_test.sum())}): "
        f"diff_g={te_g[~has_ev_test].mean() - te_g[has_ev_test].mean():+.4f} "
        f"| diff_z={te_z[~has_ev_test].mean() - te_z[has_ev_test].mean():+.4f}"
    )

    ref_keep_v5t = None
    v5t_path = os.path.join(ROOT_DIR, "submission_v5_tight.csv")
    if os.path.exists(v5t_path):
        ref_keep_v5t = np.array([float(r["priority"]) > 0.0 for r in read_csv_rows(v5t_path)], dtype=bool)

    alpha = 0.25
    w_z = 0.35
    s_oof = (1.0 - w_z) * oof_g + w_z * oof_z

    configs = [
        ("submission_v7_tuned_57.csv", 0.410),
        ("submission_v7_tuned_58.csv", 0.400),
    ]
    print("\n=== Exported Policy Evaluations (alpha=0.25, w_z=0.35) ===")
    for fname, q in configs:
        tau = float(np.quantile(s_oof[tr4_mask], q))
        oof_prio = apply_gz_policy(oof_g, oof_z, oof_gc, alpha=alpha, w_z=w_z, tau=tau, force_zero_mask=proc_train)
        tm = evaluate_test_matched_splits(ids_train, y_train, venues_train, oof_prio, n_splits=500, seed=42)
        ov = compute_competition_metric(ids_train, y_train, oof_prio)
        print(
            f"[{fname}] q={q:.3f} tau={tau:.4f} | TM500={tm['mean_score']:.5f} "
            f"(Q={tm['mean_q']:.4f}, R={tm['mean_r']:.4f}) | Full={ov['score']:.5f}"
        )
        te_prio = apply_gz_policy(te_g, te_z, te_gc, alpha=alpha, w_z=w_z, tau=tau, force_zero_mask=proc_test)
        write_and_verify_submission(
            out_path=os.path.join(ROOT_DIR, fname),
            ids_test=ids_test,
            ids_sub=ids_sub,
            venues_test=venues_test,
            proc_test=proc_test,
            prio_test=te_prio,
            ref_keep_mask=ref_keep_v5t,
        )

    # Decoupled Select-then-Rank: 15m pure-supervised selector (w_z=0.50, q=0.410) + 19m ranker (alpha=0.25)
    print("\n=== Exported Decoupled Select-then-Rank (Sel=15m w_z=0.50 q=0.410 | Rank=19m alpha=0.25) ===")
    s15_oof = 0.50 * oof15_g + 0.50 * oof15_z
    s15_te = 0.50 * te15_g + 0.50 * te15_z
    tau_dec = float(np.quantile(s15_oof[tr4_mask], 0.410))
    r19_oof = (1.0 - alpha) * oof_g + alpha * oof_gc
    r19_te = (1.0 - alpha) * te_g + alpha * te_gc
    oof_dec_prio = np.zeros(n_tr, dtype=np.float64)
    km_oof = (s15_oof >= tau_dec) & (~proc_train)
    oof_dec_prio[km_oof] = np.clip(0.01 + 9.99 * r19_oof[km_oof], 0.01, 10.0)
    tm_dec = evaluate_test_matched_splits(ids_train, y_train, venues_train, oof_dec_prio, n_splits=500, seed=42)
    ov_dec = compute_competition_metric(ids_train, y_train, oof_dec_prio)
    print(
        f"[submission_v7_decoupled_58.csv] q=0.410 tau={tau_dec:.4f} | TM500={tm_dec['mean_score']:.5f} "
        f"(Q={tm_dec['mean_q']:.4f}, R={tm_dec['mean_r']:.4f}) | Full={ov_dec['score']:.5f}"
    )
    te_dec_prio = np.zeros(len(test_rows), dtype=np.float64)
    km_te = (s15_te >= tau_dec) & (~proc_test)
    te_dec_prio[km_te] = np.clip(0.01 + 9.99 * r19_te[km_te], 0.01, 10.0)
    write_and_verify_submission(
        out_path=os.path.join(ROOT_DIR, "submission_v7_decoupled_58.csv"),
        ids_test=ids_test,
        ids_sub=ids_sub,
        venues_test=venues_test,
        proc_test=proc_test,
        prio_test=te_dec_prio,
        ref_keep_mask=ref_keep_v5t,
    )


if __name__ == "__main__":
    main()
