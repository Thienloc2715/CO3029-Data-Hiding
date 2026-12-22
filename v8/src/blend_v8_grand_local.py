"""Deterministic local Grand Blender & policy exporter for v4 + v5 + v7 + v8.

Pure Python + NumPy (reusing verified helpers from src.blend_v7_local, src.clean, src.metric).
Combines all 4 generations while pruning noisy/drifted level-1 models:
- v4: all 11 Title-only models
- v5: all 4 Title+Abstract models
- v7: cols 2:6 (4 clean shift-free fine-tuned models)
- v8: cols [0, 2, 4] (v8_Title_MultiLLM_Hybrid, v8_RoBERTa_Large_Title_AWP, v8_Qwen25_7B_Title_QLoRA)
      dropping v8_SciNCL fold drift and weaker v8_DeBERTa_v3_Large.

Exports:
- submission_v8_decoupled_grand22.csv (15m pure-supervised selection q=0.410 + 22m Grand ranking)
- submission_v8_qwen7b_16m_tight.csv (16m v4+v5+Qwen2.5-7B end-to-end q=0.415)
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.blend_v7_local import (
    TEST_VENUE_PROP,
    auc_roc_np,
    fit_oof_simplex_ensemble,
    read_csv_rows,
    write_and_verify_submission,
)
from src.clean import is_proceedings_frontmatter
from src.metric import compute_competition_metric, evaluate_test_matched_splits


def report_and_export(
    label: str,
    out_filename: str,
    s_oof: np.ndarray,
    s_te: np.ndarray,
    r_oof: np.ndarray,
    r_te: np.ndarray,
    q: float,
    tr4_mask: np.ndarray,
    ids_train: np.ndarray,
    y_train: np.ndarray,
    venues_train: np.ndarray,
    proc_train: np.ndarray,
    ids_test: list[str],
    ids_sub: list[str],
    venues_test: np.ndarray,
    proc_test: np.ndarray,
    ref_keep_v5t: np.ndarray | None,
) -> tuple[float, float, int]:
    """Evaluate 500-split TM298 + Full OOF at quantile `q`, export CSV, and return stats."""
    tau = float(np.quantile(s_oof[tr4_mask], q))
    oof_prio = np.zeros(len(y_train), dtype=np.float64)
    km_tr = (s_oof >= tau) & (~proc_train)
    oof_prio[km_tr] = np.clip(0.01 + 9.99 * r_oof[km_tr], 0.01, 10.0)
    tm = evaluate_test_matched_splits(ids_train, y_train, venues_train, oof_prio, n_splits=500, seed=42)
    ov = compute_competition_metric(ids_train, y_train, oof_prio)
    print(
        f"[{label} -> {out_filename}] q={q:.3f} tau={tau:.4f} | "
        f"TM500={tm['mean_score']:.5f} (Q={tm['mean_q']:.4f}, R={tm['mean_r']:.4f}) | Full={ov['score']:.5f}"
    )

    te_prio = np.zeros(len(ids_test), dtype=np.float64)
    km_te = (s_te >= tau) & (~proc_test)
    te_prio[km_te] = np.clip(0.01 + 9.99 * r_te[km_te], 0.01, 10.0)
    write_and_verify_submission(
        out_path=os.path.join(ROOT_DIR, "..", "generated", out_filename),
        ids_test=ids_test,
        ids_sub=ids_sub,
        venues_test=venues_test,
        proc_test=proc_test,
        prio_test=te_prio,
        ref_keep_mask=ref_keep_v5t,
    )
    return float(tm["mean_score"]), float(ov["score"]), int(km_te.sum())


def main() -> None:
    import hashlib
    from pathlib import Path
    root = Path(ROOT_DIR).parent
    (root / "generated").mkdir(exist_ok=True)
    for line in (root / "audit/source_sha256.txt").read_text().splitlines():
        digest, name = line.split()
        if name != "Test.csv" and hashlib.sha256((root/"data"/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected input or row order: " + name)
    train_rows = read_csv_rows(os.path.join(ROOT_DIR, "..", "data", "train.csv"))
    test_rows = read_csv_rows(os.path.join(ROOT_DIR, "features", "test_flags.csv"))
    sub_rows = read_csv_rows(os.path.join(ROOT_DIR, "..", "data", "Submission.csv"))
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
    proc_test = np.array([bool(int(r["front"])) for r in test_rows], dtype=bool)
    assert int(proc_test.sum()) == 14

    tr4_mask = np.isin(venues_train, ["cav", "lics", "kr", "lpnmr"])
    has_ev_test = np.array([bool(int(r["external_venue"])) for r in test_rows])
    n_tr = len(train_rows)
    venue_counts = {v: int(np.sum(venues_train == v)) for v in set(venues_train)}
    sw_tm = np.array(
        [TEST_VENUE_PROP[v] / (venue_counts[v] / n_tr) if v in TEST_VENUE_PROP else 0.35 for v in venues_train],
        dtype=np.float64,
    )
    sw_tm = sw_tm / np.mean(sw_tm)

    v4 = np.load(os.path.join(ROOT_DIR, "features", "level1_preds_v4.npz"), allow_pickle=False)
    v5 = np.load(os.path.join(ROOT_DIR, "features", "level1_preds_v5_addon.npz"), allow_pickle=False)
    v7 = np.load(os.path.join(ROOT_DIR, "features", "level1_preds_v7_addon.npz"), allow_pickle=False)
    v8 = np.load(os.path.join(ROOT_DIR, "features", "level1_preds_v8_addon.npz"), allow_pickle=False)

    folds = v4["folds"]
    assert np.array_equal(folds, v5["folds"])
    assert np.array_equal(folds, v7["folds"])
    assert np.array_equal(folds, v8["folds"])

    nbr_oof = v4["oof_nbr_res"][:, 0]
    nbr_te = v4["te_nbr_res"][:, 0]

    # 1. Pure-supervised 15m selector (v4 + v5)
    oof15_g, oof15_z, _, te15_g, te15_z, _, _, _ = fit_oof_simplex_ensemble(
        np.hstack([v4["M_oof_g"], v5["V5_oof_g"]]),
        np.hstack([v4["M_oof_z"], v5["V5_oof_z"]]),
        np.hstack([v4["M_oof_gc"], v5["V5_oof_gc"]]),
        np.hstack([v4["M_te_g"], v5["V5_te_g"]]),
        np.hstack([v4["M_te_z"], v5["V5_te_z"]]),
        np.hstack([v4["M_te_gc"], v5["V5_te_gc"]]),
        folds, y_train, y_gain, y_bin, sw_tm, nbr_oof, nbr_te, reg=15.0,
    )

    # 2. 16m_qw7b: 15m + v8_Qwen25_7B_Title_QLoRA (col 4)
    n16 = [str(x) for x in v4["f_names"]] + [str(x) for x in v5["v5_names"]] + [str(v8["v8_names"][4])]
    oof16_g, oof16_z, oof16_gc, te16_g, te16_z, te16_gc, wg16, wz16 = fit_oof_simplex_ensemble(
        np.hstack([v4["M_oof_g"], v5["V5_oof_g"], v8["V8_oof_g"][:, [4]]]),
        np.hstack([v4["M_oof_z"], v5["V5_oof_z"], v8["V8_oof_z"][:, [4]]]),
        np.hstack([v4["M_oof_gc"], v5["V5_oof_gc"], v8["V8_oof_gc"][:, [4]]]),
        np.hstack([v4["M_te_g"], v5["V5_te_g"], v8["V8_te_g"][:, [4]]]),
        np.hstack([v4["M_te_z"], v5["V5_te_z"], v8["V8_te_z"][:, [4]]]),
        np.hstack([v4["M_te_gc"], v5["V5_te_gc"], v8["V8_te_gc"][:, [4]]]),
        folds, y_train, y_gain, y_bin, sw_tm, nbr_oof, nbr_te, reg=15.0,
    )

    # 3. 22m_grand: v4 (11) + v5 (4) + v7[2:6] (4) + v8[0, 2, 4] (3)
    v7_idx = [2, 3, 4, 5]
    v8_idx = [0, 2, 4]
    n22 = (
        [str(x) for x in v4["f_names"]]
        + [str(x) for x in v5["v5_names"]]
        + [str(v7["v7_names"][i]) for i in v7_idx]
        + [str(v8["v8_names"][i]) for i in v8_idx]
    )
    assert len(n22) == 22
    oof22_g, oof22_z, oof22_gc, te22_g, te22_z, te22_gc, wg22, wz22 = fit_oof_simplex_ensemble(
        np.hstack([v4["M_oof_g"], v5["V5_oof_g"], v7["V7_oof_g"][:, v7_idx], v8["V8_oof_g"][:, v8_idx]]),
        np.hstack([v4["M_oof_z"], v5["V5_oof_z"], v7["V7_oof_z"][:, v7_idx], v8["V8_oof_z"][:, v8_idx]]),
        np.hstack([v4["M_oof_gc"], v5["V5_oof_gc"], v7["V7_oof_gc"][:, v7_idx], v8["V8_oof_gc"][:, v8_idx]]),
        np.hstack([v4["M_te_g"], v5["V5_te_g"], v7["V7_te_g"][:, v7_idx], v8["V8_te_g"][:, v8_idx]]),
        np.hstack([v4["M_te_z"], v5["V5_te_z"], v7["V7_te_z"][:, v7_idx], v8["V8_te_z"][:, v8_idx]]),
        np.hstack([v4["M_te_gc"], v5["V5_te_gc"], v7["V7_te_gc"][:, v7_idx], v8["V8_te_gc"][:, v8_idx]]),
        folds, y_train, y_gain, y_bin, sw_tm, nbr_oof, nbr_te, reg=15.0,
    )

    for label, og, oz, tg, tz, names, wg, wz in [
        ("16m_qw7b", oof16_g, oof16_z, te16_g, te16_z, n16, wg16, wz16),
        ("22m_grand", oof22_g, oof22_z, te22_g, te22_z, n22, wg22, wz22),
    ]:
        print(f"\n=== {label} ({len(names)} models) Diagnostics ===")
        print(
            f"corr_g -> tr4={np.corrcoef(og[tr4_mask], y_gain[tr4_mask])[0, 1]:.5f} "
            f"| all={np.corrcoef(og, y_gain)[0, 1]:.5f}"
        )
        print(
            f"AUC_z  -> tr4={auc_roc_np(y_bin[tr4_mask], oz[tr4_mask]):.5f} "
            f"| all={auc_roc_np(y_bin, oz):.5f}"
        )
        print("Weights [g]:", {n: round(float(w), 4) for n, w in zip(names, np.mean(wg, axis=0)) if w >= 0.005})
        print("Weights [z]:", {n: round(float(w), 4) for n, w in zip(names, np.mean(wz, axis=0)) if w >= 0.005})
        print(
            f"Covariate Shift Audit (miss_ev={int((~has_ev_test).sum())} vs has_ev={int(has_ev_test.sum())}): "
            f"diff_g={tg[~has_ev_test].mean() - tg[has_ev_test].mean():+.4f} "
            f"| diff_z={tz[~has_ev_test].mean() - tz[has_ev_test].mean():+.4f}"
        )

    ref_keep_v5t = None
    v5t_path = os.path.join(ROOT_DIR, "submission_v5_tight.csv")
    if os.path.exists(v5t_path):
        ref_keep_v5t = np.array([float(r["priority"]) > 0.0 for r in read_csv_rows(v5t_path)], dtype=bool)

    print("\n=== Exporting Verified v8 Submissions ===")
    tm_dec, full_dec, k_dec = report_and_export(
        label="Decoupled_Sel15_Rank22",
        out_filename="submission_v8_decoupled_grand22.csv",
        s_oof=0.50 * oof15_g + 0.50 * oof15_z,
        s_te=0.50 * te15_g + 0.50 * te15_z,
        r_oof=0.75 * oof22_g + 0.25 * oof22_gc,
        r_te=0.75 * te22_g + 0.25 * te22_gc,
        q=0.410,
        tr4_mask=tr4_mask,
        ids_train=ids_train,
        y_train=y_train,
        venues_train=venues_train,
        proc_train=proc_train,
        ids_test=ids_test,
        ids_sub=ids_sub,
        venues_test=venues_test,
        proc_test=proc_test,
        ref_keep_v5t=ref_keep_v5t,
    )
    assert tm_dec >= 0.6299 and full_dec >= 0.6471 and k_dec == 346

    tm_qw, full_qw, k_qw = report_and_export(
        label="EndToEnd_16m_Qwen7B",
        out_filename="submission_v8_qwen7b_16m_tight.csv",
        s_oof=0.50 * oof16_g + 0.50 * oof16_z,
        s_te=0.50 * te16_g + 0.50 * te16_z,
        r_oof=0.75 * oof16_g + 0.25 * oof16_gc,
        r_te=0.75 * te16_g + 0.25 * te16_gc,
        q=0.415,
        tr4_mask=tr4_mask,
        ids_train=ids_train,
        y_train=y_train,
        venues_train=venues_train,
        proc_train=proc_train,
        ids_test=ids_test,
        ids_sub=ids_sub,
        venues_test=venues_test,
        proc_test=proc_test,
        ref_keep_v5t=ref_keep_v5t,
    )
    assert tm_qw >= 0.6310 and full_qw >= 0.6498 and k_qw == 342


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    from pathlib import Path
    root = Path(ROOT_DIR).parent
    name = "submission_v8_decoupled_grand22.csv"
    if (root/"generated"/name).read_bytes() != (root/"predictions"/name).read_bytes():
        raise ValueError("v8 differs from the ensemble input")
    print("PASS v8 byte comparison")
