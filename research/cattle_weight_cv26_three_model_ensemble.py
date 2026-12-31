#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.6 — REGULARIZED 3-MODEL ENSEMBLE — NO TRAINING

Models:
    BASE = 70% OF + 30% FF from reproducible CV2 TTA
    CV2B = existing deployable CV2 checkpoint, validation MAE ~23.046
    CV3  = existing deployable balanced checkpoint, validation MAE ~22.990

Goal:
- Test whether CV2B and CV3 add complementary information on top of BASE.
- Use only already-existing validation predictions.
- Select convex weights on 4 folds and apply to the held-out fold.
- Primary result = 5-fold OOF MAE.

Regularization:
- coarse simplex grid step = 0.05
- BASE weight must be >= 0.50
- CV2B and CV3 each <= 0.35
This deliberately limits overfitting because all three prediction sets are highly correlated.

NO TRAINING.
NO IMAGE INFERENCE.
NO KAGGLE.
TEST 535 stays untouched.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


N = 495
FOLDS = 5
STEP = 0.05
MIN_BASE = 0.50
MAX_AUX = 0.35


def metrics(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    err = p - y
    ae = np.abs(err)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "mae_kg": float(ae.mean()),
        "rmse_kg": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(np.mean(ae / np.maximum(np.abs(y), 1e-6)) * 100),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias_kg": float(err.mean()),
        "within_5kg_pct": float((ae <= 5).mean() * 100),
        "within_10kg_pct": float((ae <= 10).mean() * 100),
        "within_20kg_pct": float((ae <= 20).mean() * 100),
    }


def stable_fold(uid, k=FOLDS):
    h = hashlib.sha256(f"CV26_3MODEL|{uid}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) % k


def find_col(df, names):
    low = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def load_pred(path):
    df = pd.read_csv(path)
    uid = find_col(df, ["animal_uid", "uid"])
    pred = find_col(
        df,
        ["predicted_weight_kg", "prediction_kg", "pred_kg", "y_pred", "prediction", "predicted"]
    )
    if uid is None or pred is None:
        raise RuntimeError(f"Could not identify uid/pred columns in {path}")
    out = df[[uid, pred]].copy()
    out.columns = ["animal_uid", "pred"]
    out["animal_uid"] = out["animal_uid"].astype(str)
    return out


def weight_grid():
    vals = np.arange(0, 1 + 1e-9, STEP)
    rows = []
    for wb in vals:
        for w2 in vals:
            w3 = 1.0 - wb - w2
            if w3 < -1e-9:
                continue
            if abs(round(w3 / STEP) * STEP - w3) > 1e-9:
                continue
            w3 = round(w3, 10)

            if wb + 1e-12 < MIN_BASE:
                continue
            if w2 - 1e-12 > MAX_AUX:
                continue
            if w3 - 1e-12 > MAX_AUX:
                continue
            rows.append([wb, w2, w3])

    return np.asarray(rows, dtype=np.float64)


def choose_weights(y, X, grid):
    best_mae = float("inf")
    best_w = None
    for w in grid:
        p = X @ w
        mae = float(np.mean(np.abs(p - y)))
        if mae < best_mae:
            best_mae = mae
            best_w = w.copy()
    return best_w, best_mae


def bootstrap_gain(y, base, cand, n_boot=20000, seed=2601):
    y = np.asarray(y)
    d = np.abs(np.asarray(base) - y) - np.abs(np.asarray(cand) - y)
    rng = np.random.default_rng(seed)
    n = len(d)
    vals = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 500):
        c = min(500, n_boot - start)
        idx = rng.integers(0, n, size=(c, n))
        vals[start:start+c] = d[idx].mean(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "observed_gain_kg": float(d.mean()),
        "ci95_low_kg": float(lo),
        "ci95_high_kg": float(hi),
        "p_candidate_better": float(np.mean(vals > 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--work-dir",
        default=str(Path("..") / "research")
    )
    args = ap.parse_args()

    work = Path(args.work_dir)

    base_csv = work / "cv21_tta_validation_predictions.csv"
    cv2b_csv = (
        Path("..") / "data/best_validation_predictions.csv"
    )
    cv3_csv = (
        Path("..") / "models/cv2b"
        / "cattle_weight_cv3_balanced" / "best_validation_predictions.csv"
    )

    base_df = pd.read_csv(base_csv)
    if len(base_df) != N:
        raise RuntimeError(f"Expected {N} base rows, got {len(base_df)}")

    base_df = base_df.copy()
    base_df["animal_uid"] = base_df["animal_uid"].astype(str)

    y = base_df["actual_weight_kg"].to_numpy(np.float64)
    base = (
        0.70 * base_df["of_rear_flip_pred_kg"].to_numpy(np.float64)
        + 0.30 * base_df["ff_both_flip_pred_kg"].to_numpy(np.float64)
    )

    uid_order = base_df[["animal_uid"]].copy()

    cv2b_df = uid_order.merge(load_pred(cv2b_csv), on="animal_uid", how="left", validate="one_to_one")
    cv3_df = uid_order.merge(load_pred(cv3_csv), on="animal_uid", how="left", validate="one_to_one")

    if cv2b_df["pred"].isna().any() or cv3_df["pred"].isna().any():
        raise RuntimeError("UID alignment failed for one or more models.")

    cv2b = cv2b_df["pred"].to_numpy(np.float64)
    cv3 = cv3_df["pred"].to_numpy(np.float64)

    X = np.column_stack([base, cv2b, cv3])
    folds = np.array([stable_fold(uid) for uid in base_df["animal_uid"]], dtype=int)
    grid = weight_grid()

    print("=" * 112)
    print("CV2.6 — REGULARIZED 3-MODEL ENSEMBLE — NO TRAINING")
    print("=" * 112)
    print("Models: BASE_TTA_70_30 + CV2B_23.046 + CV3_22.990")
    print(f"Grid step: {STEP}")
    print(f"Constraints: BASE>={MIN_BASE:.2f}, each auxiliary<={MAX_AUX:.2f}")
    print("Candidate weight triplets:", len(grid))
    print("TEST 535: NOT USED / NOT LOADED / NOT INFERRED")
    print()

    refs = {
        "BASE 70/30": base,
        "CV2B": cv2b,
        "CV3": cv3,
    }
    for name, p in refs.items():
        m = metrics(y, p)
        print(
            f"{name:12s} | MAE={m['mae_kg']:.6f} | "
            f"RMSE={m['rmse_kg']:.6f} | R2={m['r2']:.6f}"
        )

    ebase = base - y
    ecv2b = cv2b - y
    ecv3 = cv3 - y

    print()
    print("ERROR CORRELATIONS")
    print(f"BASE vs CV2B: {np.corrcoef(ebase, ecv2b)[0,1]:.6f}")
    print(f"BASE vs CV3:  {np.corrcoef(ebase, ecv3)[0,1]:.6f}")
    print(f"CV2B vs CV3:  {np.corrcoef(ecv2b, ecv3)[0,1]:.6f}")

    oof = np.zeros(N, dtype=np.float64)
    selected = []
    fold_rows = []

    print()
    print("=" * 112)
    print("5-FOLD CROSS-FITTED WEIGHT SELECTION")
    print("=" * 112)

    for fold in range(FOLDS):
        dev = folds != fold
        hold = folds == fold

        w, dev_mae = choose_weights(y[dev], X[dev], grid)
        ph = X[hold] @ w
        mh = metrics(y[hold], ph)

        oof[hold] = ph
        selected.append(w)

        fold_rows.append({
            "fold": int(fold),
            "development_n": int(dev.sum()),
            "holdout_n": int(hold.sum()),
            "w_base": float(w[0]),
            "w_cv2b": float(w[1]),
            "w_cv3": float(w[2]),
            "development_mae_kg": float(dev_mae),
            "holdout_mae_kg": float(mh["mae_kg"]),
            "holdout_rmse_kg": float(mh["rmse_kg"]),
            "holdout_r2": float(mh["r2"]),
        })

        print(
            f"Fold {fold} | BASE={w[0]:.2f} CV2B={w[1]:.2f} CV3={w[2]:.2f} | "
            f"dev MAE={dev_mae:.4f} | hold MAE={mh['mae_kg']:.4f}"
        )

    mbase = metrics(y, base)
    moof = metrics(y, oof)

    print()
    print("=" * 112)
    print("OOF RESULT — PRIMARY")
    print("=" * 112)
    print(f"BASE MAE:              {mbase['mae_kg']:.6f} kg")
    print(f"3-model OOF MAE:       {moof['mae_kg']:.6f} kg")
    print(f"OOF gain vs BASE:      {mbase['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"OOF RMSE:              {moof['rmse_kg']:.6f} kg")
    print(f"OOF R2:                {moof['r2']:.6f}")
    print(f"OOF bias:              {moof['bias_kg']:+.6f} kg")

    W = np.vstack(selected)

    # Stable deployment weights = coordinate-wise median, then normalize.
    stable_w = np.median(W, axis=0)
    stable_w = stable_w / stable_w.sum()
    stable_pred = X @ stable_w
    mstable = metrics(y, stable_pred)

    # Average weights as secondary reference.
    avg_w = W.mean(axis=0)
    avg_w = avg_w / avg_w.sum()
    avg_pred = X @ avg_w
    mavg = metrics(y, avg_pred)

    # Direct full-val optimum is diagnostic only.
    full_w, _ = choose_weights(y, X, grid)
    full_pred = X @ full_w
    mfull = metrics(y, full_pred)

    print()
    print("=" * 112)
    print("STABLE DEPLOYMENT CANDIDATES")
    print("=" * 112)
    print(
        f"Median weights: BASE={stable_w[0]:.3f} CV2B={stable_w[1]:.3f} CV3={stable_w[2]:.3f}"
    )
    print(f"Median-weight full-val MAE: {mstable['mae_kg']:.6f} kg")
    print(
        f"Average weights: BASE={avg_w[0]:.3f} CV2B={avg_w[1]:.3f} CV3={avg_w[2]:.3f}"
    )
    print(f"Average-weight full-val MAE: {mavg['mae_kg']:.6f} kg")
    print()
    print("EXPLORATORY DIRECT FULL-VAL OPTIMUM")
    print(
        f"BASE={full_w[0]:.2f} CV2B={full_w[1]:.2f} CV3={full_w[2]:.2f} | "
        f"MAE={mfull['mae_kg']:.6f} kg"
    )

    boot = bootstrap_gain(y, base, stable_pred)

    print()
    print("PAIRED BOOTSTRAP — STABLE MEDIAN-WEIGHT ENSEMBLE VS BASE")
    print(
        f"gain={boot['observed_gain_kg']:+.6f} kg | "
        f"95% CI [{boot['ci95_low_kg']:+.6f}, {boot['ci95_high_kg']:+.6f}] | "
        f"Pbetter={100*boot['p_candidate_better']:.1f}%"
    )

    result = base_df[["animal_uid", "actual_weight_kg"]].copy()
    result["fold"] = folds
    result["base_pred_kg"] = base
    result["cv2b_pred_kg"] = cv2b
    result["cv3_pred_kg"] = cv3
    result["cv26_oof_pred_kg"] = oof
    result["cv26_stable_pred_kg"] = stable_pred

    pd.DataFrame(fold_rows).to_csv(work / "cv26_three_model_folds.csv", index=False)
    result.to_csv(work / "cv26_three_model_predictions.csv", index=False)

    summary = {
        "experiment": "CV2.6 regularized 3-model ensemble without training",
        "test_used": False,
        "constraints": {
            "grid_step": STEP,
            "min_base_weight": MIN_BASE,
            "max_aux_weight_each": MAX_AUX,
        },
        "base_metrics": mbase,
        "fold_weights": W.tolist(),
        "primary_oof_metrics": moof,
        "oof_gain_vs_base_kg": float(mbase["mae_kg"] - moof["mae_kg"]),
        "stable_median_weights": {
            "base": float(stable_w[0]),
            "cv2b": float(stable_w[1]),
            "cv3": float(stable_w[2]),
        },
        "stable_full_validation_metrics_exploratory": mstable,
        "average_weights": {
            "base": float(avg_w[0]),
            "cv2b": float(avg_w[1]),
            "cv3": float(avg_w[2]),
        },
        "average_full_validation_metrics_exploratory": mavg,
        "direct_full_validation_optimum_exploratory": {
            "weights": {
                "base": float(full_w[0]),
                "cv2b": float(full_w[1]),
                "cv3": float(full_w[2]),
            },
            "metrics": mfull,
        },
        "bootstrap_stable_vs_base": boot,
    }

    (work / "cv26_three_model_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 112)
    print("CV2.6 FINISHED")
    print("=" * 112)
    print(f"Primary OOF MAE: {moof['mae_kg']:.6f} kg")
    print(
        f"Stable weights: BASE={stable_w[0]:.3f} "
        f"CV2B={stable_w[1]:.3f} CV3={stable_w[2]:.3f}"
    )
    print(f"Stable full-validation MAE: {mstable['mae_kg']:.6f} kg")
    print("TEST 535: STILL COMPLETELY BLOCKED.")


if __name__ == "__main__":
    main()
