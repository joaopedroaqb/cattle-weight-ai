#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.2 — TTA BLEND OPTIMIZATION WITHOUT TRAINING

Uses only the already-generated validation predictions from CV2.1:
    cv21_tta_validation_predictions.csv

NO model training.
NO image inference.
NO Kaggle.
TEST 535 is never touched.

Goal:
- Search convex weights for:
    OO = original/original
    FO = side flipped / rear original
    OF = side original / rear flipped
    FF = both flipped
- Use 5-fold cross-validation INSIDE the 495 validation animals.
- Each fold chooses weights using only the other 4 folds.
- The held-out fold is then predicted with those selected weights.
- Aggregate the 5 held-out folds into an OOF estimate.

This is more conservative than choosing the best blend directly on all 495
and reporting that same number.

A final "deployment candidate" is also produced by averaging the 5 fold-optimal
weights. Its full-validation MAE is exploratory only.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = "cv21_tta_validation_predictions.csv"
DEFAULT_STEP = 0.05
DEFAULT_FOLDS = 5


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
        "mape_pct": float(np.mean(ae / np.maximum(np.abs(y), 1e-6)) * 100.0),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias_kg": float(err.mean()),
        "within_5kg_pct": float((ae <= 5).mean() * 100.0),
        "within_10kg_pct": float((ae <= 10).mean() * 100.0),
        "within_20kg_pct": float((ae <= 20).mean() * 100.0),
    }


def stable_fold(uid, n_folds):
    h = hashlib.sha256(f"CV22_BLEND|{uid}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) % n_folds


def generate_weight_grid(step):
    n = int(round(1.0 / step))
    if abs(n * step - 1.0) > 1e-9:
        raise ValueError("--step must divide 1.0 exactly, e.g. 0.1, 0.05, 0.025")

    rows = []
    for a in range(n + 1):
        for b in range(n - a + 1):
            for c in range(n - a - b + 1):
                d = n - a - b - c
                rows.append([a / n, b / n, c / n, d / n])

    return np.asarray(rows, dtype=np.float64)


def best_weights(y, X, grid):
    # X shape: N x 4
    # grid shape: G x 4
    # Evaluate in chunks to keep memory tiny.
    best_mae = float("inf")
    best_w = None

    chunk = 256
    for start in range(0, len(grid), chunk):
        W = grid[start:start + chunk]  # C x 4
        preds = X @ W.T               # N x C
        maes = np.mean(np.abs(preds - y[:, None]), axis=0)
        idx = int(np.argmin(maes))
        mae = float(maes[idx])

        if mae < best_mae:
            best_mae = mae
            best_w = W[idx].copy()

    return best_w, best_mae


def fmt_weights(w):
    return (
        f"OO={w[0]:.2f} | "
        f"FO={w[1]:.2f} | "
        f"OF={w[2]:.2f} | "
        f"FF={w[3]:.2f}"
    )


def weight_bin(weight):
    w = float(weight)
    if w < 100:
        return "<100"
    if w < 125:
        return "100-124"
    if w < 150:
        return "125-149"
    if w < 175:
        return "150-174"
    if w < 200:
        return "175-199"
    if w < 250:
        return "200-249"
    return "250+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--output-dir", default=".")
    ap.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    ap.add_argument("--step", type=float, default=DEFAULT_STEP)
    args = ap.parse_args()

    inp = Path(args.input)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not inp.exists():
        raise FileNotFoundError(inp)

    df = pd.read_csv(inp)

    required = [
        "animal_uid",
        "actual_weight_kg",
        "saved_cv2_pred_kg",
        "oo_pred_kg",
        "fo_side_flip_pred_kg",
        "of_rear_flip_pred_kg",
        "ff_both_flip_pred_kg",
        "tta_uniform4_pred_kg",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")

    if len(df) != 495:
        raise RuntimeError(f"Expected 495 validation rows, got {len(df)}")

    y = df["actual_weight_kg"].to_numpy(np.float64)

    # Practical inference variants.
    X = np.column_stack([
        df["oo_pred_kg"].to_numpy(np.float64),
        df["fo_side_flip_pred_kg"].to_numpy(np.float64),
        df["of_rear_flip_pred_kg"].to_numpy(np.float64),
        df["ff_both_flip_pred_kg"].to_numpy(np.float64),
    ])

    saved_cv2 = df["saved_cv2_pred_kg"].to_numpy(np.float64)
    uniform4 = df["tta_uniform4_pred_kg"].to_numpy(np.float64)
    rear_only = df["of_rear_flip_pred_kg"].to_numpy(np.float64)

    grid = generate_weight_grid(args.step)
    folds = np.array(
        [stable_fold(uid, args.folds) for uid in df["animal_uid"].astype(str)],
        dtype=np.int64,
    )

    print("=" * 105)
    print("CV2.2 — TTA BLEND OPTIMIZATION — NO TRAINING")
    print("=" * 105)
    print("Input:", inp)
    print("Validation animals:", len(df))
    print("Grid step:", args.step)
    print("Candidate convex blends:", len(grid))
    print("Cross-validation folds:", args.folds)
    print("TEST 535: NOT USED / NOT LOADED / NOT INFERRED")
    print()

    print("REFERENCE RESULTS ON THE 495 VALIDATION ANIMALS")
    for name, p in [
        ("CV2 saved", saved_cv2),
        ("Rear flip only", rear_only),
        ("Uniform 4-way", uniform4),
    ]:
        m = metrics(y, p)
        print(
            f"{name:18s} | MAE={m['mae_kg']:.6f} | "
            f"RMSE={m['rmse_kg']:.6f} | R2={m['r2']:.6f}"
        )

    print()
    print("=" * 105)
    print("5-FOLD INTERNAL CROSS-VALIDATION OF THE BLEND RULE")
    print("=" * 105)

    oof_pred = np.zeros(len(df), dtype=np.float64)
    fold_rows = []
    fold_weights = []

    for fold in range(args.folds):
        dev = folds != fold
        hold = folds == fold

        if hold.sum() == 0:
            raise RuntimeError(f"Fold {fold} is empty.")

        w, dev_mae = best_weights(y[dev], X[dev], grid)
        p_hold = X[hold] @ w
        hold_m = metrics(y[hold], p_hold)

        oof_pred[hold] = p_hold
        fold_weights.append(w)

        fold_rows.append({
            "fold": int(fold),
            "development_n": int(dev.sum()),
            "holdout_n": int(hold.sum()),
            "development_selected_mae_kg": float(dev_mae),
            "holdout_mae_kg": float(hold_m["mae_kg"]),
            "holdout_rmse_kg": float(hold_m["rmse_kg"]),
            "holdout_r2": float(hold_m["r2"]),
            "w_oo": float(w[0]),
            "w_fo": float(w[1]),
            "w_of": float(w[2]),
            "w_ff": float(w[3]),
        })

        print(
            f"Fold {fold} | dev={dev.sum():3d} hold={hold.sum():3d} | "
            f"weights: {fmt_weights(w)} | "
            f"dev MAE={dev_mae:.4f} | hold MAE={hold_m['mae_kg']:.4f}"
        )

    oof_m = metrics(y, oof_pred)
    saved_m = metrics(y, saved_cv2)
    uniform_m = metrics(y, uniform4)
    rear_m = metrics(y, rear_only)

    print()
    print("=" * 105)
    print("OOF RESULT — PRIMARY")
    print("=" * 105)
    print(f"CV2 saved MAE:             {saved_m['mae_kg']:.6f} kg")
    print(f"Uniform-4 TTA MAE:         {uniform_m['mae_kg']:.6f} kg")
    print(f"Rear-flip-only MAE:        {rear_m['mae_kg']:.6f} kg")
    print(f"CV-tuned blend OOF MAE:    {oof_m['mae_kg']:.6f} kg")
    print(f"Gain vs CV2:               {saved_m['mae_kg']-oof_m['mae_kg']:+.6f} kg")
    print(f"Gain vs Uniform-4:         {uniform_m['mae_kg']-oof_m['mae_kg']:+.6f} kg")
    print(f"Gain vs Rear-only:         {rear_m['mae_kg']-oof_m['mae_kg']:+.6f} kg")
    print(f"OOF RMSE:                  {oof_m['rmse_kg']:.6f} kg")
    print(f"OOF R2:                    {oof_m['r2']:.6f}")
    print(f"OOF Bias:                  {oof_m['bias_kg']:+.6f} kg")

    # ------------------------------------------------------------------
    # Final practical weights: average the fold-optimal weights.
    # This does not use the 535 TEST and avoids directly taking the single
    # best all-validation blend as the primary reported result.
    # ------------------------------------------------------------------
    avg_w = np.mean(np.vstack(fold_weights), axis=0)
    avg_w = avg_w / avg_w.sum()
    avg_pred = X @ avg_w
    avg_m = metrics(y, avg_pred)

    # Exploratory upper bound: optimize on all 495.
    full_best_w, full_best_train_mae = best_weights(y, X, grid)
    full_best_pred = X @ full_best_w
    full_best_m = metrics(y, full_best_pred)

    print()
    print("=" * 105)
    print("DEPLOYMENT CANDIDATE — AVERAGE OF FOLD-OPTIMAL WEIGHTS")
    print("=" * 105)
    print("Weights:", fmt_weights(avg_w))
    print(f"Full-validation MAE: {avg_m['mae_kg']:.6f} kg")
    print(f"RMSE:                {avg_m['rmse_kg']:.6f} kg")
    print(f"R2:                  {avg_m['r2']:.6f}")
    print(f"Bias:                {avg_m['bias_kg']:+.6f} kg")

    print()
    print("EXPLORATORY ONLY — BEST WEIGHTS IF FIT DIRECTLY ON ALL 495")
    print("Weights:", fmt_weights(full_best_w))
    print(f"Full-validation MAE: {full_best_m['mae_kg']:.6f} kg")
    print("(Do not treat this direct-fit number as independent validation.)")

    # ------------------------------------------------------------------
    # Diagnostics by weight bin using the OOF predictions.
    # ------------------------------------------------------------------
    result = df.copy()
    result["cv22_fold"] = folds
    result["cv22_oof_blend_pred_kg"] = oof_pred
    result["cv22_avg_weight_pred_kg"] = avg_pred
    result["cv22_oof_abs_error_kg"] = np.abs(y - oof_pred)
    result["cv2_saved_abs_error_kg"] = np.abs(y - saved_cv2)
    result["uniform4_abs_error_recalc_kg"] = np.abs(y - uniform4)
    result["weight_bin_cv22"] = result["actual_weight_kg"].map(weight_bin)

    bin_rows = []
    for label, g in result.groupby("weight_bin_cv22", sort=False):
        mb = metrics(g.actual_weight_kg, g.saved_cv2_pred_kg)
        mt = metrics(g.actual_weight_kg, g.tta_uniform4_pred_kg)
        mo = metrics(g.actual_weight_kg, g.cv22_oof_blend_pred_kg)
        bin_rows.append({
            "weight_bin": label,
            "n": int(len(g)),
            "cv2_mae_kg": mb["mae_kg"],
            "uniform4_mae_kg": mt["mae_kg"],
            "cv22_oof_blend_mae_kg": mo["mae_kg"],
            "gain_vs_cv2_kg": mb["mae_kg"] - mo["mae_kg"],
            "gain_vs_uniform4_kg": mt["mae_kg"] - mo["mae_kg"],
        })

    bin_df = pd.DataFrame(bin_rows)

    print()
    print("=" * 105)
    print("OOF BLEND BY WEIGHT BIN")
    print("=" * 105)
    print(bin_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Save artifacts.
    # ------------------------------------------------------------------
    fold_df = pd.DataFrame(fold_rows)

    fold_df.to_csv(out / "cv22_blend_fold_results.csv", index=False)
    result.to_csv(out / "cv22_blend_oof_predictions.csv", index=False)
    bin_df.to_csv(out / "cv22_blend_weight_bins.csv", index=False)

    summary = {
        "experiment": "CV2.2 TTA convex blend optimization without training",
        "validation_n": int(len(df)),
        "test_used": False,
        "grid_step": float(args.step),
        "grid_candidates": int(len(grid)),
        "folds": int(args.folds),
        "references": {
            "cv2_saved": saved_m,
            "uniform4": uniform_m,
            "rear_flip_only": rear_m,
        },
        "primary_oof_blend": {
            "metrics": oof_m,
            "gain_vs_cv2_kg": float(saved_m["mae_kg"] - oof_m["mae_kg"]),
            "gain_vs_uniform4_kg": float(uniform_m["mae_kg"] - oof_m["mae_kg"]),
            "gain_vs_rear_only_kg": float(rear_m["mae_kg"] - oof_m["mae_kg"]),
        },
        "deployment_candidate_average_fold_weights": {
            "weights": {
                "OO": float(avg_w[0]),
                "FO": float(avg_w[1]),
                "OF": float(avg_w[2]),
                "FF": float(avg_w[3]),
            },
            "full_validation_metrics_exploratory": avg_m,
        },
        "direct_full_validation_optimum_exploratory_only": {
            "weights": {
                "OO": float(full_best_w[0]),
                "FO": float(full_best_w[1]),
                "OF": float(full_best_w[2]),
                "FF": float(full_best_w[3]),
            },
            "metrics": full_best_m,
        },
    }

    (out / "cv22_blend_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 105)
    print("CV2.2 BLEND FINISHED")
    print("=" * 105)
    print("Primary number = cross-validated OOF blend:")
    print(f"MAE: {oof_m['mae_kg']:.6f} kg")
    print()
    print("Recommended practical weights for next inference script:")
    print(fmt_weights(avg_w))
    print()
    print("Files:")
    print(out / "cv22_blend_summary.json")
    print(out / "cv22_blend_fold_results.csv")
    print(out / "cv22_blend_oof_predictions.csv")
    print(out / "cv22_blend_weight_bins.csv")
    print()
    print("TEST 535: STILL COMPLETELY BLOCKED.")


if __name__ == "__main__":
    main()
