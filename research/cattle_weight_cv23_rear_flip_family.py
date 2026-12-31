#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.3 — RESTRICTED REAR-FLIP TTA VALIDATION (NO TRAINING)

Uses only cv21_tta_validation_predictions.csv.

Hypothesis from CV2.2:
- Rear-flip (OF) was the strongest single TTA.
- Full-validation exploratory optimum was close to:
    60% OF + 40% FF
  i.e. ALWAYS flip rear, and average side original/flipped.

This script tests ONLY that simple 1D family:
    pred(alpha) = alpha * OF + (1-alpha) * FF

It uses 5-fold OOF selection of alpha:
- choose alpha on 4 folds
- apply to held-out fold
- aggregate all held-out predictions

No model training.
No image inference.
No Kaggle.
TEST 535 remains untouched.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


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


def fold_of(uid, k=5):
    h = hashlib.sha256(f"CV23_REAR_FAMILY|{uid}".encode()).hexdigest()
    return int(h[:16], 16) % k


def bin_name(w):
    w = float(w)
    if w < 100: return "<100"
    if w < 125: return "100-124"
    if w < 150: return "125-149"
    if w < 175: return "150-174"
    if w < 200: return "175-199"
    if w < 250: return "200-249"
    return "250+"


def best_alpha(y, of, ff, alphas):
    best = None
    best_mae = float("inf")
    for a in alphas:
        p = a * of + (1.0 - a) * ff
        mae = np.mean(np.abs(p - y))
        if mae < best_mae:
            best_mae = float(mae)
            best = float(a)
    return best, best_mae


def paired_bootstrap_delta(y, p_a, p_b, n_boot=20000, seed=2301):
    """
    Returns delta = MAE(A)-MAE(B).
    Positive => B is better.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    ae_a = np.abs(np.asarray(p_a) - np.asarray(y))
    ae_b = np.abs(np.asarray(p_b) - np.asarray(y))
    d = ae_a - ae_b

    vals = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    done = 0
    while done < n_boot:
        c = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(c, n))
        vals[done:done+c] = d[idx].mean(axis=1)
        done += c

    lo, hi = np.percentile(vals, [2.5, 97.5])
    prob = float(np.mean(vals > 0))
    return {
        "observed_gain_kg": float(d.mean()),
        "ci95_low_kg": float(lo),
        "ci95_high_kg": float(hi),
        "bootstrap_probability_candidate_better": prob,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="cv21_tta_validation_predictions.csv")
    ap.add_argument("--output-dir", default=".")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--alpha-step", type=float, default=0.05)
    args = ap.parse_args()

    inp = Path(args.input)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(inp)
    required = [
        "animal_uid",
        "actual_weight_kg",
        "saved_cv2_pred_kg",
        "of_rear_flip_pred_kg",
        "ff_both_flip_pred_kg",
        "tta_uniform4_pred_kg",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing columns: {missing}")
    if len(df) != 495:
        raise RuntimeError(f"Expected 495 rows, got {len(df)}")

    y = df["actual_weight_kg"].to_numpy(float)
    cv2 = df["saved_cv2_pred_kg"].to_numpy(float)
    of = df["of_rear_flip_pred_kg"].to_numpy(float)
    ff = df["ff_both_flip_pred_kg"].to_numpy(float)
    uniform = df["tta_uniform4_pred_kg"].to_numpy(float)

    folds = np.array([fold_of(u, args.folds) for u in df["animal_uid"].astype(str)])
    n_steps = int(round(1 / args.alpha_step))
    alphas = np.linspace(0.0, 1.0, n_steps + 1)

    print("=" * 105)
    print("CV2.3 — RESTRICTED REAR-FLIP TTA FAMILY — NO TRAINING")
    print("=" * 105)
    print("Family: alpha*OF + (1-alpha)*FF")
    print("OF = side original + rear flipped")
    print("FF = side flipped + rear flipped")
    print("Validation:", len(df))
    print("Folds:", args.folds)
    print("Alpha step:", args.alpha_step)
    print("TEST 535: NOT USED / NOT LOADED / NOT INFERRED")
    print()

    refs = {
        "CV2 saved": cv2,
        "Uniform 4-way": uniform,
        "Rear flip only (OF)": of,
        "Both flip only (FF)": ff,
        "Fixed 60% OF + 40% FF": 0.60 * of + 0.40 * ff,
        "Fixed 50% OF + 50% FF": 0.50 * of + 0.50 * ff,
        "Fixed 75% OF + 25% FF": 0.75 * of + 0.25 * ff,
    }

    print("FIXED / REFERENCE RULES")
    for name, p in refs.items():
        m = metrics(y, p)
        print(
            f"{name:28s} | MAE={m['mae_kg']:.6f} | "
            f"RMSE={m['rmse_kg']:.6f} | R2={m['r2']:.6f} | bias={m['bias_kg']:+.4f}"
        )

    print()
    print("=" * 105)
    print("5-FOLD OOF ALPHA SELECTION")
    print("=" * 105)

    oof = np.zeros(len(df), dtype=float)
    selected_alphas = []
    fold_rows = []

    for fold in range(args.folds):
        dev = folds != fold
        hold = folds == fold

        a, dev_mae = best_alpha(y[dev], of[dev], ff[dev], alphas)
        ph = a * of[hold] + (1-a) * ff[hold]
        mh = metrics(y[hold], ph)

        oof[hold] = ph
        selected_alphas.append(a)

        fold_rows.append({
            "fold": int(fold),
            "development_n": int(dev.sum()),
            "holdout_n": int(hold.sum()),
            "selected_alpha_of": a,
            "selected_weight_ff": 1-a,
            "development_mae_kg": dev_mae,
            "holdout_mae_kg": mh["mae_kg"],
            "holdout_rmse_kg": mh["rmse_kg"],
            "holdout_r2": mh["r2"],
        })

        print(
            f"Fold {fold} | alpha OF={a:.2f} FF={1-a:.2f} | "
            f"dev MAE={dev_mae:.4f} | hold MAE={mh['mae_kg']:.4f}"
        )

    moof = metrics(y, oof)
    mcv2 = metrics(y, cv2)
    munif = metrics(y, uniform)
    mof = metrics(y, of)

    print()
    print("=" * 105)
    print("OOF RESULT — PRIMARY")
    print("=" * 105)
    print(f"CV2 saved MAE:               {mcv2['mae_kg']:.6f} kg")
    print(f"Uniform-4 MAE:               {munif['mae_kg']:.6f} kg")
    print(f"Rear-only OF MAE:            {mof['mae_kg']:.6f} kg")
    print(f"Restricted OF/FF OOF MAE:    {moof['mae_kg']:.6f} kg")
    print(f"Gain vs CV2:                 {mcv2['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"Gain vs Uniform-4:           {munif['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"Gain vs rear-only:           {mof['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"OOF RMSE:                    {moof['rmse_kg']:.6f} kg")
    print(f"OOF R2:                      {moof['r2']:.6f}")
    print(f"OOF bias:                    {moof['bias_kg']:+.6f} kg")
    print("Selected alphas:", ", ".join(f"{a:.2f}" for a in selected_alphas))

    # Stable deployment alpha = median of fold-selected alphas.
    deployment_alpha = float(np.median(selected_alphas))
    deployment = deployment_alpha * of + (1-deployment_alpha) * ff
    mdeploy = metrics(y, deployment)

    print()
    print("=" * 105)
    print("STABLE DEPLOYMENT CANDIDATE")
    print("=" * 105)
    print(f"Median fold alpha: OF={deployment_alpha:.2f} | FF={1-deployment_alpha:.2f}")
    print(f"Full-validation MAE: {mdeploy['mae_kg']:.6f} kg")
    print(f"RMSE:                {mdeploy['rmse_kg']:.6f} kg")
    print(f"R2:                  {mdeploy['r2']:.6f}")
    print(f"Bias:                {mdeploy['bias_kg']:+.6f} kg")

    # Paired bootstrap for the fixed stable candidate, as an uncertainty diagnostic.
    boot_vs_cv2 = paired_bootstrap_delta(y, cv2, deployment)
    boot_vs_uniform = paired_bootstrap_delta(y, uniform, deployment, seed=2302)
    boot_vs_of = paired_bootstrap_delta(y, of, deployment, seed=2303)

    print()
    print("=" * 105)
    print("PAIRED BOOTSTRAP — STABLE CANDIDATE")
    print("=" * 105)
    for label, b in [
        ("vs CV2", boot_vs_cv2),
        ("vs Uniform-4", boot_vs_uniform),
        ("vs Rear-only", boot_vs_of),
    ]:
        print(
            f"{label:16s} | observed gain={b['observed_gain_kg']:+.6f} kg | "
            f"95% CI [{b['ci95_low_kg']:+.6f}, {b['ci95_high_kg']:+.6f}] | "
            f"P(candidate better)={100*b['bootstrap_probability_candidate_better']:.1f}%"
        )

    # Weight-bin diagnostics for OOF.
    res = df.copy()
    res["cv23_fold"] = folds
    res["cv23_oof_pred_kg"] = oof
    res["cv23_deployment_pred_kg"] = deployment
    res["weight_bin_cv23"] = res["actual_weight_kg"].map(bin_name)

    bins = []
    for label, g in res.groupby("weight_bin_cv23", sort=False):
        a = metrics(g.actual_weight_kg, g.saved_cv2_pred_kg)
        b = metrics(g.actual_weight_kg, g.tta_uniform4_pred_kg)
        c = metrics(g.actual_weight_kg, g.cv23_oof_pred_kg)
        bins.append({
            "weight_bin": label,
            "n": len(g),
            "cv2_mae_kg": a["mae_kg"],
            "uniform4_mae_kg": b["mae_kg"],
            "cv23_oof_mae_kg": c["mae_kg"],
            "gain_vs_cv2_kg": a["mae_kg"] - c["mae_kg"],
            "gain_vs_uniform4_kg": b["mae_kg"] - c["mae_kg"],
        })
    bin_df = pd.DataFrame(bins)

    print()
    print("=" * 105)
    print("OOF BY WEIGHT BIN")
    print("=" * 105)
    print(bin_df.to_string(index=False))

    # Save.
    pd.DataFrame(fold_rows).to_csv(out / "cv23_rear_family_folds.csv", index=False)
    res.to_csv(out / "cv23_rear_family_predictions.csv", index=False)
    bin_df.to_csv(out / "cv23_rear_family_bins.csv", index=False)

    summary = {
        "experiment": "CV2.3 restricted rear-flip TTA family, no training",
        "validation_n": len(df),
        "test_used": False,
        "family": "alpha*OF + (1-alpha)*FF",
        "selected_alphas_by_fold": selected_alphas,
        "primary_oof_metrics": moof,
        "deployment_alpha_of_median": deployment_alpha,
        "deployment_weight_ff": 1-deployment_alpha,
        "deployment_full_validation_metrics_exploratory": mdeploy,
        "bootstrap_vs_cv2": boot_vs_cv2,
        "bootstrap_vs_uniform4": boot_vs_uniform,
        "bootstrap_vs_rear_only": boot_vs_of,
    }
    (out / "cv23_rear_family_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print()
    print("=" * 105)
    print("CV2.3 FINISHED")
    print("=" * 105)
    print(f"Primary OOF MAE: {moof['mae_kg']:.6f} kg")
    print(
        f"Stable candidate: {deployment_alpha:.2f}*OF + "
        f"{1-deployment_alpha:.2f}*FF"
    )
    print(f"Candidate full-validation MAE: {mdeploy['mae_kg']:.6f} kg")
    print("TEST 535: STILL COMPLETELY BLOCKED.")


if __name__ == "__main__":
    main()
