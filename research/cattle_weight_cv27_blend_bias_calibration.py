#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.7 — TWO-MODEL BLEND + ROBUST BIAS CALIBRATION — NO TRAINING

Uses only already-existing validation predictions.

Models:
  BASE = 70% OF + 30% FF from the reproducible CV2 TTA
  CV2B = existing deployable CV2 checkpoint, validation MAE ~23.046

For each of 5 folds:
  1) On development folds only, search alpha in [0,1]:
       blend = alpha*BASE + (1-alpha)*CV2B
  2) For each alpha, compute the MAE-optimal constant offset on development:
       offset = median(y_true - blend_pred)
  3) Choose alpha+offset with lowest development MAE
  4) Apply that fixed alpha+offset to the held-out fold

Primary result = OOF MAE across all held-out folds.

NO training.
NO image inference.
NO Kaggle.
TEST 535 remains untouched.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

N = 495
FOLDS = 5
ALPHAS = np.linspace(0.0, 1.0, 101)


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


def stable_fold(uid, k=FOLDS):
    h = hashlib.sha256(f"CV27_BLEND_OFFSET|{uid}".encode("utf-8")).hexdigest()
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
    pred = find_col(df, [
        "predicted_weight_kg", "prediction_kg", "pred_kg",
        "y_pred", "prediction", "predicted"
    ])
    if uid is None or pred is None:
        raise RuntimeError(f"Could not identify uid/pred columns in {path}")
    out = df[[uid, pred]].copy()
    out.columns = ["animal_uid", "pred"]
    out["animal_uid"] = out["animal_uid"].astype(str)
    return out


def choose_alpha_offset(y, base, cv2b):
    best = None
    best_mae = float("inf")

    for a in ALPHAS:
        p = a * base + (1.0 - a) * cv2b

        # For absolute-error loss, median residual is optimal constant offset.
        offset = float(np.median(y - p))
        pc = p + offset
        mae = float(np.mean(np.abs(pc - y)))

        if mae < best_mae:
            best_mae = mae
            best = {
                "alpha_base": float(a),
                "weight_cv2b": float(1.0 - a),
                "offset_kg": offset,
                "development_mae_kg": mae,
            }

    return best


def bootstrap_gain(y, base, cand, n_boot=20000, seed=2701):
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
    cv2b_df = uid_order.merge(
        load_pred(cv2b_csv),
        on="animal_uid",
        how="left",
        validate="one_to_one",
    )
    if cv2b_df["pred"].isna().any():
        raise RuntimeError("CV2B UID alignment failed.")

    cv2b = cv2b_df["pred"].to_numpy(np.float64)
    folds = np.array([stable_fold(u) for u in base_df["animal_uid"]], dtype=int)

    mbase = metrics(y, base)
    mcv2b = metrics(y, cv2b)

    print("=" * 112)
    print("CV2.7 — TWO-MODEL BLEND + ROBUST BIAS CALIBRATION — NO TRAINING")
    print("=" * 112)
    print("BASE = 70% OF + 30% FF")
    print("AUX  = existing CV2B (~23.046 MAE)")
    print("Calibration = constant offset chosen only on development folds")
    print("TEST 535: NOT USED / NOT LOADED / NOT INFERRED")
    print()

    print("REFERENCES")
    print(
        f"BASE   | MAE={mbase['mae_kg']:.6f} | "
        f"RMSE={mbase['rmse_kg']:.6f} | bias={mbase['bias_kg']:+.6f}"
    )
    print(
        f"CV2B   | MAE={mcv2b['mae_kg']:.6f} | "
        f"RMSE={mcv2b['rmse_kg']:.6f} | bias={mcv2b['bias_kg']:+.6f}"
    )

    print()
    print("=" * 112)
    print("5-FOLD CROSS-FITTED ALPHA + OFFSET")
    print("=" * 112)

    oof = np.zeros(N, dtype=np.float64)
    fold_rows = []
    selected = []

    for fold in range(FOLDS):
        dev = folds != fold
        hold = folds == fold

        rule = choose_alpha_offset(
            y[dev],
            base[dev],
            cv2b[dev],
        )

        ph = (
            rule["alpha_base"] * base[hold]
            + rule["weight_cv2b"] * cv2b[hold]
            + rule["offset_kg"]
        )

        mh = metrics(y[hold], ph)
        oof[hold] = ph
        selected.append(rule)

        fold_rows.append({
            "fold": int(fold),
            "development_n": int(dev.sum()),
            "holdout_n": int(hold.sum()),
            "alpha_base": rule["alpha_base"],
            "weight_cv2b": rule["weight_cv2b"],
            "offset_kg": rule["offset_kg"],
            "development_mae_kg": rule["development_mae_kg"],
            "holdout_mae_kg": mh["mae_kg"],
            "holdout_rmse_kg": mh["rmse_kg"],
            "holdout_r2": mh["r2"],
            "holdout_bias_kg": mh["bias_kg"],
        })

        print(
            f"Fold {fold} | BASE={rule['alpha_base']:.2f} "
            f"CV2B={rule['weight_cv2b']:.2f} "
            f"offset={rule['offset_kg']:+.3f}kg | "
            f"dev MAE={rule['development_mae_kg']:.4f} | "
            f"hold MAE={mh['mae_kg']:.4f}"
        )

    moof = metrics(y, oof)

    print()
    print("=" * 112)
    print("OOF RESULT — PRIMARY")
    print("=" * 112)
    print(f"BASE MAE:                   {mbase['mae_kg']:.6f} kg")
    print(f"Blend+offset OOF MAE:       {moof['mae_kg']:.6f} kg")
    print(f"OOF gain vs BASE:           {mbase['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"OOF RMSE:                   {moof['rmse_kg']:.6f} kg")
    print(f"OOF R2:                     {moof['r2']:.6f}")
    print(f"OOF bias:                   {moof['bias_kg']:+.6f} kg")

    # Stable deployment rule from medians of cross-fitted choices.
    alphas = np.array([r["alpha_base"] for r in selected], dtype=float)
    offsets = np.array([r["offset_kg"] for r in selected], dtype=float)

    stable_alpha = float(np.median(alphas))
    stable_offset = float(np.median(offsets))
    stable = stable_alpha * base + (1.0 - stable_alpha) * cv2b + stable_offset
    mstable = metrics(y, stable)

    # Also compare the previous stable blend without offset.
    prev = 0.81 * base + 0.19 * cv2b
    mprev = metrics(y, prev)

    # Exploratory direct-fit optimum on all 495.
    direct = choose_alpha_offset(y, base, cv2b)
    direct_pred = (
        direct["alpha_base"] * base
        + direct["weight_cv2b"] * cv2b
        + direct["offset_kg"]
    )
    mdirect = metrics(y, direct_pred)

    print()
    print("=" * 112)
    print("STABLE DEPLOYMENT CANDIDATE")
    print("=" * 112)
    print(f"Median alpha BASE:          {stable_alpha:.3f}")
    print(f"Median weight CV2B:         {1.0-stable_alpha:.3f}")
    print(f"Median offset:              {stable_offset:+.3f} kg")
    print(f"Stable full-val MAE:        {mstable['mae_kg']:.6f} kg")
    print(f"Stable full-val RMSE:       {mstable['rmse_kg']:.6f} kg")
    print(f"Stable full-val bias:       {mstable['bias_kg']:+.6f} kg")
    print()
    print(f"Previous 81/19 no offset:   {mprev['mae_kg']:.6f} kg")

    print()
    print("EXPLORATORY DIRECT FULL-VAL OPTIMUM")
    print(
        f"BASE={direct['alpha_base']:.2f} "
        f"CV2B={direct['weight_cv2b']:.2f} "
        f"offset={direct['offset_kg']:+.3f}kg | "
        f"MAE={mdirect['mae_kg']:.6f}"
    )

    boot_vs_base = bootstrap_gain(y, base, stable, seed=2701)
    boot_vs_prev = bootstrap_gain(y, prev, stable, seed=2702)

    print()
    print("PAIRED BOOTSTRAP — STABLE CANDIDATE")
    for label, b in [
        ("vs BASE", boot_vs_base),
        ("vs prev81/19", boot_vs_prev),
    ]:
        print(
            f"{label:14s} | gain={b['observed_gain_kg']:+.6f} | "
            f"95% CI [{b['ci95_low_kg']:+.6f}, {b['ci95_high_kg']:+.6f}] | "
            f"Pbetter={100*b['p_candidate_better']:.1f}%"
        )

    res = base_df[["animal_uid", "actual_weight_kg"]].copy()
    res["fold"] = folds
    res["base_pred_kg"] = base
    res["cv2b_pred_kg"] = cv2b
    res["cv27_oof_pred_kg"] = oof
    res["cv27_stable_pred_kg"] = stable

    pd.DataFrame(fold_rows).to_csv(work / "cv27_blend_offset_folds.csv", index=False)
    res.to_csv(work / "cv27_blend_offset_predictions.csv", index=False)

    summary = {
        "experiment": "CV2.7 two-model blend plus robust constant offset, no training",
        "test_used": False,
        "base_metrics": mbase,
        "fold_rules": selected,
        "primary_oof_metrics": moof,
        "oof_gain_vs_base_kg": float(mbase["mae_kg"] - moof["mae_kg"]),
        "stable_rule": {
            "alpha_base": stable_alpha,
            "weight_cv2b": 1.0 - stable_alpha,
            "offset_kg": stable_offset,
        },
        "stable_full_validation_metrics_exploratory": mstable,
        "previous_81_19_no_offset_metrics": mprev,
        "direct_full_validation_optimum_exploratory": {
            "rule": direct,
            "metrics": mdirect,
        },
        "bootstrap_vs_base": boot_vs_base,
        "bootstrap_vs_previous_81_19": boot_vs_prev,
    }

    (work / "cv27_blend_offset_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 112)
    print("CV2.7 FINISHED")
    print("=" * 112)
    print(f"Primary OOF MAE: {moof['mae_kg']:.6f} kg")
    print(
        f"Stable rule: {stable_alpha:.3f}*BASE + "
        f"{1-stable_alpha:.3f}*CV2B + {stable_offset:+.3f}kg"
    )
    print(f"Stable full-validation MAE: {mstable['mae_kg']:.6f} kg")
    print("TEST 535: STILL COMPLETELY BLOCKED.")


if __name__ == "__main__":
    main()
