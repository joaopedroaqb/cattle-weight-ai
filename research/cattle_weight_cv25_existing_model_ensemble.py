#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.5 — EXISTING MODEL ENSEMBLE SEARCH — NO TRAINING

Purpose:
- Use ONLY predictions that already exist locally.
- Anchor on the current practical CV2 TTA candidate:
      BASE = 70% OF + 30% FF
- Measure error complementarity with other already-trained models.
- For each candidate, tune ONE convex blend weight by 5-fold cross-validation.
- Report OOF performance as the primary result.

NO training.
NO Kaggle.
NO image inference.
TEST 535 remains untouched.

Important:
- The historical 22.471 CSV is included only as a diagnostic reference because
  the matching checkpoint is not available. It is NOT considered deployable.
"""

import hashlib
import json
from pathlib import Path
from collections import OrderedDict

import numpy as np
import pandas as pd


HOME = Path.home()
DL = HOME / "Downloads"
WORK = DL / "research"

BASE_TTA_CSV = WORK / "cv21_tta_validation_predictions.csv"

CANDIDATES = OrderedDict([
    (
        "CV3_balanced_22.990",
        {
            "csv": DL / "models/cv2b" / "cattle_weight_cv3_balanced" / "best_validation_predictions.csv",
            "checkpoint": DL / "models/cv2b" / "cattle_weight_cv3_balanced" / "cattle_weight_cv3_balanced_best.pt",
            "deployable_expected": True,
        },
    ),
    (
        "CV2_other_23.046",
        {
            "csv": DL / "data/best_validation_predictions.csv",
            "checkpoint": DL / "models/cv2b" / "cattle_weight_cv2_best.pt",
            "deployable_expected": True,
        },
    ),
    (
        "MobileNet_local_27.469",
        {
            "csv": DL / "cattle_gpt_native" / "cattle_gpt_native" / "training_output_cv2_local" / "best_validation_predictions.csv",
            "checkpoint": None,
            "deployable_expected": False,
        },
    ),
    (
        "Warmup_old_29.770",
        {
            "csv": DL / "best_validation_predictions.csv",
            "checkpoint": DL / "cattle_weight_cv2_best.pt",
            "deployable_expected": True,
        },
    ),
    (
        "Historical_22.471_DIAGNOSTIC_ONLY",
        {
            "csv": DL / "CV2_CAMPEAO" / "best_validation_predictions.csv",
            "checkpoint": None,
            "deployable_expected": False,
        },
    ),
])

N_FOLDS = 5
ALPHA_GRID = np.linspace(0.0, 1.0, 101)  # alpha = weight on BASE
EXPECTED_N = 495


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
        "within_10kg_pct": float((ae <= 10).mean() * 100.0),
        "within_20kg_pct": float((ae <= 20).mean() * 100.0),
    }


def stable_fold(uid):
    h = hashlib.sha256(f"CV25_EXISTING_ENSEMBLE|{uid}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) % N_FOLDS


def find_col(df, names):
    low = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def load_prediction_csv(path):
    df = pd.read_csv(path)

    uid_col = find_col(df, ["animal_uid", "uid"])
    y_col = find_col(
        df,
        ["actual_weight_kg", "true_weight_kg", "weight_kg", "y_true", "actual", "target"],
    )
    p_col = find_col(
        df,
        ["predicted_weight_kg", "prediction_kg", "pred_kg", "y_pred", "prediction", "predicted"],
    )

    if uid_col is None or y_col is None or p_col is None:
        raise RuntimeError(
            f"Could not identify uid/true/pred columns in {path}\n"
            f"Columns: {list(df.columns)}"
        )

    out = df[[uid_col, y_col, p_col]].copy()
    out.columns = ["animal_uid", "actual_weight_kg", "candidate_pred_kg"]
    out["animal_uid"] = out["animal_uid"].astype(str)
    return out


def choose_alpha(y, base, cand):
    best_alpha = None
    best_mae = float("inf")
    for a in ALPHA_GRID:
        p = a * base + (1.0 - a) * cand
        mae = float(np.mean(np.abs(p - y)))
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(a)
    return best_alpha, best_mae


def bootstrap_gain(y, baseline, candidate, n_boot=20000, seed=2501):
    y = np.asarray(y)
    d = np.abs(np.asarray(baseline) - y) - np.abs(np.asarray(candidate) - y)

    rng = np.random.default_rng(seed)
    n = len(d)
    vals = np.empty(n_boot, dtype=float)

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
    print("=" * 112)
    print("CV2.5 — EXISTING MODEL ENSEMBLE SEARCH — NO TRAINING")
    print("=" * 112)
    print("Work dir:", WORK)
    print("TEST 535: NOT USED / NOT LOADED / NOT INFERRED")
    print()

    if not BASE_TTA_CSV.exists():
        raise FileNotFoundError(BASE_TTA_CSV)

    base_df = pd.read_csv(BASE_TTA_CSV)

    required = [
        "animal_uid",
        "actual_weight_kg",
        "of_rear_flip_pred_kg",
        "ff_both_flip_pred_kg",
    ]
    missing = [c for c in required if c not in base_df.columns]
    if missing:
        raise RuntimeError(f"Missing columns in TTA CSV: {missing}")

    if len(base_df) != EXPECTED_N:
        raise RuntimeError(f"Expected {EXPECTED_N} rows, got {len(base_df)}")

    base_df = base_df.copy()
    base_df["animal_uid"] = base_df["animal_uid"].astype(str)

    y = base_df["actual_weight_kg"].to_numpy(float)
    base_pred = (
        0.70 * base_df["of_rear_flip_pred_kg"].to_numpy(float)
        + 0.30 * base_df["ff_both_flip_pred_kg"].to_numpy(float)
    )

    base_metrics = metrics(y, base_pred)
    folds = np.array([stable_fold(uid) for uid in base_df["animal_uid"]], dtype=int)

    print("BASE")
    print("Rule: 70% OF + 30% FF")
    print(
        f"MAE={base_metrics['mae_kg']:.6f} | "
        f"RMSE={base_metrics['rmse_kg']:.6f} | "
        f"R2={base_metrics['r2']:.6f} | "
        f"bias={base_metrics['bias_kg']:+.6f}"
    )
    print()

    all_summary = []
    oof_columns = {
        "animal_uid": base_df["animal_uid"].to_numpy(),
        "actual_weight_kg": y,
        "base_70_30_pred_kg": base_pred,
        "fold": folds,
    }

    for idx, (name, spec) in enumerate(CANDIDATES.items(), start=1):
        path = spec["csv"]

        print("=" * 112)
        print(name)
        print("=" * 112)
        print("CSV:", path)

        if not path.exists():
            print("SKIP: CSV not found.")
            print()
            continue

        cdf = load_prediction_csv(path)

        merged = base_df[["animal_uid", "actual_weight_kg"]].merge(
            cdf,
            on="animal_uid",
            how="inner",
            validate="one_to_one",
            suffixes=("_base", "_candidate"),
        )

        if len(merged) != EXPECTED_N:
            print(f"SKIP: UID merge returned {len(merged)} rows, expected {EXPECTED_N}.")
            print()
            continue

        # Reorder candidate prediction to exactly match base_df UID order.
        order = pd.DataFrame({"animal_uid": base_df["animal_uid"].astype(str)})
        cand_ordered = order.merge(
            cdf[["animal_uid", "candidate_pred_kg"]],
            on="animal_uid",
            how="left",
            validate="one_to_one",
        )

        if cand_ordered["candidate_pred_kg"].isna().any():
            print("SKIP: missing candidate predictions after UID alignment.")
            print()
            continue

        cand = cand_ordered["candidate_pred_kg"].to_numpy(float)

        cand_metrics = metrics(y, cand)

        err_base = base_pred - y
        err_cand = cand - y

        pearson_error = float(np.corrcoef(err_base, err_cand)[0, 1])
        pearson_pred = float(np.corrcoef(base_pred, cand)[0, 1])
        disagreement = np.abs(base_pred - cand)

        ckpt_exists = bool(spec["checkpoint"] and Path(spec["checkpoint"]).exists())
        deployable = bool(spec["deployable_expected"] and ckpt_exists)

        print(
            f"Candidate MAE={cand_metrics['mae_kg']:.6f} | "
            f"RMSE={cand_metrics['rmse_kg']:.6f} | "
            f"R2={cand_metrics['r2']:.6f}"
        )
        print(
            f"Error corr with BASE={pearson_error:.6f} | "
            f"Prediction corr={pearson_pred:.6f}"
        )
        print(
            f"Mean disagreement={disagreement.mean():.3f} kg | "
            f"P90 disagreement={np.percentile(disagreement, 90):.3f} kg"
        )
        print(
            f"Checkpoint exists={ckpt_exists} | "
            f"DEPLOYABLE NOW={'YES' if deployable else 'NO / DIAGNOSTIC'}"
        )

        oof = np.zeros(EXPECTED_N, dtype=float)
        fold_alphas = []
        fold_rows = []

        print("\n5-FOLD BLEND")
        for fold in range(N_FOLDS):
            dev = folds != fold
            hold = folds == fold

            alpha, dev_mae = choose_alpha(
                y[dev],
                base_pred[dev],
                cand[dev],
            )

            ph = alpha * base_pred[hold] + (1.0 - alpha) * cand[hold]
            mh = metrics(y[hold], ph)

            oof[hold] = ph
            fold_alphas.append(alpha)

            fold_rows.append({
                "fold": fold,
                "alpha_base": alpha,
                "weight_candidate": 1.0 - alpha,
                "development_mae_kg": dev_mae,
                "holdout_mae_kg": mh["mae_kg"],
            })

            print(
                f"  fold {fold}: BASE={alpha:.2f} CAND={1-alpha:.2f} | "
                f"dev={dev_mae:.4f} | hold={mh['mae_kg']:.4f}"
            )

        moof = metrics(y, oof)

        # Stable candidate = median selected BASE weight.
        stable_alpha = float(np.median(fold_alphas))
        stable_pred = stable_alpha * base_pred + (1.0 - stable_alpha) * cand
        mstable = metrics(y, stable_pred)

        # Direct full-validation optimum = diagnostic only.
        full_alpha, full_fit_mae = choose_alpha(y, base_pred, cand)
        full_pred = full_alpha * base_pred + (1.0 - full_alpha) * cand
        mfull = metrics(y, full_pred)

        boot = bootstrap_gain(
            y,
            base_pred,
            stable_pred,
            seed=2500 + idx,
        )

        print("\nRESULT")
        print(f"BASE MAE:                  {base_metrics['mae_kg']:.6f}")
        print(f"Candidate MAE:             {cand_metrics['mae_kg']:.6f}")
        print(f"OOF blend MAE:             {moof['mae_kg']:.6f}")
        print(f"OOF gain vs BASE:          {base_metrics['mae_kg']-moof['mae_kg']:+.6f}")
        print(
            f"Stable median blend:       BASE={stable_alpha:.2f} "
            f"CAND={1-stable_alpha:.2f}"
        )
        print(f"Stable full-val MAE:       {mstable['mae_kg']:.6f}")
        print(
            f"Direct-fit exploratory:    BASE={full_alpha:.2f} "
            f"CAND={1-full_alpha:.2f} | MAE={mfull['mae_kg']:.6f}"
        )
        print(
            f"Bootstrap stable vs BASE: gain={boot['observed_gain_kg']:+.6f} | "
            f"95% CI [{boot['ci95_low_kg']:+.6f}, {boot['ci95_high_kg']:+.6f}] | "
            f"Pbetter={100*boot['p_candidate_better']:.1f}%"
        )
        print()

        oof_columns[f"{name}_pred_kg"] = cand
        oof_columns[f"{name}_oof_blend_pred_kg"] = oof

        all_summary.append({
            "candidate": name,
            "csv": str(path),
            "checkpoint": str(spec["checkpoint"]) if spec["checkpoint"] else "",
            "checkpoint_exists": ckpt_exists,
            "deployable_now": deployable,
            "candidate_metrics": cand_metrics,
            "error_correlation_with_base": pearson_error,
            "prediction_correlation_with_base": pearson_pred,
            "mean_disagreement_kg": float(disagreement.mean()),
            "p90_disagreement_kg": float(np.percentile(disagreement, 90)),
            "fold_selected_alpha_base": fold_alphas,
            "oof_blend_metrics": moof,
            "oof_gain_vs_base_kg": float(base_metrics["mae_kg"] - moof["mae_kg"]),
            "stable_alpha_base_median": stable_alpha,
            "stable_weight_candidate": 1.0 - stable_alpha,
            "stable_full_validation_metrics_exploratory": mstable,
            "direct_full_validation_alpha_base_exploratory": full_alpha,
            "direct_full_validation_metrics_exploratory": mfull,
            "bootstrap_stable_vs_base": boot,
        })

    summary_df = pd.DataFrame([
        {
            "candidate": r["candidate"],
            "deployable_now": r["deployable_now"],
            "candidate_mae_kg": r["candidate_metrics"]["mae_kg"],
            "error_corr_with_base": r["error_correlation_with_base"],
            "oof_blend_mae_kg": r["oof_blend_metrics"]["mae_kg"],
            "oof_gain_vs_base_kg": r["oof_gain_vs_base_kg"],
            "stable_alpha_base": r["stable_alpha_base_median"],
            "stable_weight_candidate": r["stable_weight_candidate"],
            "stable_fullval_mae_kg_exploratory": r["stable_full_validation_metrics_exploratory"]["mae_kg"],
        }
        for r in all_summary
    ])

    if len(summary_df):
        summary_df = summary_df.sort_values("oof_blend_mae_kg")

    print("=" * 112)
    print("FINAL RANKING — PRIMARY = OOF BLEND MAE")
    print("=" * 112)
    if len(summary_df):
        print(summary_df.to_string(index=False))
    else:
        print("No candidates evaluated.")

    summary_df.to_csv(
        WORK / "cv25_existing_ensemble_ranking.csv",
        index=False,
    )
    pd.DataFrame(oof_columns).to_csv(
        WORK / "cv25_existing_ensemble_predictions.csv",
        index=False,
    )

    payload = {
        "experiment": "CV2.5 existing-model ensemble search without training",
        "base_rule": "0.70*OF + 0.30*FF",
        "base_metrics": base_metrics,
        "test_used": False,
        "candidates": all_summary,
    }

    (WORK / "cv25_existing_ensemble_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    print()
    print("Saved:")
    print(WORK / "cv25_existing_ensemble_ranking.csv")
    print(WORK / "cv25_existing_ensemble_predictions.csv")
    print(WORK / "cv25_existing_ensemble_summary.json")
    print()
    print("TEST 535: STILL COMPLETELY BLOCKED.")


if __name__ == "__main__":
    main()
