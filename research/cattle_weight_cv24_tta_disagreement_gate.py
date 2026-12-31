#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.4 — TTA DISAGREEMENT GATE — NO TRAINING

Uses only:
    cv21_tta_validation_predictions.csv

Idea:
- OF = side original + rear flipped
- FF = side flipped + rear flipped
- stable blend from CV2.3 = 70% OF + 30% FF
- disagreement = abs(OF - FF)

We test whether disagreement can decide when to use:
    A) OF
    B) 70/30 blend

Rule selection is cross-fitted:
- choose rule + threshold on 4 folds
- apply once to the held-out fold
- aggregate into OOF predictions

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


THRESHOLDS_KG = np.array(
    [0.5, 1, 2, 3, 4, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 40],
    dtype=np.float64,
)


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
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias_kg": float(err.mean()),
        "within_5kg_pct": float((ae <= 5).mean() * 100),
        "within_10kg_pct": float((ae <= 10).mean() * 100),
        "within_20kg_pct": float((ae <= 20).mean() * 100),
    }


def stable_fold(uid, k):
    h = hashlib.sha256(f"CV24_GATE|{uid}".encode("utf-8")).hexdigest()
    return int(h[:16], 16) % k


def apply_rule(of, blend, disagreement, threshold, direction):
    """
    direction:
      high_blend -> low disagreement: OF, high disagreement: blend
      low_blend  -> low disagreement: blend, high disagreement: OF
    """
    if direction == "high_blend":
        return np.where(disagreement >= threshold, blend, of)
    if direction == "low_blend":
        return np.where(disagreement < threshold, blend, of)
    raise ValueError(direction)


def choose_rule(y, of, blend, disagreement):
    best = None

    # Include constant baselines as admissible simple rules.
    candidates = [
        ("always_OF", None, of),
        ("always_70_30", None, blend),
    ]

    for t in THRESHOLDS_KG:
        candidates.append(
            ("high_blend", float(t),
             apply_rule(of, blend, disagreement, t, "high_blend"))
        )
        candidates.append(
            ("low_blend", float(t),
             apply_rule(of, blend, disagreement, t, "low_blend"))
        )

    best_mae = float("inf")
    for direction, threshold, p in candidates:
        mae = float(np.mean(np.abs(p - y)))
        if mae < best_mae:
            best_mae = mae
            best = {
                "direction": direction,
                "threshold": threshold,
                "mae": mae,
            }

    return best


def predict_rule(rule, of, blend, disagreement):
    d = rule["direction"]
    t = rule["threshold"]

    if d == "always_OF":
        return of.copy()
    if d == "always_70_30":
        return blend.copy()
    return apply_rule(of, blend, disagreement, t, d)


def bootstrap_gain(y, base, candidate, n_boot=20000, seed=2401):
    y = np.asarray(y)
    d = np.abs(np.asarray(base) - y) - np.abs(np.asarray(candidate) - y)
    rng = np.random.default_rng(seed)
    n = len(d)
    vals = np.empty(n_boot)
    for i in range(0, n_boot, 500):
        c = min(500, n_boot - i)
        idx = rng.integers(0, n, size=(c, n))
        vals[i:i+c] = d[idx].mean(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "observed_gain_kg": float(d.mean()),
        "ci95_low_kg": float(lo),
        "ci95_high_kg": float(hi),
        "p_candidate_better": float(np.mean(vals > 0)),
    }


def bin_name(w):
    w = float(w)
    if w < 100: return "<100"
    if w < 125: return "100-124"
    if w < 150: return "125-149"
    if w < 175: return "150-174"
    if w < 200: return "175-199"
    if w < 250: return "200-249"
    return "250+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="cv21_tta_validation_predictions.csv")
    ap.add_argument("--output-dir", default=".")
    ap.add_argument("--folds", type=int, default=5)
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
    uniform = df["tta_uniform4_pred_kg"].to_numpy(float)
    of = df["of_rear_flip_pred_kg"].to_numpy(float)
    ff = df["ff_both_flip_pred_kg"].to_numpy(float)

    blend = 0.70 * of + 0.30 * ff
    disagreement = np.abs(of - ff)

    folds = np.array([
        stable_fold(uid, args.folds)
        for uid in df["animal_uid"].astype(str)
    ], dtype=int)

    print("=" * 108)
    print("CV2.4 — TTA DISAGREEMENT GATE — NO TRAINING")
    print("=" * 108)
    print("Validation:", len(df))
    print("Signal: |OF - FF|")
    print("Actions: OF or fixed 70% OF + 30% FF")
    print("Candidate thresholds (kg):", THRESHOLDS_KG.tolist())
    print("TEST 535: NOT USED / NOT LOADED / NOT INFERRED")
    print()

    refs = {
        "CV2": cv2,
        "Uniform4": uniform,
        "OF rear-only": of,
        "70/30 OF-FF": blend,
    }
    print("REFERENCES")
    for name, p in refs.items():
        m = metrics(y, p)
        print(
            f"{name:18s} | MAE={m['mae_kg']:.6f} | "
            f"RMSE={m['rmse_kg']:.6f} | R2={m['r2']:.6f}"
        )

    print()
    print("DISAGREEMENT DIAGNOSTIC")
    print(
        f"mean={disagreement.mean():.3f}kg | "
        f"median={np.median(disagreement):.3f}kg | "
        f"p75={np.percentile(disagreement,75):.3f}kg | "
        f"p90={np.percentile(disagreement,90):.3f}kg | "
        f"max={disagreement.max():.3f}kg"
    )

    # Oracle diagnostic only: choose better OF or blend using truth.
    ae_of = np.abs(of - y)
    ae_blend = np.abs(blend - y)
    oracle = np.where(ae_blend < ae_of, blend, of)
    moracle = metrics(y, oracle)

    print(
        f"Oracle OF-vs-blend MAE (diagnostic only, NOT deployable): "
        f"{moracle['mae_kg']:.6f} kg"
    )

    print()
    print("=" * 108)
    print("5-FOLD CROSS-FITTED GATE")
    print("=" * 108)

    oof = np.zeros(len(df), dtype=float)
    fold_rows = []
    selected = []

    for fold in range(args.folds):
        dev = folds != fold
        hold = folds == fold

        rule = choose_rule(
            y[dev], of[dev], blend[dev], disagreement[dev]
        )
        ph = predict_rule(
            rule, of[hold], blend[hold], disagreement[hold]
        )
        mh = metrics(y[hold], ph)

        oof[hold] = ph
        selected.append(rule)

        fold_rows.append({
            "fold": int(fold),
            "development_n": int(dev.sum()),
            "holdout_n": int(hold.sum()),
            "direction": rule["direction"],
            "threshold_kg": rule["threshold"],
            "development_mae_kg": rule["mae"],
            "holdout_mae_kg": mh["mae_kg"],
            "holdout_rmse_kg": mh["rmse_kg"],
            "holdout_r2": mh["r2"],
        })

        print(
            f"Fold {fold} | rule={rule['direction']} "
            f"threshold={rule['threshold']} | "
            f"dev MAE={rule['mae']:.4f} | "
            f"hold MAE={mh['mae_kg']:.4f}"
        )

    moof = metrics(y, oof)
    mcv2 = metrics(y, cv2)
    muniform = metrics(y, uniform)
    mof = metrics(y, of)
    mblend = metrics(y, blend)

    print()
    print("=" * 108)
    print("OOF RESULT — PRIMARY")
    print("=" * 108)
    print(f"CV2 MAE:                  {mcv2['mae_kg']:.6f} kg")
    print(f"Uniform4 MAE:             {muniform['mae_kg']:.6f} kg")
    print(f"OF rear-only MAE:         {mof['mae_kg']:.6f} kg")
    print(f"70/30 blend MAE:          {mblend['mae_kg']:.6f} kg")
    print(f"Cross-fitted gate MAE:    {moof['mae_kg']:.6f} kg")
    print(f"Gain vs CV2:              {mcv2['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"Gain vs Uniform4:         {muniform['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"Gain vs OF:               {mof['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"Gain vs 70/30:            {mblend['mae_kg']-moof['mae_kg']:+.6f} kg")
    print(f"OOF RMSE:                 {moof['rmse_kg']:.6f} kg")
    print(f"OOF R2:                   {moof['r2']:.6f}")
    print(f"OOF bias:                 {moof['bias_kg']:+.6f} kg")

    # Majority/median stable deployment rule if the folds agree enough.
    dirs = [r["direction"] for r in selected]
    from collections import Counter
    majority_dir, majority_count = Counter(dirs).most_common(1)[0]

    compatible_thresholds = [
        r["threshold"] for r in selected
        if r["direction"] == majority_dir and r["threshold"] is not None
    ]

    if majority_dir in ("always_OF", "always_70_30"):
        deployment_rule = {
            "direction": majority_dir,
            "threshold": None,
        }
    elif compatible_thresholds:
        deployment_rule = {
            "direction": majority_dir,
            "threshold": float(np.median(compatible_thresholds)),
        }
    else:
        deployment_rule = {
            "direction": "always_70_30",
            "threshold": None,
        }

    deploy = predict_rule(
        deployment_rule, of, blend, disagreement
    )
    mdeploy = metrics(y, deploy)

    print()
    print("=" * 108)
    print("STABLE DEPLOYMENT RULE")
    print("=" * 108)
    print("Fold-selected rules:")
    for i, r in enumerate(selected):
        print(f"  fold {i}: {r['direction']} / {r['threshold']}")
    print(
        f"Majority: {majority_dir} ({majority_count}/{args.folds})"
    )
    print("Deployment rule:", deployment_rule)
    print(f"Full-validation MAE: {mdeploy['mae_kg']:.6f} kg")

    b1 = bootstrap_gain(y, cv2, deploy, seed=2401)
    b2 = bootstrap_gain(y, uniform, deploy, seed=2402)
    b3 = bootstrap_gain(y, of, deploy, seed=2403)
    b4 = bootstrap_gain(y, blend, deploy, seed=2404)

    print()
    print("PAIRED BOOTSTRAP — DEPLOYMENT RULE")
    for label, b in [
        ("vs CV2", b1),
        ("vs Uniform4", b2),
        ("vs OF", b3),
        ("vs 70/30", b4),
    ]:
        print(
            f"{label:14s} | gain={b['observed_gain_kg']:+.6f} | "
            f"95% CI [{b['ci95_low_kg']:+.6f}, {b['ci95_high_kg']:+.6f}] | "
            f"Pbetter={100*b['p_candidate_better']:.1f}%"
        )

    # Bin diagnostics OOF
    res = df.copy()
    res["cv24_fold"] = folds
    res["tta_disagreement_of_ff_kg"] = disagreement
    res["cv24_oof_pred_kg"] = oof
    res["cv24_deployment_pred_kg"] = deploy
    res["weight_bin_cv24"] = res["actual_weight_kg"].map(bin_name)

    bin_rows = []
    for label, g in res.groupby("weight_bin_cv24", sort=False):
        a = metrics(g.actual_weight_kg, g.saved_cv2_pred_kg)
        b = metrics(g.actual_weight_kg, g.tta_uniform4_pred_kg)
        c = metrics(g.actual_weight_kg, g.cv24_oof_pred_kg)
        bin_rows.append({
            "weight_bin": label,
            "n": len(g),
            "cv2_mae_kg": a["mae_kg"],
            "uniform4_mae_kg": b["mae_kg"],
            "cv24_oof_mae_kg": c["mae_kg"],
            "gain_vs_cv2_kg": a["mae_kg"] - c["mae_kg"],
            "gain_vs_uniform4_kg": b["mae_kg"] - c["mae_kg"],
        })
    bin_df = pd.DataFrame(bin_rows)

    print()
    print("=" * 108)
    print("OOF BY WEIGHT BIN")
    print("=" * 108)
    print(bin_df.to_string(index=False))

    pd.DataFrame(fold_rows).to_csv(
        out / "cv24_disagreement_gate_folds.csv", index=False
    )
    res.to_csv(
        out / "cv24_disagreement_gate_predictions.csv", index=False
    )
    bin_df.to_csv(
        out / "cv24_disagreement_gate_bins.csv", index=False
    )

    summary = {
        "experiment": "CV2.4 TTA disagreement gate without training",
        "validation_n": len(df),
        "test_used": False,
        "signal": "abs(OF-FF)",
        "actions": ["OF", "0.70*OF+0.30*FF"],
        "thresholds_kg": THRESHOLDS_KG.tolist(),
        "selected_rules": selected,
        "primary_oof_metrics": moof,
        "deployment_rule": deployment_rule,
        "deployment_full_validation_metrics_exploratory": mdeploy,
        "oracle_of_vs_blend_diagnostic": moracle,
        "bootstrap_vs_cv2": b1,
        "bootstrap_vs_uniform4": b2,
        "bootstrap_vs_of": b3,
        "bootstrap_vs_70_30": b4,
    }
    (out / "cv24_disagreement_gate_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 108)
    print("CV2.4 FINISHED")
    print("=" * 108)
    print(f"Primary OOF MAE: {moof['mae_kg']:.6f} kg")
    print("Deployment:", deployment_rule)
    print(f"Deployment full-validation MAE: {mdeploy['mae_kg']:.6f} kg")
    print("TEST 535: STILL COMPLETELY BLOCKED.")


if __name__ == "__main__":
    main()
