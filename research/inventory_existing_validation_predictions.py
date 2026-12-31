#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Inventory all validation prediction CSVs under Downloads.

NO TRAINING.
NO IMAGE INFERENCE.
NO KAGGLE.
NO TEST inference.

Purpose:
- Find every 495-row validation-prediction CSV already present locally.
- Compute MAE/RMSE/R2.
- Check whether animal_uid sets match.
- Detect duplicate prediction files.
- Produce a clean inventory for the next ensemble experiment.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("..")
OUT = ROOT / "research" / "existing_prediction_inventory.csv"
OUT_JSON = ROOT / "research" / "existing_prediction_inventory.json"


UID_CANDIDATES = [
    "animal_uid",
    "uid",
]

TRUE_CANDIDATES = [
    "actual_weight_kg",
    "true_weight_kg",
    "weight_kg",
    "y_true",
    "actual",
    "target",
]

PRED_CANDIDATES = [
    "predicted_weight_kg",
    "prediction_kg",
    "pred_kg",
    "y_pred",
    "prediction",
    "predicted",
]


def first_existing(columns, candidates):
    cols = {str(c).lower(): c for c in columns}
    for c in candidates:
        if c.lower() in cols:
            return cols[c.lower()]
    return None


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
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias_kg": float(err.mean()),
    }


def hash_strings(values):
    text = "\n".join(map(str, values))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def hash_floats(values):
    arr = np.asarray(values, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def main():
    print("=" * 110)
    print("LOCAL EXISTING PREDICTION INVENTORY — NO TRAINING")
    print("=" * 110)
    print("Scanning:", ROOT)
    print()

    rows = []
    scanned = 0

    for path in ROOT.rglob("*.csv"):
        scanned += 1

        # Skip our own inventory outputs if rerun.
        if path.resolve() in {OUT.resolve(), OUT_JSON.resolve()}:
            continue

        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        if len(df) != 495:
            continue

        uid_col = first_existing(df.columns, UID_CANDIDATES)
        true_col = first_existing(df.columns, TRUE_CANDIDATES)
        pred_col = first_existing(df.columns, PRED_CANDIDATES)

        if true_col is None or pred_col is None:
            continue

        try:
            y = pd.to_numeric(df[true_col], errors="raise").to_numpy(np.float64)
            p = pd.to_numeric(df[pred_col], errors="raise").to_numpy(np.float64)
        except Exception:
            continue

        if not np.isfinite(y).all() or not np.isfinite(p).all():
            continue

        m = metrics(y, p)

        if uid_col is not None:
            uids = df[uid_col].astype(str).tolist()
            uid_set_hash = hash_strings(sorted(uids))
            uid_order_hash = hash_strings(uids)
        else:
            uid_set_hash = ""
            uid_order_hash = ""

        pred_hash = hash_floats(p)
        truth_hash = hash_floats(y)

        rows.append({
            "path": str(path),
            "filename": path.name,
            "rows": len(df),
            "uid_column": uid_col or "",
            "true_column": true_col,
            "pred_column": pred_col,
            "mae_kg": m["mae_kg"],
            "rmse_kg": m["rmse_kg"],
            "r2": m["r2"],
            "bias_kg": m["bias_kg"],
            "uid_set_hash": uid_set_hash,
            "uid_order_hash": uid_order_hash,
            "truth_hash": truth_hash,
            "prediction_hash": pred_hash,
        })

    inv = pd.DataFrame(rows)

    print("CSV files scanned:", scanned)
    print("495-row prediction CSVs found:", len(inv))

    if len(inv) == 0:
        print("\nNo suitable prediction CSVs found.")
        return

    inv = inv.sort_values(["mae_kg", "path"]).reset_index(drop=True)

    # Mark exact prediction duplicates.
    counts = inv["prediction_hash"].value_counts()
    inv["prediction_duplicate_count"] = inv["prediction_hash"].map(counts)

    # Mark whether validation animal set matches the most common UID set.
    nonempty = inv[inv["uid_set_hash"] != ""]
    common_uid_hash = ""
    if len(nonempty):
        common_uid_hash = nonempty["uid_set_hash"].value_counts().index[0]
    inv["matches_common_uid_set"] = (
        (inv["uid_set_hash"] == common_uid_hash) if common_uid_hash else False
    )

    display_cols = [
        "mae_kg",
        "rmse_kg",
        "r2",
        "bias_kg",
        "prediction_duplicate_count",
        "matches_common_uid_set",
        "path",
    ]

    pd.set_option("display.max_colwidth", 140)
    pd.set_option("display.width", 240)

    print()
    print("=" * 110)
    print("FOUND PREDICTION FILES — SORTED BY MAE")
    print("=" * 110)
    print(inv[display_cols].to_string(index=False))

    print()
    print("=" * 110)
    print("UNIQUE PREDICTION SETS")
    print("=" * 110)

    unique = inv.drop_duplicates("prediction_hash").copy()
    print(
        unique[
            ["mae_kg", "rmse_kg", "r2", "matches_common_uid_set", "path"]
        ].to_string(index=False)
    )

    inv.to_csv(OUT, index=False)

    payload = {
        "root": str(ROOT),
        "csv_files_scanned": scanned,
        "prediction_csvs_found": int(len(inv)),
        "unique_prediction_sets": int(inv["prediction_hash"].nunique()),
        "common_uid_set_hash": common_uid_hash,
        "items": inv.to_dict(orient="records"),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print()
    print("Saved:")
    print(OUT)
    print(OUT_JSON)
    print()
    print("TEST 535: NOT USED / NOT INFERRED.")


if __name__ == "__main__":
    main()
