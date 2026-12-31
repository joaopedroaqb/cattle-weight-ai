#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import json
import shutil

import kagglehub
import pandas as pd
import torch

NOTEBOOK = "joaopedroaqb12/gptapibeforeanalysis/versions/1"
FILES = [
    "cattle_weight_cv2_onecell/cattle_weight_cv2_best.pt",
    "cattle_weight_cv2_onecell/best_validation_predictions.csv",
    "cattle_weight_cv2_onecell/animals_with_split.csv",
    "cattle_weight_cv2_onecell/training_history.csv",
    "cattle_weight_cv2_onecell/training_summary.json",
]

OUT = Path("..") / "models/cv2"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 100)
print("RECOVER CV2 REPRODUCIBLE — KAGGLE VERSION 1")
print("=" * 100)
print("Notebook:", NOTEBOOK)
print("Output:", OUT)

for rel in FILES:
    print("\nDownloading:", rel)
    kagglehub.notebook_output_download(
        NOTEBOOK,
        path=rel,
        output_dir=str(OUT),
        force_download=True,
    )

def find(name):
    ms = list(OUT.rglob(name))
    if not ms:
        raise FileNotFoundError(name)
    return ms[0]

pt = find("cattle_weight_cv2_best.pt")
pred_csv = find("best_validation_predictions.csv")
split_csv = find("animals_with_split.csv")
summary_json = find("training_summary.json")

ckpt = torch.load(pt, map_location="cpu", weights_only=False)
pred = pd.read_csv(pred_csv)
csv_mae = float((pred["predicted_weight_kg"] - pred["actual_weight_kg"]).abs().mean())
ckpt_mae = float(ckpt["validation_metrics"]["mae_kg"])
summary = json.loads(summary_json.read_text(encoding="utf-8"))
summary_mae = float(summary["validation"]["mae_kg"])

print("\n" + "=" * 100)
print("VERIFICATION")
print("=" * 100)
print("Checkpoint:", pt)
print("Predictions:", pred_csv)
print("Split:", split_csv)
print("Epoch:", ckpt.get("epoch"))
print("Stage:", ckpt.get("stage"))
print(f"Checkpoint MAE: {ckpt_mae:.12f}")
print(f"CSV MAE:        {csv_mae:.12f}")
print(f"Summary MAE:    {summary_mae:.12f}")
print("Pred rows:", len(pred))

if len(pred) != 495:
    raise RuntimeError(f"Expected 495 validation predictions, got {len(pred)}")
if abs(ckpt_mae - csv_mae) > 0.01 or abs(summary_mae - csv_mae) > 0.01:
    raise RuntimeError("Artifacts do NOT belong to the same run (MAEs differ).")

# flatten exact files into OUT root for easy use
for src in [pt, pred_csv, split_csv, find("training_history.csv"), summary_json]:
    dst = OUT / src.name
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)

print("\nOK: exact paired artifacts recovered.")
print("Use this folder as --cv2-root:")
print(OUT)
