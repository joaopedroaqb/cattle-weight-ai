#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
from pathlib import Path

import kagglehub

TARGET_MAE = 22.471335031083562
NOTEBOOK = "joaopedroaqb12/gptapibeforeanalysis"
SUMMARY_REL = "cattle_weight_cv2_onecell/training_summary.json"
CHECKPOINT_REL = "cattle_weight_cv2_onecell/cattle_weight_cv2_best.pt"
PREDS_REL = "cattle_weight_cv2_onecell/best_validation_predictions.csv"
SPLIT_REL = "cattle_weight_cv2_onecell/animals_with_split.csv"


def find_file(root: Path, name: str):
    matches = list(root.rglob(name))
    return matches[0] if matches else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-version", type=int, default=80)
    ap.add_argument("--start-version", type=int, default=1)
    ap.add_argument(
        "--output-dir",
        default=str(Path("..") / "CV2_22471_RECOVERED"),
    )
    ap.add_argument("--tolerance", type=float, default=0.003)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scan_root = out / "_version_scan"
    scan_root.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("KAGGLE CV2 22.471 CHECKPOINT RECOVERY")
    print("=" * 100)
    print("Notebook:", NOTEBOOK)
    print("Target MAE:", TARGET_MAE)
    print("Version range:", args.start_version, "to", args.max_version)
    print("Output:", out)
    print()

    found_version = None
    found_summary = None

    for version in range(args.start_version, args.max_version + 1):
        vdir = scan_root / f"v{version}"
        if vdir.exists():
            shutil.rmtree(vdir, ignore_errors=True)
        vdir.mkdir(parents=True, exist_ok=True)

        handle = f"{NOTEBOOK}/versions/{version}"
        print(f"[v{version:03d}] checking...", end=" ", flush=True)

        try:
            kagglehub.notebook_output_download(
                handle,
                path=SUMMARY_REL,
                output_dir=str(vdir),
                force_download=True,
            )
            summary_path = find_file(vdir, "training_summary.json")
            if not summary_path:
                print("no training_summary.json")
                continue

            data = json.loads(summary_path.read_text(encoding="utf-8"))
            val = data.get("validation", {})
            mae = val.get("mae_kg")
            best_epoch = data.get("best_epoch")
            best_stage = data.get("best_stage")

            if mae is None:
                print("summary without validation.mae_kg")
                continue

            print(
                f"MAE={float(mae):.6f} | epoch={best_epoch} | stage={best_stage}"
            )

            if abs(float(mae) - TARGET_MAE) <= args.tolerance:
                found_version = version
                found_summary = data
                break

        except Exception as e:
            msg = str(e).replace("\n", " ")
            if len(msg) > 120:
                msg = msg[:117] + "..."
            print("skip:", msg)

    if found_version is None:
        print()
        print("NOT FOUND in scanned version range.")
        print("Try again with a higher --max-version.")
        return

    print()
    print("=" * 100)
    print("MATCH FOUND")
    print("=" * 100)
    print("VERSION:", found_version)
    print("SUMMARY:", json.dumps(found_summary, indent=2))
    print()

    exact_dir = out / f"version_{found_version}"
    if exact_dir.exists():
        shutil.rmtree(exact_dir, ignore_errors=True)
    exact_dir.mkdir(parents=True, exist_ok=True)

    handle = f"{NOTEBOOK}/versions/{found_version}"
    files = [
        SUMMARY_REL,
        CHECKPOINT_REL,
        PREDS_REL,
        SPLIT_REL,
    ]

    for rel in files:
        print("Downloading:", rel)
        try:
            kagglehub.notebook_output_download(
                handle,
                path=rel,
                output_dir=str(exact_dir),
                force_download=True,
            )
        except Exception as e:
            print("  ERROR:", e)

    print()
    print("=" * 100)
    print("DOWNLOAD FINISHED")
    print("=" * 100)

    for name in [
        "cattle_weight_cv2_best.pt",
        "best_validation_predictions.csv",
        "animals_with_split.csv",
        "training_summary.json",
    ]:
        p = find_file(exact_dir, name)
        print(name, "=>", p if p else "NOT FOUND")

    print()
    print("Next: verify that the .pt itself reports MAE ~22.471335 before using it.")


if __name__ == "__main__":
    main()
