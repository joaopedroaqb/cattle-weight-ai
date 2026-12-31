#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
from pathlib import Path

import kagglehub

TARGET_MAE = 22.471335031083562

NOTEBOOKS = [
    "joaopedroaqb12/gptapibeforeanalysis",
    "joaopedroaqb12/notebookb60e7987ce",
    "joaopedroaqb12/notebook097aae0b39",
]

CANDIDATE_SUMMARIES = [
    "cattle_weight_cv2_onecell/training_summary.json",
    "cattle_weight_cv3_balanced/training_summary.json",
]

TARGET_FILES = [
    "cattle_weight_cv2_onecell/cattle_weight_cv2_best.pt",
    "cattle_weight_cv2_onecell/best_validation_predictions.csv",
    "cattle_weight_cv2_onecell/animals_with_split.csv",
    "cattle_weight_cv2_onecell/training_history.csv",
    "cattle_weight_cv2_onecell/training_summary.json",
]


def find_file(root: Path, name: str):
    matches = list(root.rglob(name))
    return matches[0] if matches else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-version", type=int, default=30)
    ap.add_argument("--start-version", type=int, default=1)
    ap.add_argument(
        "--output-dir",
        default=str(Path("..") / "CV2_22471_RECOVERED_ALL"),
    )
    ap.add_argument("--tolerance", type=float, default=0.003)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scan_root = out / "_scan"
    scan_root.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("SEARCHING ALL USER KAGGLE NOTEBOOKS FOR CV2 MAE 22.471335")
    print("=" * 110)
    print("Target MAE:", TARGET_MAE)
    print("Versions:", args.start_version, "to", args.max_version)
    print()

    found = []

    for notebook in NOTEBOOKS:
        slug = notebook.split("/")[-1]
        print()
        print("#" * 110)
        print("NOTEBOOK:", notebook)
        print("#" * 110)

        consecutive_404 = 0

        for version in range(args.start_version, args.max_version + 1):
            version_had_any_summary = False
            version_missing = True

            for summary_rel in CANDIDATE_SUMMARIES:
                vdir = scan_root / slug / f"v{version}" / summary_rel.split("/")[0]
                vdir.mkdir(parents=True, exist_ok=True)

                handle = f"{notebook}/versions/{version}"
                try:
                    kagglehub.notebook_output_download(
                        handle,
                        path=summary_rel,
                        output_dir=str(vdir),
                        force_download=True,
                    )
                    version_missing = False
                    summary_path = find_file(vdir, "training_summary.json")
                    if not summary_path:
                        continue

                    data = json.loads(summary_path.read_text(encoding="utf-8"))
                    val = data.get("validation", {})
                    mae = val.get("mae_kg")
                    if mae is None:
                        continue

                    version_had_any_summary = True
                    epoch = data.get("best_epoch")
                    stage = data.get("best_stage")
                    print(
                        f"[v{version:03d}] {summary_rel} | "
                        f"MAE={float(mae):.9f} | epoch={epoch} | stage={stage}"
                    )

                    if abs(float(mae) - TARGET_MAE) <= args.tolerance:
                        found.append((notebook, version, summary_rel, data))

                except Exception as e:
                    msg = str(e)
                    # KaggleHub throws 404 for a non-existent notebook version/output.
                    if "404" not in msg and "not found" not in msg.lower():
                        print(
                            f"[v{version:03d}] {summary_rel} | ERROR: "
                            + msg.replace("\n", " ")[:160]
                        )

            if version_missing:
                consecutive_404 += 1
            else:
                consecutive_404 = 0

            # Avoid printing/checking dozens of obviously non-existent versions.
            if consecutive_404 >= 4 and version >= 5:
                print(f"Stopping {notebook}: 4 consecutive missing versions.")
                break

    print()
    print("=" * 110)

    if not found:
        print("TARGET NOT FOUND.")
        print("If needed, rerun with a wider version range.")
        return

    print(f"FOUND {len(found)} MATCH(ES)")
    print("=" * 110)

    for i, (notebook, version, summary_rel, data) in enumerate(found, 1):
        print()
        print(f"[{i}] {notebook} / version {version}")
        print(json.dumps(data, indent=2))

        slug = notebook.split("/")[-1]
        exact = out / f"MATCH_{i}_{slug}_v{version}"
        if exact.exists():
            shutil.rmtree(exact, ignore_errors=True)
        exact.mkdir(parents=True, exist_ok=True)

        handle = f"{notebook}/versions/{version}"
        for rel in TARGET_FILES:
            print("Downloading:", rel)
            try:
                kagglehub.notebook_output_download(
                    handle,
                    path=rel,
                    output_dir=str(exact),
                    force_download=True,
                )
            except Exception as e:
                print("  ERROR:", str(e).replace("\n", " ")[:180])

        print("Saved under:", exact)

    print()
    print("Finished. Verify the MAE stored inside each downloaded .pt before using it.")


if __name__ == "__main__":
    main()
