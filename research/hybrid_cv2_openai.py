# -*- coding: utf-8 -*-
"""
CATTLE WEIGHT â€” HYBRID CV2 + OPENAI VISION REVIEWER

Goal:
    Test whether a vision-capable OpenAI model can improve the CURRENT best
    ConvNeXt CV2 predictions (validation MAE = 22.471 kg).

Important methodology:
    - Uses ONLY VALIDATION animals.
    - TEST (535 animals) is never loaded for evaluation.
    - The true weight is NEVER sent to the OpenAI API.
    - Image filenames/paths are NEVER sent to the OpenAI API because they encode weight.
    - The API receives only:
        * side image bytes
        * rear image bytes
        * sex
        * ConvNeXt CV2 prediction
    - Results are cached after every successful request.
    - You can stop and restart safely; completed animals are skipped.

Default:
    - 60-animal deterministic pilot.
    - Model: gpt-5.6-luna
    - Then, if promising, run all 495 VALIDATION animals.

Install:
    py -m pip install -U openai pandas numpy pillow

API key:
    set OPENAI_API_KEY=YOUR_KEY_HERE

Run pilot:
    py hybrid_cv2_openai.py --limit 60

Run all validation:
    py hybrid_cv2_openai.py --all
"""

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from openai import OpenAI


BASELINE_FULL_MAE = 22.47133503108356
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")
DEFAULT_SEED = 20260907

DATASET_FOLDER_NAME = "www.acmeai.tech Dataset - BMGF-LivestockWeight-CV"


SYSTEM_INSTRUCTION = """You are a secondary visual reviewer for cattle live-weight estimation.

A specialized computer-vision model has already produced a weight estimate.
Your job is NOT to replace it blindly. Inspect the two cattle photographs and
decide whether the computer-vision estimate appears visually too low, too high,
or reasonable.

Use only visible morphology: overall frame size, body depth, torso volume,
hindquarter development, muscling, body condition, and the relationship between
side and rear views.

Do not infer hidden metadata.
Do not assume the image filename, dataset batch, true weight, or any other label.
The true weight is intentionally unavailable.

Return JSON only, with exactly these fields:
{
  "visual_estimate_kg": number,
  "recommended_adjustment_kg": number,
  "confidence": number
}

Rules:
- visual_estimate_kg: your independent visual estimate, in kg.
- recommended_adjustment_kg: signed correction to the CV estimate.
  Negative means reduce the CV estimate; positive means increase it.
- Keep recommended_adjustment_kg within -25 to +25 kg.
- confidence must be between 0 and 1.
- Prefer small corrections when uncertain.
- No explanation and no markdown.
"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=60,
                   help="Number of deterministic VALIDATION animals for the pilot.")
    p.add_argument("--all", action="store_true",
                   help="Run all 495 VALIDATION animals.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--cv2-root", default=None)
    p.add_argument("--max-image-side", type=int, default=768)
    p.add_argument("--jpeg-quality", type=int, default=85)
    return p.parse_args()


def find_cv2_root(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))

    home = Path.home()
    candidates.extend([
        home / "Downloads" / "cattle_weight_cv2_output" / "cattle_weight_cv2_onecell",
        home / "Downloads" / "cattle_weight_models_backup" / "cattle_weight_cv2_output" / "cattle_weight_cv2_onecell",
    ])

    required = {"best_validation_predictions.csv", "animals_with_split.csv"}

    for c in candidates:
        if c.exists() and all((c / x).exists() for x in required):
            return c

    raise FileNotFoundError(
        "Could not find the CV2 output folder automatically.\n"
        "Expected something like:\n"
        r"../data/cattle_weight_cv2_output/cattle_weight_cv2_onecell"
        "\nUse --cv2-root to specify it."
    )


def find_dataset_root(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))

    env = os.environ.get("CATTLE_DATASET_ROOT")
    if env:
        candidates.append(Path(env))

    home = Path.home()
    candidates.extend([
        home / "Downloads" / "data/archive" / DATASET_FOLDER_NAME,
        home / "Downloads" / DATASET_FOLDER_NAME,
    ])

    # Also check known historical Windows profiles if they exist.
    if os.name == "nt":
        candidates.extend([
            Path(r"../data/archive") / DATASET_FOLDER_NAME,
            Path(r"../data/archive") / DATASET_FOLDER_NAME,
            Path(r"..") / DATASET_FOLDER_NAME,
            Path(r"..") / DATASET_FOLDER_NAME,
        ])

    for c in candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        "Could not find the raw cattle dataset automatically.\n"
        "Use --dataset-root with the folder:\n"
        f"{DATASET_FOLDER_NAME}"
    )


def remote_to_local(remote_path, dataset_root):
    """
    Convert the Kaggle path recorded in animals_with_split.csv to the
    equivalent local path without exposing the path to the API.
    """
    s = str(remote_path).replace("\\", "/")
    marker = DATASET_FOLDER_NAME + "/"
    if marker in s:
        suffix = s.split(marker, 1)[1]
        candidate = dataset_root.joinpath(*suffix.split("/"))
        if candidate.exists():
            return candidate

    # Fallback: recursively locate by basename.
    basename = Path(s).name
    matches = list(dataset_root.rglob(basename))
    if not matches:
        raise FileNotFoundError(f"Image not found locally: {basename}")

    # Prefer Vector because that was the selected source in the catalog.
    vector = [m for m in matches if "vector" in {p.lower() for p in m.parts}]
    return vector[0] if vector else matches[0]


def image_to_data_url(path, max_side=768, quality=85):
    """
    Reads only image bytes. No filename/path is sent to the API.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS
            )

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return "data:image/jpeg;base64," + b64


def extract_json(text):
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    # Robust fallback if the model wraps the object.
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in model response: {text[:300]!r}")
    return json.loads(m.group(0))


def call_reviewer(client, model, sex, cv_prediction, side_url, rear_url):
    # CRITICAL: true weight and filenames are not present here.
    user_text = (
        f"Sex: {sex if sex in ('F', 'M') else 'unknown'}\n"
        f"Specialized ConvNeXt CV2 estimate: {cv_prediction:.1f} kg\n"
        "Image 1 is the side view. Image 2 is the rear view.\n"
        "Review the CV estimate and return the required JSON."
    )

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": SYSTEM_INSTRUCTION + "\n\n" + user_text},
                    {"type": "input_image", "image_url": side_url},
                    {"type": "input_image", "image_url": rear_url},
                ],
            }
        ],
        max_output_tokens=180,
    )

    obj = extract_json(response.output_text)

    visual = float(obj["visual_estimate_kg"])
    adjust = float(obj["recommended_adjustment_kg"])
    conf = float(obj["confidence"])

    adjust = float(np.clip(adjust, -25.0, 25.0))
    conf = float(np.clip(conf, 0.0, 1.0))

    return visual, adjust, conf, response.output_text


def metric_dict(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    e = p - y
    ae = np.abs(e)

    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)

    return {
        "mae_kg": float(ae.mean()),
        "rmse_kg": float(np.sqrt(np.mean(e ** 2))),
        "mape_pct": float(np.mean(ae / np.maximum(np.abs(y), 1e-6)) * 100),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias_kg": float(e.mean()),
        "within_5kg_pct": float(np.mean(ae <= 5) * 100),
        "within_10kg_pct": float(np.mean(ae <= 10) * 100),
        "within_20kg_pct": float(np.mean(ae <= 20) * 100),
    }


def add_hybrid_columns(df):
    cv = df["predicted_weight_kg"].astype(float)
    visual = df["ai_visual_estimate_kg"].astype(float)
    adj = df["ai_adjustment_kg"].astype(float)
    conf = df["ai_confidence"].astype(float)

    # Same API response -> multiple post-processing strategies, no extra API cost.
    for cap in (5, 10, 15, 20, 25):
        df[f"hybrid_adjust_cap_{cap}"] = cv + np.clip(adj, -cap, cap)

    # Confidence-gated correction.
    for cap in (10, 15, 20):
        df[f"hybrid_conf_cap_{cap}"] = cv + np.clip(adj, -cap, cap) * conf

    # Conservative blends with the AI visual estimate.
    for ai_weight in (0.10, 0.20, 0.30):
        cv_weight = 1.0 - ai_weight
        suffix = int(ai_weight * 100)
        df[f"hybrid_blend_ai_{suffix}"] = cv_weight * cv + ai_weight * visual

    return df


def evaluate_all_strategies(df):
    df = add_hybrid_columns(df.copy())

    target = df["actual_weight_kg"].astype(float).values

    pred_cols = [
        "predicted_weight_kg",
        "ai_visual_estimate_kg",
    ] + [
        c for c in df.columns
        if c.startswith("hybrid_adjust_")
        or c.startswith("hybrid_conf_")
        or c.startswith("hybrid_blend_")
    ]

    rows = []
    for c in pred_cols:
        m = metric_dict(target, df[c].astype(float).values)
        rows.append({"strategy": c, **m})

    metrics = pd.DataFrame(rows).sort_values("mae_kg").reset_index(drop=True)
    return df, metrics


def main():
    args = parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("\nERROR: OPENAI_API_KEY is not configured.")
        print("In CMD, run:")
        print("  set OPENAI_API_KEY=YOUR_KEY_HERE")
        print("Do NOT paste your API key into ChatGPT.")
        sys.exit(2)

    cv2_root = find_cv2_root(args.cv2_root)
    dataset_root = find_dataset_root(args.dataset_root)

    output_dir = Path(args.output_dir) if args.output_dir else (
        Path("..") / "research"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("CATTLE WEIGHT â€” HYBRID CV2 + OPENAI")
    print("=" * 100)
    print("CV2 root:", cv2_root)
    print("Dataset:", dataset_root)
    print("Output:", output_dir)
    print("Model:", args.model)
    print("TEST: BLOCKED / NOT USED")

    pred = pd.read_csv(cv2_root / "best_validation_predictions.csv")
    animals = pd.read_csv(cv2_root / "animals_with_split.csv")

    val_meta = animals[animals["split"].astype(str).str.lower() == "validation"].copy()

    df = pred.merge(
        val_meta[["animal_uid", "sex", "weight_kg", "side_image", "rear_image", "split"]],
        on="animal_uid",
        how="inner",
        validate="one_to_one",
    )

    if len(df) != 495:
        raise RuntimeError(f"Expected 495 validation animals, got {len(df)}.")

    # Integrity check only locally. This value is never included in the API payload.
    if not np.allclose(df["actual_weight_kg"], df["weight_kg"]):
        raise RuntimeError("Weight integrity mismatch between CV2 files.")

    df = df.drop(columns=["weight_kg"])

    if args.all:
        selected = df.copy()
        run_tag = "all_495"
    else:
        n = max(1, min(int(args.limit), len(df)))
        selected = df.sample(n=n, random_state=args.seed).sort_values("animal_uid").reset_index(drop=True)
        run_tag = f"pilot_{n}"

    result_csv = output_dir / f"hybrid_results_{run_tag}.csv"
    metrics_csv = output_dir / f"hybrid_metrics_{run_tag}.csv"
    summary_json = output_dir / f"hybrid_summary_{run_tag}.json"

    if result_csv.exists():
        cached = pd.read_csv(result_csv)
        done = set(cached["animal_uid"].astype(str))
        print(f"Resume cache found: {len(done)} completed.")
    else:
        cached = pd.DataFrame()
        done = set()

    client = OpenAI()

    print()
    print("Selected validation animals:", len(selected))
    print("Already completed:", len(done))
    print("Remaining:", len(selected) - len(done))
    print()

    records = cached.to_dict("records") if len(cached) else []

    for i, row in selected.iterrows():
        uid = str(row["animal_uid"])
        if uid in done:
            continue

        # Resolve image paths locally. Paths are never sent to the API.
        side_path = remote_to_local(row["side_image"], dataset_root)
        rear_path = remote_to_local(row["rear_image"], dataset_root)

        side_url = image_to_data_url(
            side_path,
            max_side=args.max_image_side,
            quality=args.jpeg_quality,
        )
        rear_url = image_to_data_url(
            rear_path,
            max_side=args.max_image_side,
            quality=args.jpeg_quality,
        )

        cv_pred = float(row["predicted_weight_kg"])
        sex = str(row["sex"]).upper()

        attempt = 0
        while True:
            attempt += 1
            try:
                visual, adjustment, confidence, raw = call_reviewer(
                    client=client,
                    model=args.model,
                    sex=sex,
                    cv_prediction=cv_pred,
                    side_url=side_url,
                    rear_url=rear_url,
                )
                break
            except Exception as exc:
                if attempt >= 5:
                    raise
                wait = min(30, 2 ** attempt)
                print(f"[retry {attempt}/5] {uid}: {exc} -> waiting {wait}s")
                time.sleep(wait)

        # The true weight is used only HERE, after the API response is received.
        rec = {
            "animal_uid": uid,
            "sex": sex,
            "actual_weight_kg": float(row["actual_weight_kg"]),
            "predicted_weight_kg": cv_pred,
            "cv_abs_error_kg": abs(float(row["predicted_weight_kg"]) - float(row["actual_weight_kg"])),
            "ai_visual_estimate_kg": visual,
            "ai_adjustment_kg": adjustment,
            "ai_confidence": confidence,
            "model": args.model,
        }
        records.append(rec)

        out = pd.DataFrame(records)
        out.to_csv(result_csv, index=False)

        completed = len(out)
        print(
            f"[{completed:>3}/{len(selected)}] "
            f"CV={cv_pred:7.1f} | "
            f"AI visual={visual:7.1f} | "
            f"adj={adjustment:+6.1f} | "
            f"conf={confidence:.2f}"
        )

    results = pd.DataFrame(records)

    # Keep only selected UIDs in case a cache from another run was mistakenly reused.
    selected_uids = set(selected["animal_uid"].astype(str))
    results = results[results["animal_uid"].astype(str).isin(selected_uids)].copy()
    results = results.drop_duplicates("animal_uid", keep="last")

    results, metrics = evaluate_all_strategies(results)
    results.to_csv(result_csv, index=False)
    metrics.to_csv(metrics_csv, index=False)

    baseline_subset = metrics.loc[
        metrics["strategy"] == "predicted_weight_kg", "mae_kg"
    ].iloc[0]
    best = metrics.iloc[0]

    summary = {
        "run": run_tag,
        "n_validation": int(len(results)),
        "model": args.model,
        "test_used": False,
        "true_weight_sent_to_api": False,
        "filename_sent_to_api": False,
        "full_cv2_validation_mae_reference_kg": BASELINE_FULL_MAE,
        "subset_cv2_mae_kg": float(baseline_subset),
        "best_strategy": str(best["strategy"]),
        "best_mae_kg": float(best["mae_kg"]),
        "improvement_vs_same_subset_cv2_kg": float(baseline_subset - best["mae_kg"]),
        "metrics_file": str(metrics_csv),
        "results_file": str(result_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print("HYBRID EXPERIMENT FINISHED")
    print("=" * 100)
    print(f"Animals evaluated: {len(results)}")
    print(f"CV2 baseline on SAME subset: {baseline_subset:.3f} kg MAE")
    print(f"Best strategy: {best['strategy']}")
    print(f"Best hybrid MAE: {best['mae_kg']:.3f} kg")
    print(f"Improvement: {baseline_subset - best['mae_kg']:+.3f} kg")
    print()
    print("TOP STRATEGIES")
    print(metrics[[
        "strategy", "mae_kg", "rmse_kg", "mape_pct",
        "r2", "bias_kg", "within_10kg_pct"
    ]].head(12).to_string(index=False))
    print()
    if args.all:
        print("This run used all 495 VALIDATION animals.")
        print(f"Official CV2 validation reference: {BASELINE_FULL_MAE:.3f} kg MAE")
    else:
        print("This was a PILOT subset, so compare against the CV2 MAE on THIS SAME subset.")
        print("If the hybrid clearly wins, run again with --all.")
    print()
    print("TEST 535 ANIMALS: NOT USED.")
    print("Results:", result_csv)
    print("Metrics:", metrics_csv)
    print("Summary:", summary_json)


if __name__ == "__main__":
    main()

