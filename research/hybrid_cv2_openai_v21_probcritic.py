# -*- coding: utf-8 -*-
"""
CATTLE WEIGHT — HYBRID V2.1: CONVNEXT CV2 CHAMPION + PROBABILISTIC OPENAI CRITIC

Purpose
-------
Use the OpenAI vision model as a PROBABILISTIC CRITIC of the champion ConvNeXt
CV2 prediction. Instead of defaulting to KEEP, the critic estimates probabilities
that the CV estimate is materially too low, approximately right, or materially too high.

Methodological safeguards
-------------------------
- Uses VALIDATION only. TEST is never evaluated.
- Refuses to run unless best_validation_predictions.csv is the champion CV2
  file (expected full-validation MAE ~= 22.471335 kg).
- True weight is never sent to the API.
- Image filenames/paths are never sent to the API (filenames encode weight).
- API receives only: side image bytes, rear image bytes, sex, CV2 prediction.
- Separate V2 cache filenames; it cannot accidentally reuse Hybrid V1 cache.
- Default pilot is the same deterministic 60-animal subset used previously.

Install
-------
py -m pip install -U openai pandas numpy pillow

Pilot
-----
py hybrid_cv2_openai_v21_probcritic.py --limit 60 --dataset-root "..." --cv2-root "..."
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from openai import OpenAI

EXPECTED_CV2_FULL_MAE = 22.471335031083562
DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")
DEFAULT_SEED = 20260907
DATASET_FOLDER_NAME = "www.acmeai.tech Dataset - BMGF-LivestockWeight-CV"

SYSTEM_INSTRUCTION = """You are a secondary visual critic for cattle live-weight estimation.

A specialized ConvNeXt model has already produced the PRIMARY live-weight estimate.
Do not replace it with a fresh visual weight guess. Instead, judge whether the primary
estimate is materially too low, approximately right, or materially too high.

Inspect BOTH side and rear views using only visible morphology:
- skeletal/frame size
- torso length and body depth
- chest/barrel volume
- hindquarter width and development
- muscling and body condition
- agreement between side and rear views
- perspective/framing distortion
- occlusion and image quality

Important rules:
- Do not infer age, breed, batch, filename, true weight, or hidden metadata.
- Do not output an independent absolute weight estimate.
- p_under is the probability that ConvNeXt is at least about 8 kg TOO LOW.
- p_ok is the probability that ConvNeXt is within about +/-8 kg of a reasonable visual assessment.
- p_over is the probability that ConvNeXt is at least about 8 kg TOO HIGH.
- The three probabilities must each be 0..1 and should sum to approximately 1.
- correction_hint_kg is only a directional hint, not a new prediction.
  Positive means ConvNeXt may be too low; negative means too high.
  Keep it between -10 and +10 kg. Use values near zero when evidence is weak.
- image_quality is 0..1.
- Be discriminative: do not automatically assign most cases to p_ok, but also do not force a correction when evidence is weak.

Return JSON only, exactly:
{
  "p_under": number,
  "p_ok": number,
  "p_over": number,
  "correction_hint_kg": number,
  "image_quality": number
}
No explanation. No markdown.
"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=60,
                   help="Deterministic VALIDATION pilot size (default 60).")
    p.add_argument("--all", action="store_true",
                   help="Run all 495 VALIDATION animals. Do this only after a promising pilot.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--cv2-root", default=None)
    p.add_argument("--max-image-side", type=int, default=768)
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument("--reset-cache", action="store_true",
                   help="Delete only this V2.1 run cache before starting.")
    return p.parse_args()


def find_cv2_root(explicit=None):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    home = Path.home()
    candidates.extend([
        home / "Downloads" / "CV2_CAMPEAO",
        home / "Downloads" / "cattle_weight_cv2_output" / "cattle_weight_cv2_onecell",
    ])
    required = ("best_validation_predictions.csv", "animals_with_split.csv")
    for c in candidates:
        if c.exists() and all((c / x).exists() for x in required):
            return c
    raise FileNotFoundError(
        "CV2 champion folder not found. Use --cv2-root and point to a folder containing "
        "best_validation_predictions.csv and animals_with_split.csv."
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
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Raw dataset not found. Use --dataset-root.")


def verify_champion(pred):
    required = {"animal_uid", "actual_weight_kg", "predicted_weight_kg"}
    missing = required - set(pred.columns)
    if missing:
        raise RuntimeError(f"Prediction CSV missing columns: {sorted(missing)}")
    if len(pred) != 495:
        raise RuntimeError(f"Champion prediction CSV must have 495 rows; got {len(pred)}.")
    mae = float(np.mean(np.abs(
        pred["predicted_weight_kg"].astype(float).values -
        pred["actual_weight_kg"].astype(float).values
    )))
    if abs(mae - EXPECTED_CV2_FULL_MAE) > 0.01:
        raise RuntimeError(
            f"WRONG CV2 FILE: full validation MAE is {mae:.6f} kg, "
            f"expected approximately {EXPECTED_CV2_FULL_MAE:.6f} kg."
        )
    return mae


def remote_to_local(remote_path, dataset_root):
    s = str(remote_path).replace("\\", "/")
    marker = DATASET_FOLDER_NAME + "/"
    if marker in s:
        suffix = s.split(marker, 1)[1]
        candidate = dataset_root.joinpath(*suffix.split("/"))
        if candidate.exists():
            return candidate

    basename = Path(s).name
    matches = list(dataset_root.rglob(basename))
    if not matches:
        raise FileNotFoundError(f"Image not found locally: {basename}")
    vector = [m for m in matches if "vector" in {p.lower() for p in m.parts}]
    return vector[0] if vector else matches[0]


def image_to_data_url(path, max_side=768, quality=85):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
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
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError(f"No JSON object found in model response: {text[:240]!r}")
    return json.loads(m.group(0))


def call_critic(client, model, sex, cv_prediction, side_url, rear_url):
    user_text = (
        f"Sex: {sex if sex in ('F', 'M') else 'unknown'}\n"
        f"Primary ConvNeXt CV2 estimate: {cv_prediction:.1f} kg\n"
        "Image 1 is the side view. Image 2 is the rear view.\n"
        "Return calibrated probabilities and only the required JSON."
    )

    response = client.responses.create(
        model=model,
        input=[{
            "role": "user",
            "content": [
                {"type": "input_text", "text": SYSTEM_INSTRUCTION + "\n\n" + user_text},
                {"type": "input_image", "image_url": side_url},
                {"type": "input_image", "image_url": rear_url},
            ],
        }],
        max_output_tokens=320,
    )

    obj = extract_json(response.output_text)
    p_under = float(obj.get("p_under", 0.0))
    p_ok = float(obj.get("p_ok", 1.0))
    p_over = float(obj.get("p_over", 0.0))
    hint = float(obj.get("correction_hint_kg", 0.0))
    image_quality = float(obj.get("image_quality", 0.0))

    probs = np.clip(np.array([p_under, p_ok, p_over], dtype=float), 0.0, 1.0)
    total = float(probs.sum())
    if total <= 0:
        probs = np.array([0.0, 1.0, 0.0])
    else:
        probs = probs / total
    p_under, p_ok, p_over = map(float, probs)
    hint = float(np.clip(hint, -10.0, 10.0))
    image_quality = float(np.clip(image_quality, 0.0, 1.0))

    # Keep hint sign consistent with the more likely directional error.
    if p_under > p_over and hint < 0:
        hint = abs(hint)
    elif p_over > p_under and hint > 0:
        hint = -abs(hint)

    return p_under, p_ok, p_over, hint, image_quality, response.output_text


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


def add_v21_strategies(df):
    df = df.copy()
    cv = df["predicted_weight_kg"].astype(float).values
    pu = df["critic_p_under"].astype(float).values
    po = df["critic_p_ok"].astype(float).values
    pv = df["critic_p_over"].astype(float).values
    hint = df["critic_hint_kg"].astype(float).values
    quality = df["critic_image_quality"].astype(float).values

    direction_prob = np.maximum(pu, pv)
    dominant_under = pu > pv
    dominant_over = pv > pu
    directional = dominant_under | dominant_over
    signed_score = pu - pv  # [-1, +1], positive => CV likely too low

    # Hard probability gates using the model's bounded directional hint.
    for threshold in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        for cap in (3, 5, 8):
            gate = directional & (direction_prob >= threshold) & (quality >= 0.60)
            applied = np.where(gate, np.clip(hint, -cap, cap), 0.0)
            df[f"v21_hard_p{int(threshold*100)}_cap{cap}"] = cv + applied

    # Require directional probability to beat p_ok by a margin.
    for margin in (0.05, 0.10, 0.15, 0.20):
        for cap in (3, 5, 8):
            gate = directional & ((direction_prob - po) >= margin) & (quality >= 0.60)
            applied = np.where(gate, np.clip(hint, -cap, cap), 0.0)
            df[f"v21_margin{int(margin*100)}_cap{cap}"] = cv + applied

    # Soft score strategies: small correction proportional to UNDER-vs-OVER evidence.
    for cap in (2, 3, 5, 8):
        applied = np.where(quality >= 0.60, signed_score * cap, 0.0)
        df[f"v21_score_cap{cap}"] = cv + applied

    # Hint scaled by directional confidence, useful when the critic is unsure.
    for cap in (3, 5, 8):
        applied = np.where(quality >= 0.60, np.clip(hint, -cap, cap) * direction_prob, 0.0)
        df[f"v21_soft_hint_cap{cap}"] = cv + applied

    return df


def evaluate(df):
    df = add_v21_strategies(df)
    y = df["actual_weight_kg"].astype(float).values
    pred_cols = ["predicted_weight_kg"] + [c for c in df.columns if c.startswith("v21_")]
    rows = []
    for c in pred_cols:
        rows.append({"strategy": c, **metric_dict(y, df[c].astype(float).values)})
    metrics = pd.DataFrame(rows).sort_values("mae_kg").reset_index(drop=True)
    return df, metrics


def main():
    args = parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not configured in this CMD session.")
        print("Use: set /p OPENAI_API_KEY=COLE_A_CHAVE_E_PRESSIONE_ENTER:")
        sys.exit(2)

    cv2_root = find_cv2_root(args.cv2_root)
    dataset_root = find_dataset_root(args.dataset_root)
    output_dir = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(cv2_root / "best_validation_predictions.csv")
    champion_mae = verify_champion(pred)
    animals = pd.read_csv(cv2_root / "animals_with_split.csv")

    required_meta = {"animal_uid", "sex", "weight_kg", "side_image", "rear_image", "split"}
    missing_meta = required_meta - set(animals.columns)
    if missing_meta:
        raise RuntimeError(f"animals_with_split.csv missing columns: {sorted(missing_meta)}")

    val_meta = animals[animals["split"].astype(str).str.lower() == "validation"].copy()
    df = pred.merge(
        val_meta[["animal_uid", "sex", "weight_kg", "side_image", "rear_image", "split"]],
        on="animal_uid",
        how="inner",
        validate="one_to_one",
    )
    if len(df) != 495:
        raise RuntimeError(f"Expected 495 matched validation animals, got {len(df)}.")
    if not np.allclose(df["actual_weight_kg"].astype(float), df["weight_kg"].astype(float)):
        raise RuntimeError("Weight integrity mismatch between champion CSV and split metadata.")
    df = df.drop(columns=["weight_kg"])

    if args.all:
        selected = df.copy().sort_values("animal_uid").reset_index(drop=True)
        run_tag = "all_495"
    else:
        n = max(1, min(int(args.limit), len(df)))
        selected = df.sample(n=n, random_state=args.seed).sort_values("animal_uid").reset_index(drop=True)
        run_tag = f"pilot_{n}"

    result_csv = output_dir / f"hybrid_v21_probcritic_results_{run_tag}.csv"
    metrics_csv = output_dir / f"hybrid_v21_probcritic_metrics_{run_tag}.csv"
    summary_json = output_dir / f"hybrid_v21_probcritic_summary_{run_tag}.json"

    if args.reset_cache:
        for p in (result_csv, metrics_csv, summary_json):
            if p.exists():
                p.unlink()

    if result_csv.exists():
        cached = pd.read_csv(result_csv)
        done = set(cached["animal_uid"].astype(str))
        print(f"V2.1 resume cache found: {len(done)} completed.")
    else:
        cached = pd.DataFrame()
        done = set()

    print("=" * 100)
    print("CATTLE WEIGHT — HYBRID V2.1 PROBABILISTIC CRITIC")
    print("=" * 100)
    print("CV2 root:", cv2_root)
    print(f"Verified champion full-validation MAE: {champion_mae:.6f} kg")
    print("Dataset:", dataset_root)
    print("Output:", output_dir)
    print("Model:", args.model)
    print("TEST: BLOCKED / NOT USED")
    print()
    print("Selected validation animals:", len(selected))
    print("Already completed:", len(done))
    print("Remaining:", len(selected) - len(done))
    print()

    client = OpenAI()
    records = cached.to_dict("records") if len(cached) else []

    for _, row in selected.iterrows():
        uid = str(row["animal_uid"])
        if uid in done:
            continue

        side_path = remote_to_local(row["side_image"], dataset_root)
        rear_path = remote_to_local(row["rear_image"], dataset_root)
        side_url = image_to_data_url(side_path, args.max_image_side, args.jpeg_quality)
        rear_url = image_to_data_url(rear_path, args.max_image_side, args.jpeg_quality)

        cv_pred = float(row["predicted_weight_kg"])
        sex = str(row["sex"]).upper()

        attempt = 0
        while True:
            attempt += 1
            try:
                p_under, p_ok, p_over, hint, image_quality, raw = call_critic(
                    client, args.model, sex, cv_pred, side_url, rear_url
                )
                break
            except Exception as exc:
                if attempt >= 5:
                    raise
                wait = min(30, 2 ** attempt)
                print(f"[retry {attempt}/5] {uid}: {exc} -> waiting {wait}s")
                time.sleep(wait)

        rec = {
            "animal_uid": uid,
            "sex": sex,
            "actual_weight_kg": float(row["actual_weight_kg"]),
            "predicted_weight_kg": cv_pred,
            "cv_abs_error_kg": abs(cv_pred - float(row["actual_weight_kg"])),
            "critic_p_under": p_under,
            "critic_p_ok": p_ok,
            "critic_p_over": p_over,
            "critic_hint_kg": hint,
            "critic_image_quality": image_quality,
            "model": args.model,
        }
        records.append(rec)
        pd.DataFrame(records).to_csv(result_csv, index=False)

        completed = len(pd.DataFrame(records).drop_duplicates("animal_uid"))
        print(
            f"[{completed:>3}/{len(selected)}] "
            f"CV={cv_pred:7.1f} | Punder={p_under:.2f} | Pok={p_ok:.2f} | Pover={p_over:.2f} | "
            f"hint={hint:+5.1f} | quality={image_quality:.2f}"
        )

    results = pd.DataFrame(records)
    selected_uids = set(selected["animal_uid"].astype(str))
    results = results[results["animal_uid"].astype(str).isin(selected_uids)].copy()
    results = results.drop_duplicates("animal_uid", keep="last")

    results, metrics = evaluate(results)
    results.to_csv(result_csv, index=False)
    metrics.to_csv(metrics_csv, index=False)

    baseline = float(metrics.loc[metrics["strategy"] == "predicted_weight_kg", "mae_kg"].iloc[0])
    best = metrics.iloc[0]

    dominant = np.where(
        results["critic_p_under"].values > np.maximum(results["critic_p_ok"].values, results["critic_p_over"].values),
        "UNDER",
        np.where(
            results["critic_p_over"].values > np.maximum(results["critic_p_ok"].values, results["critic_p_under"].values),
            "OVER",
            "OK",
        ),
    )
    dominant_counts = pd.Series(dominant).value_counts().to_dict()

    summary = {
        "run": run_tag,
        "n_validation": int(len(results)),
        "model": args.model,
        "test_used": False,
        "true_weight_sent_to_api": False,
        "filename_sent_to_api": False,
        "verified_cv2_full_validation_mae_kg": champion_mae,
        "subset_cv2_mae_kg": baseline,
        "best_strategy": str(best["strategy"]),
        "best_mae_kg": float(best["mae_kg"]),
        "improvement_vs_same_subset_cv2_kg": float(baseline - float(best["mae_kg"])),
        "dominant_probability_counts": dominant_counts,
        "results_file": str(result_csv),
        "metrics_file": str(metrics_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print("HYBRID V2.1 PROBABILISTIC CRITIC FINISHED")
    print("=" * 100)
    print(f"Animals evaluated: {len(results)}")
    print(f"CV2 baseline on SAME subset: {baseline:.3f} kg MAE")
    print(f"Best strategy: {best['strategy']}")
    print(f"Best V2.1 MAE: {best['mae_kg']:.3f} kg")
    print(f"Improvement: {baseline - float(best['mae_kg']):+.3f} kg")
    print("Dominant probability class:", dominant_counts)
    print()
    print("TOP STRATEGIES")
    print(metrics[[
        "strategy", "mae_kg", "rmse_kg", "mape_pct", "r2", "bias_kg", "within_10kg_pct"
    ]].head(15).to_string(index=False))
    print()
    if args.all:
        print("All 495 VALIDATION animals were used. TEST remains untouched.")
    else:
        print("Pilot only. Compare V2.1 against the CV2 baseline on THIS SAME subset.")
        print("Do not run all 495 yet. First lock one strategy from this pilot, then confirm it on the remaining 435 validation animals.")
    print("TEST 535 ANIMALS: NOT USED.")
    print("Results:", result_csv)
    print("Metrics:", metrics_csv)
    print("Summary:", summary_json)


if __name__ == "__main__":
    main()
