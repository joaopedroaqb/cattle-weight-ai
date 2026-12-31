#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CV2.1 — Deterministic 4-way Horizontal-Flip TTA

Uses the exact paired CV2 reproducible checkpoint (MAE 22.567687906739)
and the already validated original embedding cache created by:
    cattle_weight_residual_corrector_v1_PAIRED_RUN.py

TTA variants:
    OO = side original, rear original
    FO = side flipped,  rear original
    OF = side original, rear flipped
    FF = side flipped,  rear flipped

Primary candidate:
    uniform4 = mean(OO, FO, OF, FF)

TEST is never loaded or inferred.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, RandomHorizontalFlip, ToTensor, Normalize

import cattle_weight_residual_corrector_v1_PAIRED_RUN as base


EXPECTED_VALIDATION = 495
BASE_MAE_REFERENCE = 22.567687906739


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cv2-root", required=True)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--force-flipped", action="store_true")
    return ap.parse_args()


class FlippedValidationDataset(base.ValidationImageDataset):
    def __init__(self, df, dataset_root, image_size):
        super().__init__(df, dataset_root, image_size)
        self.transform = Compose([
            base.PadToSquare(),
            Resize((image_size, image_size)),
            RandomHorizontalFlip(p=1.0),
            ToTensor(),
            Normalize(base.IMAGENET_MEAN, base.IMAGENET_STD),
        ])
        self.blank = Image.new("RGB", (image_size, image_size), (0, 0, 0))


def predict_from_embeddings(extractor, s, r, meta, device):
    s = torch.from_numpy(s).to(device)
    r = torch.from_numpy(r).to(device)
    meta = torch.from_numpy(meta).to(device)

    fused = torch.cat([s, r, torch.abs(s - r), meta], dim=1)
    with torch.no_grad():
        _, pred = extractor.latent_and_reconstructed_pred(
            fused,
            "gelu",
            "gelu",
            "standardized",
        )
    return pred.detach().cpu().numpy().astype(np.float64)


def get_metrics(y, p):
    return base.metrics(np.asarray(y, dtype=float), np.asarray(p, dtype=float))


def main():
    args = parse_args()

    dataset_root = Path(args.dataset_root)
    cv2_root = Path(args.cv2_root)
    output_dir = Path(args.output_dir) if args.output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_csv = cv2_root / "best_validation_predictions.csv"
    animals_csv = cv2_root / "animals_with_split.csv"
    checkpoint_path = cv2_root / "cattle_weight_cv2_best.pt"

    for p in (pred_csv, animals_csv, checkpoint_path):
        if not p.exists():
            raise FileNotFoundError(p)

    pred = pd.read_csv(pred_csv)
    animals = pd.read_csv(animals_csv)

    if len(pred) != EXPECTED_VALIDATION:
        raise RuntimeError(f"Expected {EXPECTED_VALIDATION} validation rows, got {len(pred)}")

    validation = animals[
        animals["split"].astype(str).str.lower() == "validation"
    ][
        ["animal_uid", "sex", "weight_kg", "side_image", "rear_image"]
    ].copy()

    merged = pred.merge(
        validation,
        on="animal_uid",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_VALIDATION:
        raise RuntimeError(f"Validation merge failed: {len(merged)}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    ckpt_mae = float(checkpoint["validation_metrics"]["mae_kg"])
    csv_mae = float(np.mean(np.abs(
        merged["predicted_weight_kg"].to_numpy(float)
        - merged["actual_weight_kg"].to_numpy(float)
    )))

    if abs(ckpt_mae - csv_mae) > 0.02:
        raise RuntimeError(
            f"Mixed artifacts: checkpoint MAE={ckpt_mae:.6f}, CSV MAE={csv_mae:.6f}"
        )

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print("CV2.1 — 4-WAY HORIZONTAL-FLIP TTA")
    print("=" * 100)
    print("CV2 root:", cv2_root)
    print("Dataset:", dataset_root)
    print("Device:", device)
    print(f"Paired checkpoint/CSV MAE: {csv_mae:.6f} kg")
    print("Validation:", len(merged))
    print("TEST 535: BLOCKED / NOT LOADED / NOT INFERRED")
    print()

    # ------------------------------------------------------------------
    # Original embeddings from already validated paired-run cache.
    # ------------------------------------------------------------------
    orig_cache = output_dir / "residual_v1_raw_embeddings_validation_PAIRED_RUN.npz"
    if not orig_cache.exists():
        raise FileNotFoundError(
            f"Original paired embedding cache not found:\n{orig_cache}\n"
            "Run cattle_weight_residual_corrector_v1_PAIRED_RUN.py once first."
        )

    z = np.load(orig_cache, allow_pickle=False)
    cached_uids = z["animal_uid"].astype(str)
    current_uids = merged["animal_uid"].astype(str).to_numpy()

    if not np.array_equal(cached_uids, current_uids):
        raise RuntimeError("Original cache UIDs do not match current paired validation.")

    s_orig = z["side_emb"].astype(np.float32)
    r_orig = z["rear_emb"].astype(np.float32)
    meta = z["meta"].astype(np.float32)

    extractor = base.ChampionFeatureExtractor(checkpoint, device)

    # Reconstruct OO first: this validates the cache/checkpoint combination.
    pred_oo = predict_from_embeddings(extractor, s_orig, r_orig, meta, device)
    saved_pred = merged["predicted_weight_kg"].to_numpy(dtype=np.float64)

    recon_abs = np.abs(pred_oo - saved_pred)
    print("===== ORIGINAL CACHE RECONSTRUCTION =====")
    print(f"Mean |OO reconstructed - saved|: {recon_abs.mean():.6f} kg")
    print(f"Max  |OO reconstructed - saved|: {recon_abs.max():.6f} kg")

    if recon_abs.mean() > 0.25:
        raise RuntimeError("Original cache does not safely reproduce the paired checkpoint.")

    # ------------------------------------------------------------------
    # Extract only flipped embeddings: ~same cost as one original pass.
    # ------------------------------------------------------------------
    flip_cache = output_dir / "cv21_tta_flipped_embeddings_validation.npz"

    if flip_cache.exists() and not args.force_flipped:
        fz = np.load(flip_cache, allow_pickle=False)
        if np.array_equal(fz["animal_uid"].astype(str), current_uids):
            print(f"[cache] Reusing flipped embeddings: {flip_cache}")
            s_flip = fz["side_flip_emb"].astype(np.float32)
            r_flip = fz["rear_flip_emb"].astype(np.float32)
            meta_flip = fz["meta"].astype(np.float32)
        else:
            print("[cache] Flipped cache UIDs differ; recalculating.")
            args.force_flipped = True
    else:
        args.force_flipped = True

    if args.force_flipped:
        ds = FlippedValidationDataset(
            merged,
            dataset_root,
            int(checkpoint["image_size"]),
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        s_flip = np.zeros((len(ds), 768), dtype=np.float32)
        r_flip = np.zeros((len(ds), 768), dtype=np.float32)
        meta_flip = np.zeros((len(ds), 5), dtype=np.float32)

        print()
        print(f"[TTA] Extracting flipped embeddings for {len(ds)} validation animals...")
        t0 = time.time()
        done = 0

        with torch.no_grad():
            for idx, side, rear, batch_meta in loader:
                side = side.to(device)
                rear = rear.to(device)
                sf = extractor.backbone(side)
                rf = extractor.backbone(rear)

                ids = idx.numpy()
                s_flip[ids] = sf.cpu().numpy().astype(np.float32)
                r_flip[ids] = rf.cpu().numpy().astype(np.float32)
                meta_flip[ids] = batch_meta.numpy().astype(np.float32)

                done += len(ids)
                if done % 40 < len(ids) or done == len(ds):
                    print(
                        f"[TTA] {done:3d}/{len(ds)} | "
                        f"{(time.time()-t0)/60:.1f} min"
                    )

        if not np.allclose(meta_flip, meta, atol=0, rtol=0):
            raise RuntimeError("Metadata differs between original and flipped datasets.")

        np.savez_compressed(
            flip_cache,
            animal_uid=current_uids,
            side_flip_emb=s_flip,
            rear_flip_emb=r_flip,
            meta=meta_flip,
        )
        print("[cache] Flipped embeddings saved:", flip_cache)

    # ------------------------------------------------------------------
    # Four deterministic prediction variants.
    # ------------------------------------------------------------------
    print()
    print("===== HEAD INFERENCE FOR 4 TTA VARIANTS =====")

    pred_fo = predict_from_embeddings(extractor, s_flip, r_orig, meta, device)
    pred_of = predict_from_embeddings(extractor, s_orig, r_flip, meta, device)
    pred_ff = predict_from_embeddings(extractor, s_flip, r_flip, meta, device)

    # Primary pre-specified TTA candidate.
    pred_uniform4 = (pred_oo + pred_fo + pred_of + pred_ff) / 4.0

    # Diagnostics only.
    pred_oo_ff = (pred_oo + pred_ff) / 2.0
    pred_singleflip_avg = (pred_fo + pred_of) / 2.0

    y = merged["actual_weight_kg"].to_numpy(dtype=np.float64)

    candidates = {
        "saved_cv2": saved_pred,
        "OO_reconstructed": pred_oo,
        "FO_side_flip": pred_fo,
        "OF_rear_flip": pred_of,
        "FF_both_flip": pred_ff,
        "OO_FF_mean": pred_oo_ff,
        "singleflip_mean": pred_singleflip_avg,
        "UNIFORM4_PRIMARY": pred_uniform4,
    }

    rows = []
    for name, p in candidates.items():
        m = get_metrics(y, p)
        rows.append({
            "candidate": name,
            **m,
            "delta_mae_vs_saved_cv2": m["mae_kg"] - csv_mae,
        })

    result_df = pd.DataFrame(rows).sort_values("mae_kg")
    print(result_df[
        [
            "candidate",
            "mae_kg",
            "rmse_kg",
            "mape_pct",
            "r2",
            "bias_kg",
            "within_10kg_pct",
            "delta_mae_vs_saved_cv2",
        ]
    ].to_string(index=False))

    primary = get_metrics(y, pred_uniform4)
    primary_gain = csv_mae - primary["mae_kg"]

    # ------------------------------------------------------------------
    # Weight-bin diagnostics.
    # ------------------------------------------------------------------
    out_pred = merged[
        ["animal_uid", "actual_weight_kg", "predicted_weight_kg"]
    ].copy()
    out_pred = out_pred.rename(columns={"predicted_weight_kg": "saved_cv2_pred_kg"})
    out_pred["oo_pred_kg"] = pred_oo
    out_pred["fo_side_flip_pred_kg"] = pred_fo
    out_pred["of_rear_flip_pred_kg"] = pred_of
    out_pred["ff_both_flip_pred_kg"] = pred_ff
    out_pred["tta_uniform4_pred_kg"] = pred_uniform4
    out_pred["saved_cv2_abs_error_kg"] = np.abs(y - saved_pred)
    out_pred["tta_uniform4_abs_error_kg"] = np.abs(y - pred_uniform4)
    out_pred["tta_gain_kg"] = (
        out_pred["saved_cv2_abs_error_kg"]
        - out_pred["tta_uniform4_abs_error_kg"]
    )
    out_pred["weight_bin"] = out_pred["actual_weight_kg"].map(base.weight_bin)

    bin_rows = []
    for label, g in out_pred.groupby("weight_bin", sort=False):
        base_m = get_metrics(g.actual_weight_kg, g.saved_cv2_pred_kg)
        tta_m = get_metrics(g.actual_weight_kg, g.tta_uniform4_pred_kg)
        bin_rows.append({
            "weight_bin": label,
            "n": len(g),
            "cv2_mae_kg": base_m["mae_kg"],
            "tta4_mae_kg": tta_m["mae_kg"],
            "gain_kg": base_m["mae_kg"] - tta_m["mae_kg"],
        })
    bin_df = pd.DataFrame(bin_rows)

    print()
    print("===== PRIMARY TTA BY WEIGHT BIN =====")
    print(bin_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Save artifacts.
    # ------------------------------------------------------------------
    summary = {
        "experiment": "CV2.1 deterministic four-way horizontal-flip TTA",
        "validation_n": int(len(y)),
        "test_used": False,
        "cv2_saved_mae_kg": float(csv_mae),
        "tta_uniform4_mae_kg": float(primary["mae_kg"]),
        "tta_uniform4_gain_kg": float(primary_gain),
        "tta_uniform4_metrics": primary,
        "all_candidates": rows,
    }

    result_df.to_csv(output_dir / "cv21_tta_candidate_metrics.csv", index=False)
    out_pred.to_csv(output_dir / "cv21_tta_validation_predictions.csv", index=False)
    bin_df.to_csv(output_dir / "cv21_tta_weight_bins.csv", index=False)
    (output_dir / "cv21_tta_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("=" * 100)
    print("CV2.1 TTA FINISHED")
    print("=" * 100)
    print(f"CV2 saved MAE:      {csv_mae:.6f} kg")
    print(f"Uniform-4 TTA MAE:  {primary['mae_kg']:.6f} kg")
    print(f"Gain:               {primary_gain:+.6f} kg")
    print()
    if primary_gain >= 0.30:
        print("SIGNAL: strong cheap gain. Keep TTA and validate next refinement on top of it.")
    elif primary_gain > 0:
        print("SIGNAL: positive but modest gain. Keep as candidate; continue CV2 refinement.")
    else:
        print("SIGNAL: TTA did not improve the reproducible CV2. Do not use it.")
    print()
    print("TEST 535: STILL BLOCKED.")


if __name__ == "__main__":
    main()
