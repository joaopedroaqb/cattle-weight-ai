#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Cattle Weight - Residual Corrector V1 — EXACT CV2 FORWARD
-------------------------------------
Base fixa: ConvNeXt CV2 campeão (MAE validation ~= 22.471335 kg).

Objetivo:
1) NÃO retreinar o ConvNeXt.
2) Extrair representações visuais do checkpoint campeão apenas dos 495 animais
   de VALIDATION.
3) Separar VALIDATION em:
      - residual development (~70%)
      - residual holdout (~30%)
4) Treinar uma pequena rede neural para prever:
      residual = peso_real - previsao_ConvNeXt
5) Escolher shrink/cap SOMENTE dentro do residual development.
6) Avaliar uma única vez no residual holdout.
7) TEST (535) fica bloqueado e não é inferido.

Este V1 é apenas um experimento de triagem.
Se houver ganho convincente no holdout, a etapa metodologicamente forte seguinte
é gerar previsões OOF no TRAIN e depois voltar a avaliar nos 495 VALIDATION.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import convnext_tiny
from torchvision.transforms import Compose, Normalize, Resize, ToTensor
from torchvision.transforms import InterpolationMode


EXPECTED_VALIDATION = 495
SEED = 56049
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    ae = np.abs(err)
    mse = np.mean(err ** 2)
    denom = np.where(np.abs(y_true) < 1e-8, np.nan, np.abs(y_true))
    mape = np.nanmean(ae / denom) * 100.0
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "mae_kg": float(np.mean(ae)),
        "rmse_kg": float(np.sqrt(mse)),
        "mape_pct": float(mape),
        "r2": float(r2),
        "bias_kg": float(np.mean(err)),
        "within_5kg_pct": float(np.mean(ae <= 5.0) * 100.0),
        "within_10kg_pct": float(np.mean(ae <= 10.0) * 100.0),
        "within_20kg_pct": float(np.mean(ae <= 20.0) * 100.0),
    }


def weight_bin(w: float) -> str:
    if w < 100:
        return "<100"
    if w < 125:
        return "100-124"
    if w < 150:
        return "125-149"
    if w < 175:
        return "150-174"
    if w < 200:
        return "175-199"
    if w < 250:
        return "200-249"
    return "250+"


def stratified_indices(df: pd.DataFrame, holdout_fraction: float, seed: int):
    """
    Split determinístico por faixa de peso.
    Retorna (development_indices, holdout_indices), em índices posicionais do df.
    """
    rng = np.random.default_rng(seed)
    groups = {}
    for pos, w in enumerate(df["actual_weight_kg"].to_numpy(dtype=float)):
        groups.setdefault(weight_bin(w), []).append(pos)

    dev, hold = [], []
    for key in sorted(groups):
        arr = np.asarray(groups[key], dtype=int)
        rng.shuffle(arr)
        n = len(arr)
        n_hold = int(round(n * holdout_fraction))
        if n >= 3:
            n_hold = max(1, min(n - 1, n_hold))
        else:
            n_hold = max(0, min(n, n_hold))
        hold.extend(arr[:n_hold].tolist())
        dev.extend(arr[n_hold:].tolist())

    rng.shuffle(dev)
    rng.shuffle(hold)
    return np.asarray(dev, dtype=int), np.asarray(hold, dtype=int)


def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


# --------------------------------------------------------------------------------------
# Paths de imagens
# --------------------------------------------------------------------------------------

DATASET_MARKER = "www.acmeai.tech Dataset - BMGF-LivestockWeight-CV"


class ImageResolver:
    def __init__(self, dataset_root: Path):
        self.root = dataset_root.resolve()
        self._basename_index = None

    def _build_index(self):
        print("[paths] Montando índice local de imagens (fallback)...")
        idx = {}
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
            for p in self.root.rglob(ext):
                idx.setdefault(p.name.lower(), p)
        self._basename_index = idx
        print(f"[paths] Índice criado: {len(idx)} basenames.")

    def resolve(self, recorded) -> Path | None:
        if recorded is None or (isinstance(recorded, float) and np.isnan(recorded)):
            return None
        s = str(recorded).strip()
        if not s or s.lower() == "nan":
            return None

        normalized = s.replace("\\", "/")
        marker_lower = DATASET_MARKER.lower()
        pos = normalized.lower().find(marker_lower)
        if pos >= 0:
            rel = normalized[pos + len(DATASET_MARKER):].lstrip("/")
            candidate = self.root.joinpath(*[x for x in rel.split("/") if x])
            if candidate.exists():
                return candidate

        p = Path(s)
        if p.exists():
            return p

        candidate = self.root / p.name
        if candidate.exists():
            return candidate

        if self._basename_index is None:
            self._build_index()
        return self._basename_index.get(p.name.lower())


# --------------------------------------------------------------------------------------
# Dataset para feature extraction
# --------------------------------------------------------------------------------------

class PadToSquare:
    """EXACT copy of the validation preprocessing used by the CV2 Kaggle champion."""
    def __call__(self, img):
        w, h = img.size
        m = max(w, h)
        left = (m - w) // 2
        top = (m - h) // 2
        right = m - w - left
        bottom = m - h - top
        return ImageOps.expand(
            img,
            border=(left, top, right, bottom),
            fill=(0, 0, 0),
        )


class ValidationImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, dataset_root: Path, image_size: int):
        self.df = df.reset_index(drop=True).copy()
        self.resolver = ImageResolver(dataset_root)
        self.image_size = image_size
        # EXACT validation transform from the Kaggle CV2 champion:
        # PadToSquare -> Resize((320,320)) -> ToTensor -> Normalize(ImageNet)
        self.transform = Compose([
            PadToSquare(),
            Resize((image_size, image_size)),
            ToTensor(),
            Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.blank = Image.new("RGB", (image_size, image_size), (0, 0, 0))

        self.side_paths = []
        self.rear_paths = []
        missing_side = 0
        missing_rear = 0
        for _, row in self.df.iterrows():
            sp = self.resolver.resolve(row["side_image"])
            rp = self.resolver.resolve(row["rear_image"])
            self.side_paths.append(sp)
            self.rear_paths.append(rp)
            missing_side += int(sp is None)
            missing_rear += int(rp is None)

        print(f"[paths] Side ausente: {missing_side} | Rear ausente: {missing_rear}")

    def __len__(self):
        return len(self.df)

    def _load(self, p: Path | None):
        # EXACT behavior from CattlePairDataset._load in the champion:
        # absent view = black RGB image that still passes through the full transform/backbone.
        if p is None:
            return self.transform(self.blank.copy()), 0.0
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                return self.transform(im), 1.0
        except Exception as e:
            print(f"[WARN] Falha ao abrir {p}: {e}")
            return self.transform(self.blank.copy()), 0.0

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        side, side_present = self._load(self.side_paths[idx])
        rear, rear_present = self._load(self.rear_paths[idx])

        sex = str(row.get("sex", "U")).upper()
        if sex == "F":
            sex_vec = [1.0, 0.0, 0.0]
        elif sex == "M":
            sex_vec = [0.0, 1.0, 0.0]
        else:
            sex_vec = [0.0, 0.0, 1.0]

        meta = torch.tensor(
            sex_vec + [side_present, rear_present],
            dtype=torch.float32,
        )
        return idx, side, rear, meta


# --------------------------------------------------------------------------------------
# ConvNeXt campeão congelado + head do checkpoint
# --------------------------------------------------------------------------------------

class ChampionFeatureExtractor:
    def __init__(self, checkpoint: dict, device: torch.device):
        self.device = device
        self.ckpt = checkpoint

        backbone = convnext_tiny(weights=None)
        backbone.classifier[2] = nn.Identity()

        sd = checkpoint["model_state_dict"]
        backbone_sd = {
            k[len("backbone."):]: v
            for k, v in sd.items()
            if k.startswith("backbone.")
        }
        backbone.load_state_dict(backbone_sd, strict=True)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad = False
        self.backbone = backbone.to(device)

        self.head0_w = sd["head.0.weight"].to(device)
        self.head0_b = sd["head.0.bias"].to(device)
        self.head3_w = sd["head.3.weight"].to(device)
        self.head3_b = sd["head.3.bias"].to(device)
        self.head6_w = sd["head.6.weight"].to(device)
        self.head6_b = sd["head.6.bias"].to(device)

        self.y_mean = float(checkpoint["y_mean"])
        self.y_std = float(checkpoint["y_std"])

    @torch.no_grad()
    def embeddings(self, side, rear, meta):
        side = side.to(self.device)
        rear = rear.to(self.device)
        meta = meta.to(self.device)

        s = self.backbone(side)
        r = self.backbone(rear)

        # IMPORTANT: exact champion forward.
        # Missing views are BLACK IMAGES; their ConvNeXt embeddings are NOT zeroed.
        # Presence/absence is communicated only through meta side_present/rear_present.
        fused = torch.cat([s, r, torch.abs(s - r), meta], dim=1)
        return s, r, fused

    def latent_and_reconstructed_pred(
        self,
        fused: torch.Tensor,
        act1_name: str,
        act2_name: str,
        target_mode: str,
    ):
        def apply_act(name, x):
            if name == "gelu":
                return F.gelu(x)
            if name == "relu":
                return F.relu(x)
            if name == "silu":
                return F.silu(x)
            if name == "elu":
                return F.elu(x)
            if name == "leaky_relu":
                return F.leaky_relu(x, negative_slope=0.01)
            if name == "tanh":
                return torch.tanh(x)
            raise ValueError(name)

        h1 = F.linear(fused, self.head0_w, self.head0_b)
        h1 = apply_act(act1_name, h1)
        h2 = F.linear(h1, self.head3_w, self.head3_b)
        latent = apply_act(act2_name, h2)
        out = F.linear(latent, self.head6_w, self.head6_b).squeeze(1)

        if target_mode == "standardized":
            pred = out * self.y_std + self.y_mean
        elif target_mode == "kg":
            pred = out
        else:
            raise ValueError(target_mode)
        return latent, pred


# --------------------------------------------------------------------------------------
# Cache de embeddings brutos
# --------------------------------------------------------------------------------------

def extract_or_load_raw_features(
    merged: pd.DataFrame,
    checkpoint: dict,
    checkpoint_path: Path,
    dataset_root: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int,
    force: bool,
):
    cache = output_dir / "residual_v1_raw_embeddings_validation_PAIRED_RUN.npz"

    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=False)
        cached_uids = z["animal_uid"].astype(str)
        current_uids = merged["animal_uid"].astype(str).to_numpy()
        if len(cached_uids) == len(current_uids) and np.array_equal(cached_uids, current_uids):
            print(f"[cache] Reutilizando embeddings: {cache}")
            return {
                "animal_uid": cached_uids,
                "side_emb": z["side_emb"],
                "rear_emb": z["rear_emb"],
                "meta": z["meta"],
            }
        print("[cache] UIDs divergentes. Recalculando embeddings.")

    image_size = int(checkpoint["image_size"])
    ds = ValidationImageDataset(merged, dataset_root, image_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    extractor = ChampionFeatureExtractor(checkpoint, device)
    side_all = np.zeros((len(ds), 768), dtype=np.float32)
    rear_all = np.zeros((len(ds), 768), dtype=np.float32)
    meta_all = np.zeros((len(ds), 5), dtype=np.float32)

    print(f"[features] Extraindo embeddings de {len(ds)} animais em {device}...")
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for idx, side, rear, meta in loader:
            s, r, _ = extractor.embeddings(side, rear, meta)
            ids = idx.numpy()
            side_all[ids] = s.cpu().numpy().astype(np.float32)
            rear_all[ids] = r.cpu().numpy().astype(np.float32)
            meta_all[ids] = meta.numpy().astype(np.float32)
            done += len(ids)
            if done % 40 < len(ids) or done == len(ds):
                elapsed = time.time() - t0
                print(f"[features] {done:3d}/{len(ds)} | {elapsed/60:.1f} min")

    np.savez_compressed(
        cache,
        animal_uid=merged["animal_uid"].astype(str).to_numpy(),
        side_emb=side_all,
        rear_emb=rear_all,
        meta=meta_all,
    )
    print(f"[cache] Embeddings salvos: {cache}")

    return {
        "animal_uid": merged["animal_uid"].astype(str).to_numpy(),
        "side_emb": side_all,
        "rear_emb": rear_all,
        "meta": meta_all,
    }


# --------------------------------------------------------------------------------------
# Reconstrução do latent do head / autodetecção de ativação
# --------------------------------------------------------------------------------------

def build_residual_features(
    raw: dict,
    merged: pd.DataFrame,
    checkpoint: dict,
    device: torch.device,
):
    s = torch.from_numpy(raw["side_emb"]).to(device)
    r = torch.from_numpy(raw["rear_emb"]).to(device)
    meta = torch.from_numpy(raw["meta"]).to(device)
    fused = torch.cat([s, r, torch.abs(s-r), meta], dim=1)

    extractor = ChampionFeatureExtractor(checkpoint, device)

    # EXACT head from CattleWeightNetV2:
    # Linear(2309,512) -> GELU -> Dropout(0.25)
    # -> Linear(512,128) -> GELU -> Dropout(0.15) -> Linear(128,1)
    # model.eval() makes both Dropout layers identity.
    with torch.no_grad():
        latent, rec_pred = extractor.latent_and_reconstructed_pred(
            fused,
            "gelu",
            "gelu",
            "standardized",
        )

    saved_pred = torch.tensor(
        merged["predicted_weight_kg"].to_numpy(dtype=np.float32),
        device=device,
    )
    diff = torch.abs(rec_pred - saved_pred)
    mean_diff = float(diff.mean().item())
    max_diff = float(diff.max().item())
    latent = latent.detach().cpu().numpy()

    print()
    print("===== CHAMPION HEAD RECONSTRUCTION CHECK =====")
    print("Preprocess:   PadToSquare -> Resize(320,320) -> ToTensor -> ImageNet Normalize")
    print("Missing view: black image THROUGH backbone; presence flag only in metadata")
    print("Activation 1: gelu")
    print("Activation 2: gelu")
    print("Target mode:  standardized")
    print(f"Mean |reconstructed - saved|: {mean_diff:.6f} kg")
    print(f"Max  |reconstructed - saved|: {max_diff:.6f} kg")

    # Saved Kaggle predictions were produced with CUDA AMP, while this machine may
    # reproduce them in CPU float32. Tiny differences are expected; large ones are not.
    if mean_diff > 1.0:
        raise RuntimeError(
            "Mesmo com o forward/preprocessing EXATOS do código Kaggle, a reconstrução "
            f"ainda divergiu {mean_diff:.3f} kg em média (>1 kg). Não treinar o corretor. "
            "Verifique se o checkpoint/CSV realmente pertencem à mesma execução e se as "
            "imagens locais resolvidas são exatamente as imagens registradas no split."
        )
    elif mean_diff > 0.25:
        print(
            "[WARN] Reprodução próxima, mas não idêntica. Diferença pode vir de CUDA AMP/"
            "versão torchvision. O script continua, mas este valor deve ser considerado."
        )
    else:
        print("[OK] Forward do checkpoint campeão reproduz as previsões salvas com boa precisão.")

    side_np = raw["side_emb"].astype(np.float32)
    rear_np = raw["rear_emb"].astype(np.float32)
    diff_np = np.abs(side_np - rear_np)

    side_norm = np.linalg.norm(side_np, axis=1, keepdims=True)
    rear_norm = np.linalg.norm(rear_np, axis=1, keepdims=True)
    diff_norm = np.linalg.norm(diff_np, axis=1, keepdims=True)
    denom = np.maximum(side_norm * rear_norm, 1e-8)
    cosine = np.sum(side_np * rear_np, axis=1, keepdims=True) / denom

    y_mean = float(checkpoint["y_mean"])
    y_std = float(checkpoint["y_std"])
    pred_z = (
        (merged["predicted_weight_kg"].to_numpy(dtype=np.float32) - y_mean)
        / max(y_std, 1e-8)
    ).reshape(-1, 1)

    # 128 latent + 1 pred_z + 5 meta + 4 geometric summaries = 138
    X = np.concatenate(
        [
            latent.astype(np.float32),
            pred_z.astype(np.float32),
            raw["meta"].astype(np.float32),
            side_norm.astype(np.float32),
            rear_norm.astype(np.float32),
            diff_norm.astype(np.float32),
            cosine.astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    reconstruction = {
        "preprocess": "PadToSquare->Resize320->ToTensor->ImageNetNormalize",
        "missing_view_behavior": "black_image_through_backbone",
        "activation_1": "gelu",
        "activation_2": "gelu",
        "target_mode": "standardized",
        "mean_abs_diff_kg": mean_diff,
        "max_abs_diff_kg": max_diff,
        "feature_dim": int(X.shape[1]),
    }
    return X, reconstruction


# --------------------------------------------------------------------------------------
# Residual MLP
# --------------------------------------------------------------------------------------

class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def train_one_seed(
    X_train,
    residual_train,
    base_train,
    true_train,
    X_val,
    residual_val,
    base_val,
    true_val,
    device,
    seed,
    epochs=400,
    patience=45,
):
    set_seed(seed)

    x_mean = X_train.mean(axis=0, keepdims=True)
    x_std = X_train.std(axis=0, keepdims=True)
    x_std[x_std < 1e-6] = 1.0

    rt_mean = float(np.mean(residual_train))
    rt_std = float(np.std(residual_train))
    if rt_std < 1e-6:
        rt_std = 1.0

    Xt = torch.tensor((X_train - x_mean) / x_std, dtype=torch.float32, device=device)
    yt = torch.tensor((residual_train - rt_mean) / rt_std, dtype=torch.float32, device=device)
    Xv = torch.tensor((X_val - x_mean) / x_std, dtype=torch.float32, device=device)

    model = ResidualMLP(X_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=12, min_lr=2e-5
    )

    batch_size = min(32, len(X_train))
    best_state = None
    best_val_mae = float("inf")
    best_epoch = -1
    bad = 0
    history = []

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(Xt), generator=generator)
        train_losses = []

        for start in range(0, len(order), batch_size):
            ids = order[start:start+batch_size].to(device)
            pred_z = model(Xt[ids])
            loss = F.smooth_l1_loss(pred_z, yt[ids], beta=0.5)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            pred_resid_val = model(Xv).cpu().numpy() * rt_std + rt_mean

        pred_weight_val = base_val + pred_resid_val
        val_mae = float(np.mean(np.abs(pred_weight_val - true_val)))
        scheduler.step(val_mae)

        history.append({
            "seed": seed,
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_corrected_mae_kg_unbounded": val_mae,
            "lr": float(opt.param_groups[0]["lr"]),
        })

        if val_mae < best_val_mae - 1e-4:
            best_val_mae = val_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1

        if bad >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()

    pack = {
        "model_state_dict": copy.deepcopy(model.state_dict()),
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "residual_mean": rt_mean,
        "residual_std": rt_std,
        "best_epoch": best_epoch,
        "best_val_mae_unbounded": best_val_mae,
        "seed": seed,
        "input_dim": int(X_train.shape[1]),
    }
    return model, pack, history


def predict_pack(model, pack, X, device):
    xs = (X - pack["x_mean"]) / pack["x_std"]
    xt = torch.tensor(xs, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        z = model(xt).cpu().numpy()
    return z * pack["residual_std"] + pack["residual_mean"]


def choose_rule(true_val, base_val, residual_pred_val):
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    caps = [3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 1e9]
    rows = []
    for alpha in alphas:
        for cap in caps:
            correction = np.clip(residual_pred_val * alpha, -cap, cap)
            pred = base_val + correction
            m = metrics(true_val, pred)
            rows.append({
                "alpha": alpha,
                "cap_kg": cap,
                **m,
            })

    rules = pd.DataFrame(rows).sort_values(
        ["mae_kg", "alpha", "cap_kg"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return rules.iloc[0].to_dict(), rules


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cv2-root", required=True)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--force-features", action="store_true")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)

    cv2_root = Path(args.cv2_root)
    dataset_root = Path(args.dataset_root)
    output_dir = Path(args.output_dir) if args.output_dir else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_csv = cv2_root / "best_validation_predictions.csv"
    animals_csv = cv2_root / "animals_with_split.csv"
    checkpoint_path = cv2_root / "cattle_weight_cv2_best.pt"

    for p in (pred_csv, animals_csv, checkpoint_path):
        if not p.exists():
            raise FileNotFoundError(f"Arquivo obrigatório não encontrado: {p}")

    pred = pd.read_csv(pred_csv)
    animals_all = pd.read_csv(animals_csv)

    required_pred = {"animal_uid", "actual_weight_kg", "predicted_weight_kg"}
    missing = required_pred - set(pred.columns)
    if missing:
        raise RuntimeError(f"Faltam colunas em {pred_csv.name}: {sorted(missing)}")

    required_animals = {
        "animal_uid", "sex", "weight_kg", "side_image", "rear_image", "split"
    }
    missing = required_animals - set(animals_all.columns)
    if missing:
        raise RuntimeError(f"Faltam colunas em {animals_csv.name}: {sorted(missing)}")

    full_mae = float(
        np.mean(np.abs(
            pred["predicted_weight_kg"].to_numpy(dtype=float)
            - pred["actual_weight_kg"].to_numpy(dtype=float)
        ))
    )

    if len(pred) != EXPECTED_VALIDATION:
        raise RuntimeError(
            f"CV2 root inválido: N={len(pred)} predictions; esperado {EXPECTED_VALIDATION}."
        )

    # IMPORTANTE: daqui para frente usamos SOMENTE split=validation.
    validation_animals = animals_all[
        animals_all["split"].astype(str).str.lower() == "validation"
    ].copy()
    del animals_all

    merged = pred.merge(
        validation_animals[
            ["animal_uid", "sex", "weight_kg", "side_image", "rear_image"]
        ],
        on="animal_uid",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_VALIDATION:
        raise RuntimeError(
            f"Merge validation incompleto: {len(merged)} / {EXPECTED_VALIDATION}"
        )

    weight_delta = np.abs(
        merged["actual_weight_kg"].to_numpy(dtype=float)
        - merged["weight_kg"].to_numpy(dtype=float)
    )
    if float(np.max(weight_delta)) > 1e-5:
        raise RuntimeError(
            f"Peso diverge entre predictions e animals_with_split. Max={weight_delta.max()}"
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    ckpt_mae = float(checkpoint.get("validation_metrics", {}).get("mae_kg", float("nan")))
    if not np.isfinite(ckpt_mae):
        raise RuntimeError("Checkpoint sem validation_metrics.mae_kg.")
    if abs(ckpt_mae - full_mae) > 0.02:
        raise RuntimeError(
            "ARTEFATOS MISTURADOS: checkpoint e best_validation_predictions.csv "
            f"não pertencem à mesma execução. checkpoint MAE={ckpt_mae:.6f}, "
            f"CSV MAE={full_mae:.6f}."
        )
    print(f"[paired-run] Checkpoint MAE={ckpt_mae:.6f} | CSV MAE={full_mae:.6f} | OK")

    if checkpoint.get("architecture") != "convnext_tiny_two_view_shared":
        raise RuntimeError(
            f"Arquitetura inesperada: {checkpoint.get('architecture')}"
        )
    if int(checkpoint.get("image_size")) != 320:
        raise RuntimeError(f"image_size inesperado: {checkpoint.get('image_size')}")
    if checkpoint.get("legacy_pipeline_used") not in (False, None):
        raise RuntimeError("Checkpoint indica legacy pipeline.")
    if checkpoint.get("uses_batch_feature") not in (False, None):
        raise RuntimeError("Checkpoint usa batch como feature; experimento bloqueado.")

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda solicitado, mas CUDA não está disponível.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print("CATTLE WEIGHT — PAIRED CONVNEXT CV2 + NEURAL RESIDUAL CORRECTOR V1")
    print("=" * 100)
    print(f"CV2 root: {cv2_root}")
    print(f"Dataset: {dataset_root}")
    print(f"Output: {output_dir}")
    print(f"Device: {device}")
    print(f"Paired CV2 validation: N={len(pred)} | MAE={full_mae:.6f} kg")
    print(f"Architecture: {checkpoint['architecture']} | image={checkpoint['image_size']}")
    print("TEST 535: BLOCKED / NOT INFERRED / NOT USED")
    print()

    raw = extract_or_load_raw_features(
        merged=merged,
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        dataset_root=dataset_root,
        output_dir=output_dir,
        device=device,
        batch_size=args.batch_size,
        force=args.force_features,
    )

    X, reconstruction = build_residual_features(
        raw=raw,
        merged=merged,
        checkpoint=checkpoint,
        device=device,
    )

    y_true = merged["actual_weight_kg"].to_numpy(dtype=np.float32)
    y_base = merged["predicted_weight_kg"].to_numpy(dtype=np.float32)
    residual = y_true - y_base

    # 70% development / 30% holdout, stratificado por peso.
    dev_idx, hold_idx = stratified_indices(merged, 0.30, SEED)

    # Dentro do development: 80% treino / 20% early-validation.
    dev_df = merged.iloc[dev_idx].reset_index(drop=True)
    inner_train_local, inner_val_local = stratified_indices(dev_df, 0.20, SEED + 1)
    inner_train_idx = dev_idx[inner_train_local]
    inner_val_idx = dev_idx[inner_val_local]

    print()
    print("===== RESIDUAL SPLIT =====")
    print(f"Validation total:       {len(merged)}")
    print(f"Residual development:  {len(dev_idx)}")
    print(f"  train:               {len(inner_train_idx)}")
    print(f"  early/rule val:      {len(inner_val_idx)}")
    print(f"Residual HOLDOUT:      {len(hold_idx)}")
    print("TEST:                   0 usados")

    split_report = merged[["animal_uid", "actual_weight_kg", "predicted_weight_kg"]].copy()
    split_report["residual_kg"] = (
        split_report["actual_weight_kg"] - split_report["predicted_weight_kg"]
    )
    split_report["residual_role"] = ""
    split_report.loc[inner_train_idx, "residual_role"] = "residual_train"
    split_report.loc[inner_val_idx, "residual_role"] = "residual_rule_val"
    split_report.loc[hold_idx, "residual_role"] = "residual_holdout"
    split_report.to_csv(output_dir / "residual_v1_split.csv", index=False)

    baseline_inner = metrics(y_true[inner_val_idx], y_base[inner_val_idx])
    baseline_hold = metrics(y_true[hold_idx], y_base[hold_idx])

    seeds = [56049, 56050, 56051, 56052, 56053]
    models = []
    packs = []
    history_rows = []

    print()
    print("===== TRAIN RESIDUAL ENSEMBLE =====")
    for i, seed in enumerate(seeds, 1):
        model, pack, hist = train_one_seed(
            X_train=X[inner_train_idx],
            residual_train=residual[inner_train_idx],
            base_train=y_base[inner_train_idx],
            true_train=y_true[inner_train_idx],
            X_val=X[inner_val_idx],
            residual_val=residual[inner_val_idx],
            base_val=y_base[inner_val_idx],
            true_val=y_true[inner_val_idx],
            device=device,
            seed=seed,
        )
        models.append(model)
        packs.append(pack)
        history_rows.extend(hist)
        print(
            f"[{i}/{len(seeds)}] seed={seed} "
            f"best_epoch={pack['best_epoch']} "
            f"inner_val_unbounded_MAE={pack['best_val_mae_unbounded']:.3f}"
        )

    pd.DataFrame(history_rows).to_csv(
        output_dir / "residual_v1_training_history.csv", index=False
    )

    # Ensemble residual prediction
    val_resid_preds = np.stack([
        predict_pack(model, pack, X[inner_val_idx], device)
        for model, pack in zip(models, packs)
    ], axis=0)
    hold_resid_preds = np.stack([
        predict_pack(model, pack, X[hold_idx], device)
        for model, pack in zip(models, packs)
    ], axis=0)

    residual_pred_val = np.mean(val_resid_preds, axis=0)
    residual_pred_hold = np.mean(hold_resid_preds, axis=0)

    best_rule, rules = choose_rule(
        y_true[inner_val_idx],
        y_base[inner_val_idx],
        residual_pred_val,
    )
    rules.to_csv(output_dir / "residual_v1_rule_search_internal_val.csv", index=False)

    alpha = float(best_rule["alpha"])
    cap = float(best_rule["cap_kg"])
    correction_hold = np.clip(residual_pred_hold * alpha, -cap, cap)
    pred_hold = y_base[hold_idx] + correction_hold
    corrected_hold = metrics(y_true[hold_idx], pred_hold)

    improvement_hold = baseline_hold["mae_kg"] - corrected_hold["mae_kg"]

    holdout_out = merged.iloc[hold_idx][
        ["animal_uid", "sex", "actual_weight_kg", "predicted_weight_kg"]
    ].copy()
    holdout_out["base_error_kg"] = (
        holdout_out["predicted_weight_kg"] - holdout_out["actual_weight_kg"]
    )
    holdout_out["residual_pred_raw_kg"] = residual_pred_hold
    holdout_out["selected_alpha"] = alpha
    holdout_out["selected_cap_kg"] = cap
    holdout_out["applied_correction_kg"] = correction_hold
    holdout_out["corrected_weight_kg"] = pred_hold
    holdout_out["corrected_error_kg"] = (
        holdout_out["corrected_weight_kg"] - holdout_out["actual_weight_kg"]
    )
    holdout_out.to_csv(
        output_dir / "residual_v1_holdout_predictions.csv", index=False
    )

    # Salva ensemble + normalização para reprodutibilidade.
    model_bundle = {
        "version": "residual_corrector_v1",
        "base_checkpoint": str(checkpoint_path),
        "base_validation_mae_kg": full_mae,
        "base_checkpoint_validation_mae_kg": ckpt_mae,
        "feature_reconstruction": reconstruction,
        "selected_rule": {
            "alpha": alpha,
            "cap_kg": cap,
            "internal_val_mae_kg": float(best_rule["mae_kg"]),
        },
        "ensemble": packs,
        "mlp_states": [copy.deepcopy(m.state_dict()) for m in models],
        "seeds": seeds,
        "test_used": False,
    }
    torch.save(model_bundle, output_dir / "residual_v1_corrector.pt")

    summary = {
        "experiment": "ConvNeXt CV2 champion + Neural Residual Corrector V1",
        "base_full_validation": {
            "n": int(len(merged)),
            "mae_kg": full_mae,
        },
        "split": {
            "validation_total": int(len(merged)),
            "residual_development": int(len(dev_idx)),
            "residual_train": int(len(inner_train_idx)),
            "residual_rule_val": int(len(inner_val_idx)),
            "residual_holdout": int(len(hold_idx)),
            "test_used": False,
        },
        "head_reconstruction": reconstruction,
        "selected_rule_from_internal_val": {
            "alpha": alpha,
            "cap_kg": cap,
            "internal_val_baseline_mae_kg": baseline_inner["mae_kg"],
            "internal_val_corrected_mae_kg": float(best_rule["mae_kg"]),
            "internal_val_improvement_kg": (
                baseline_inner["mae_kg"] - float(best_rule["mae_kg"])
            ),
        },
        "holdout": {
            "baseline": baseline_hold,
            "corrected": corrected_hold,
            "improvement_mae_kg": improvement_hold,
        },
        "test_535_used": False,
    }

    with open(output_dir / "residual_v1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 100)
    print("RESIDUAL CORRECTOR V1 FINISHED")
    print("=" * 100)
    print(f"Paired CV2 full-validation benchmark: {full_mae:.3f} kg MAE (495; benchmark only)")
    print()
    print("INTERNAL RULE SELECTION — development only")
    print(f"Baseline internal-val MAE: {baseline_inner['mae_kg']:.3f} kg")
    print(f"Chosen alpha:              {alpha:.2f}")
    print(f"Chosen cap:                {cap:.1f} kg")
    print(f"Corrected internal MAE:    {float(best_rule['mae_kg']):.3f} kg")
    print()
    print("LOCKED HOLDOUT — this is the important result")
    print(f"Animals:                   {len(hold_idx)}")
    print(f"ConvNeXt baseline MAE:      {baseline_hold['mae_kg']:.3f} kg")
    print(f"Residual corrected MAE:     {corrected_hold['mae_kg']:.3f} kg")
    print(f"Improvement:                {improvement_hold:+.3f} kg")
    print(f"Baseline RMSE:              {baseline_hold['rmse_kg']:.3f} kg")
    print(f"Corrected RMSE:             {corrected_hold['rmse_kg']:.3f} kg")
    print(f"Baseline R2:                {baseline_hold['r2']:.4f}")
    print(f"Corrected R2:               {corrected_hold['r2']:.4f}")
    print()
    print("TEST 535 ANIMALS: NOT USED / NOT INFERRED.")
    print(f"Summary: {output_dir / 'residual_v1_summary.json'}")
    print(f"Holdout: {output_dir / 'residual_v1_holdout_predictions.csv'}")
    print(f"Model:   {output_dir / 'residual_v1_corrector.pt'}")

    if improvement_hold >= 1.0:
        print()
        print("SIGNAL: promising. Next step = OOF residual training on TRAIN before touching TEST.")
    elif improvement_hold > 0.0:
        print()
        print("SIGNAL: positive but small. Analyze holdout errors before investing in OOF training.")
    else:
        print()
        print("SIGNAL: V1 did not generalize on holdout. Do not touch TEST; redesign corrector/features.")


if __name__ == "__main__":
    main()
