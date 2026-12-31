from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


def default_config() -> dict[str, Any]:
    downloads = Path("..")

    model_a = _first_existing(
        downloads / "models/cv2" / "cattle_weight_cv2_best.pt",
        downloads / "models/cv2" / "cattle_weight_cv2_best.pt",
    )

    model_b = downloads / "models/cv2b" / "cattle_weight_cv2_best.pt"

    split_csv = _first_existing(
        downloads / "data/animals_with_split.csv",
        downloads / "data/animals_with_split.csv",
    )

    return {
        "app_name": "Cattle Weight AI • Pilot",
        "model_a_path": str(model_a),
        "model_b_path": str(model_b),
        "dataset_root": str(
            downloads / "data/archive" / "www.acmeai.tech Dataset - BMGF-LivestockWeight-CV"
        ),
        "split_csv": str(split_csv),
        "tta_validation_csv": str(
            downloads / "data/cv21_tta_validation_predictions.csv"
        ),
        "cv2b_validation_csv": str(
            downloads
            / "data/best_validation_predictions.csv"
        ),
        "output_dir": str(PROJECT_ROOT / "outputs"),
        "device": "auto",
        "final_weights": {
            "model_a_of": 0.70,
            "model_a_ff": 0.30,
            "base_tta": 0.81,
            "model_b_oo": 0.19,
        },
        "validation_references": {
            "cv2_paired_mae_kg": 22.567687906739,
            "base_tta_full_validation_mae_kg": 22.420768,
            "two_model_oof_mae_kg": 22.352887,
            "stable_81_19_full_validation_mae_exploratory_kg": 22.326508,
        },
    }


def load_config() -> dict[str, Any]:
    cfg = default_config()
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg.update(saved)
        except Exception:
            pass
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
