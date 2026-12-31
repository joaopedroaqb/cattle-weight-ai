from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def regression_metrics(
    y_true,
    y_pred,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)

    err = p - y
    ae = np.abs(err)

    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)

    return {
        "mae_kg": float(ae.mean()),
        "rmse_kg": float(
            np.sqrt(np.mean(err**2))
        ),
        "mape_pct": float(
            np.mean(
                ae
                / np.maximum(
                    np.abs(y),
                    1e-6,
                )
            )
            * 100
        ),
        "r2": float(
            1.0 - ss_res / ss_tot
        )
        if ss_tot > 0
        else float("nan"),
        "bias_kg": float(err.mean()),
        "within_10kg_pct": float(
            (ae <= 10).mean() * 100
        ),
        "within_20kg_pct": float(
            (ae <= 20).mean() * 100
        ),
    }


def _find_col(
    df: pd.DataFrame,
    names: list[str],
) -> str | None:
    low = {
        str(c).lower(): c
        for c in df.columns
    }

    for name in names:
        if name.lower() in low:
            return low[name.lower()]

    return None


def load_validation_analysis(
    tta_csv: str | Path,
    cv2b_csv: str | Path,
) -> tuple[pd.DataFrame, dict[str, float]]:
    tta_csv = Path(tta_csv)
    cv2b_csv = Path(cv2b_csv)

    if not tta_csv.exists():
        raise FileNotFoundError(tta_csv)

    if not cv2b_csv.exists():
        raise FileNotFoundError(cv2b_csv)

    tta = pd.read_csv(tta_csv)
    cv2b = pd.read_csv(cv2b_csv)

    uid_col = _find_col(
        cv2b,
        ["animal_uid", "uid"],
    )

    pred_col = _find_col(
        cv2b,
        [
            "predicted_weight_kg",
            "prediction_kg",
            "pred_kg",
            "y_pred",
            "prediction",
            "predicted",
        ],
    )

    if uid_col is None or pred_col is None:
        raise RuntimeError(
            "Não consegui identificar UID/previsão "
            "no CSV do CV2B."
        )

    aux = cv2b[
        [uid_col, pred_col]
    ].copy()

    aux.columns = [
        "animal_uid",
        "cv2b_pred_kg",
    ]

    aux["animal_uid"] = (
        aux["animal_uid"].astype(str)
    )

    df = tta.copy()
    df["animal_uid"] = (
        df["animal_uid"].astype(str)
    )

    df = df.merge(
        aux,
        on="animal_uid",
        how="inner",
        validate="one_to_one",
    )

    if len(df) != 495:
        raise RuntimeError(
            f"Esperava 495 animais de validação; "
            f"merge retornou {len(df)}."
        )

    y = df[
        "actual_weight_kg"
    ].to_numpy(float)

    of = df[
        "of_rear_flip_pred_kg"
    ].to_numpy(float)

    ff = df[
        "ff_both_flip_pred_kg"
    ].to_numpy(float)

    base = (
        0.70 * of
        + 0.30 * ff
    )

    final = (
        0.81 * base
        + 0.19
        * df[
            "cv2b_pred_kg"
        ].to_numpy(float)
    )

    df["base_tta_pred_kg"] = base
    df["final_81_19_pred_kg"] = final

    df["final_abs_error_kg"] = np.abs(
        final - y
    )

    df["base_abs_error_kg"] = np.abs(
        base - y
    )

    df["tta_disagreement_kg"] = np.abs(
        of - ff
    )

    df["model_disagreement_kg"] = np.abs(
        base
        - df[
            "cv2b_pred_kg"
        ].to_numpy(float)
    )

    thresholds = {
        "tta_p50": float(
            np.percentile(
                df["tta_disagreement_kg"],
                50,
            )
        ),
        "tta_p75": float(
            np.percentile(
                df["tta_disagreement_kg"],
                75,
            )
        ),
        "tta_p90": float(
            np.percentile(
                df["tta_disagreement_kg"],
                90,
            )
        ),
        "model_p50": float(
            np.percentile(
                df["model_disagreement_kg"],
                50,
            )
        ),
        "model_p75": float(
            np.percentile(
                df["model_disagreement_kg"],
                75,
            )
        ),
        "model_p90": float(
            np.percentile(
                df["model_disagreement_kg"],
                90,
            )
        ),
    }

    return df, thresholds


def stability_label(
    tta_disagreement: float,
    model_disagreement: float,
    thresholds: dict[str, float] | None,
) -> tuple[str, str]:
    """
    This is an empirical stability indicator, NOT a calibrated
    probability/confidence score.
    """
    if not thresholds:
        return (
            "Não calibrada",
            "Sem distribuição local de validação disponível.",
        )

    if (
        tta_disagreement <= thresholds["tta_p50"]
        and model_disagreement
        <= thresholds["model_p50"]
    ):
        return (
            "Alta estabilidade",
            "As discordâncias estão abaixo da mediana "
            "observada na validação.",
        )

    if (
        tta_disagreement <= thresholds["tta_p75"]
        and model_disagreement
        <= thresholds["model_p75"]
    ):
        return (
            "Boa estabilidade",
            "As discordâncias estão dentro dos 75% "
            "mais estáveis da validação.",
        )

    if (
        tta_disagreement > thresholds["tta_p90"]
        or model_disagreement
        > thresholds["model_p90"]
    ):
        return (
            "Atenção",
            "Uma das discordâncias está acima do percentil 90 "
            "da validação. Vale revisar a qualidade das imagens.",
        )

    return (
        "Estabilidade moderada",
        "A discordância está acima da região mais estável, "
        "mas não chegou ao percentil 90.",
    )


def weight_bin(weight: float) -> str:
    w = float(weight)

    if w < 100:
        return "<100"

    if w < 125:
        return "100–124"

    if w < 150:
        return "125–149"

    if w < 175:
        return "150–174"

    if w < 200:
        return "175–199"

    if w < 250:
        return "200–249"

    return "250+"
