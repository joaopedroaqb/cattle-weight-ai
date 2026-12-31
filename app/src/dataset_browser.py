from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


def load_split_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {
        "animal_uid",
        "split",
        "side_image",
        "rear_image",
    }

    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(
            f"animals_with_split.csv sem colunas: {sorted(missing)}"
        )

    return df


def _source_rank(path: Path) -> int:
    parts = {p.lower() for p in path.parts}

    if "vector" in parts:
        return 0

    if "pixel" in parts:
        return 1

    return 2


@lru_cache(maxsize=2)
def build_image_index(dataset_root: str) -> dict[str, str]:
    """
    Build a basename -> local path index.

    Paths/filenames are used internally only.
    The UI deliberately does not expose dataset filenames because
    the raw dataset filenames encode the animal's weight.
    """
    root = Path(dataset_root)

    if not root.exists():
        raise FileNotFoundError(root)

    candidates: dict[str, list[Path]] = {}

    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        for path in root.rglob(pattern):
            candidates.setdefault(
                path.name,
                [],
            ).append(path)

    index: dict[str, str] = {}

    for name, paths in candidates.items():
        best = sorted(
            paths,
            key=lambda p: (
                _source_rank(p),
                str(p),
            ),
        )[0]

        index[name] = str(best)

    return index


def _basename(value: Any) -> str:
    if value is None:
        return ""

    text = str(value).strip()

    if not text or text.lower() == "nan":
        return ""

    # Handles both Windows and Kaggle/Linux paths.
    return text.replace("\\", "/").split("/")[-1]


def resolve_sample_images(
    row: pd.Series,
    dataset_root: str,
) -> tuple[Image.Image | None, Image.Image | None]:
    index = build_image_index(dataset_root)

    side_name = _basename(row.get("side_image"))
    rear_name = _basename(row.get("rear_image"))

    side = None
    rear = None

    if side_name and side_name in index:
        side = Image.open(index[side_name]).convert("RGB")

    if rear_name and rear_name in index:
        rear = Image.open(index[rear_name]).convert("RGB")

    return side, rear


def sample_table_for_split(
    df: pd.DataFrame,
    split: str,
) -> pd.DataFrame:
    out = df[
        df["split"].astype(str).str.lower()
        == str(split).lower()
    ].copy()

    return out.reset_index(drop=True)
