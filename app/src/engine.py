from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from .model import CattleWeightNetV2


IMAGE_SIZE = 320
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PadToSquare:
    def __call__(self, img: Image.Image) -> Image.Image:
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


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            PadToSquare(),
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")

    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA foi solicitado, mas não está disponível.")
        return torch.device("cuda")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_meta(
    sex: str,
    side_present: float,
    rear_present: float,
) -> torch.Tensor:
    sex = str(sex).strip().upper()

    if sex == "F":
        sex_vec = [1.0, 0.0, 0.0]
    elif sex == "M":
        sex_vec = [0.0, 1.0, 0.0]
    else:
        sex_vec = [0.0, 0.0, 1.0]

    return torch.tensor(
        [sex_vec + [float(side_present), float(rear_present)]],
        dtype=torch.float32,
    )


@dataclass
class LoadedModel:
    model: CattleWeightNetV2
    checkpoint: dict[str, Any]
    stored_mae: float


class CattleWeightEngine:
    """
    Local inference engine.

    Final deployable rule frozen from the no-training refinement phase:

        BASE_TTA = 0.70 * ModelA_OF + 0.30 * ModelA_FF
        FINAL    = 0.81 * BASE_TTA + 0.19 * ModelB_OO

    OF:
        side original + rear horizontally flipped

    FF:
        side horizontally flipped + rear horizontally flipped

    OO:
        both views original
    """

    def __init__(
        self,
        model_a_path: str | Path,
        model_b_path: str | Path,
        device: str = "auto",
        model_a_expected_mae: float = 22.567687906739,
        model_b_expected_mae: float = 23.046034391955835,
    ) -> None:
        self.device = resolve_device(device)
        self.transform = build_transform()

        self.model_a = self._load_model(
            Path(model_a_path),
            expected_mae=model_a_expected_mae,
        )
        self.model_b = self._load_model(
            Path(model_b_path),
            expected_mae=model_b_expected_mae,
        )

    def _load_model(
        self,
        checkpoint_path: Path,
        expected_mae: float | None,
    ) -> LoadedModel:
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        ckpt = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if ckpt.get("architecture") != "convnext_tiny_two_view_shared":
            raise RuntimeError(
                f"Arquitetura inesperada em {checkpoint_path}: "
                f"{ckpt.get('architecture')}"
            )

        if int(ckpt.get("image_size", -1)) != IMAGE_SIZE:
            raise RuntimeError(
                f"Checkpoint {checkpoint_path} usa "
                f"image_size={ckpt.get('image_size')}; esperado {IMAGE_SIZE}."
            )

        stored_mae = float(
            ckpt.get("validation_metrics", {}).get(
                "mae_kg",
                float("nan"),
            )
        )

        if (
            expected_mae is not None
            and abs(stored_mae - expected_mae) > 0.02
        ):
            raise RuntimeError(
                f"Checkpoint não corresponde ao modelo esperado. "
                f"MAE armazenado={stored_mae:.6f}; "
                f"esperado~{expected_mae:.6f}."
            )

        model = CattleWeightNetV2()
        model.load_state_dict(
            ckpt["model_state_dict"],
            strict=True,
        )
        model.eval()
        model.to(self.device)

        return LoadedModel(
            model=model,
            checkpoint=ckpt,
            stored_mae=stored_mae,
        )

    @staticmethod
    def _blank() -> Image.Image:
        return Image.new(
            "RGB",
            (IMAGE_SIZE, IMAGE_SIZE),
            (0, 0, 0),
        )

    def _prepare_image(
        self,
        image: Image.Image | None,
    ) -> tuple[Image.Image, float]:
        if image is None:
            return self._blank(), 0.0

        return image.convert("RGB"), 1.0

    @torch.inference_mode()
    def _predict_variant(
        self,
        loaded: LoadedModel,
        side_img: Image.Image,
        rear_img: Image.Image,
        meta: torch.Tensor,
        flip_side: bool,
        flip_rear: bool,
    ) -> float:
        if flip_side:
            side_img = side_img.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        if flip_rear:
            rear_img = rear_img.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        side_t = (
            self.transform(side_img)
            .unsqueeze(0)
            .to(self.device)
        )
        rear_t = (
            self.transform(rear_img)
            .unsqueeze(0)
            .to(self.device)
        )
        meta_t = meta.to(self.device)

        pred_norm = loaded.model(
            side_t,
            rear_t,
            meta_t,
        )

        y_mean = float(loaded.checkpoint["y_mean"])
        y_std = float(loaded.checkpoint["y_std"])

        return float(
            pred_norm.item() * y_std + y_mean
        )

    def predict(
        self,
        side: Image.Image | None,
        rear: Image.Image | None,
        sex: str = "U",
    ) -> dict[str, Any]:
        side_img, side_present = self._prepare_image(side)
        rear_img, rear_present = self._prepare_image(rear)

        if not side_present and not rear_present:
            raise ValueError(
                "Envie pelo menos uma imagem lateral ou traseira."
            )

        meta = build_meta(
            sex=sex,
            side_present=side_present,
            rear_present=rear_present,
        )

        model_a_of = self._predict_variant(
            self.model_a,
            side_img,
            rear_img,
            meta,
            flip_side=False,
            flip_rear=True,
        )

        model_a_ff = self._predict_variant(
            self.model_a,
            side_img,
            rear_img,
            meta,
            flip_side=True,
            flip_rear=True,
        )

        base_tta = (
            0.70 * model_a_of
            + 0.30 * model_a_ff
        )

        model_b_oo = self._predict_variant(
            self.model_b,
            side_img,
            rear_img,
            meta,
            flip_side=False,
            flip_rear=False,
        )

        final = (
            0.81 * base_tta
            + 0.19 * model_b_oo
        )

        return {
            "estimated_weight_kg": float(final),
            "side_present": bool(side_present),
            "rear_present": bool(rear_present),
            "sex": str(sex).upper(),
            "components": {
                "model_a_of_kg": float(model_a_of),
                "model_a_ff_kg": float(model_a_ff),
                "model_a_tta_70_30_kg": float(base_tta),
                "model_b_oo_kg": float(model_b_oo),
            },
            "diagnostics": {
                "tta_disagreement_kg": float(
                    abs(model_a_of - model_a_ff)
                ),
                "model_disagreement_kg": float(
                    abs(base_tta - model_b_oo)
                ),
            },
            "ensemble": {
                "base_formula": "0.70*ModelA_OF + 0.30*ModelA_FF",
                "final_formula": "0.81*BASE_TTA + 0.19*ModelB_OO",
            },
            "checkpoint_info": {
                "model_a_validation_mae_kg": self.model_a.stored_mae,
                "model_b_validation_mae_kg": self.model_b.stored_mae,
            },
        }
