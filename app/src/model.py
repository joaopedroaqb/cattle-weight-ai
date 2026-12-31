from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class CattleWeightNetV2(nn.Module):
    """
    Exact two-view ConvNeXt-Tiny architecture used by the CV2 checkpoints.

    Shared backbone:
        side -> ConvNeXt-Tiny -> fs (768)
        rear -> ConvNeXt-Tiny -> fr (768)

    Fusion:
        [fs, fr, |fs-fr|, metadata]
        metadata = sex_F, sex_M, sex_unknown, side_present, rear_present

    Head:
        Linear(2309, 512)
        GELU
        Dropout(0.25)
        Linear(512, 128)
        GELU
        Dropout(0.15)
        Linear(128, 1)
    """

    def __init__(self) -> None:
        super().__init__()

        backbone = models.convnext_tiny(weights=None)
        backbone.classifier[2] = nn.Identity()
        self.backbone = backbone

        feat_dim = 768
        meta_dim = 5

        self.head = nn.Sequential(
            nn.Linear(feat_dim * 3 + meta_dim, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        side: torch.Tensor,
        rear: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        fs = self.backbone(side)
        fr = self.backbone(rear)

        fused = torch.cat(
            [fs, fr, torch.abs(fs - fr), meta],
            dim=1,
        )

        return self.head(fused).squeeze(1)
