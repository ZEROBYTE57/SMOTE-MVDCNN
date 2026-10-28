"""MV-DCNN: Multi-View Deep Convolutional Neural Network (Sec. 4.1, Table 4.1, Figs 4.2/4.3).

Input  x: (B, 4, 1, 224, 224), views ordered [LCC, LMLO, RCC, RMLO].

Each view has its own (non-shared) branch:
    [Conv3x3 -> BatchNorm -> ReLU -> MaxPool2x2] x 4 with 32, 64, 128, 256 filters
    224 -> 112x112x32 -> 56x56x64 -> 28x28x128 -> 14x14x256
    -> Global Average Pooling -> 256-D feature (+ dropout)
Fusion: concatenate the 4 x 256 features -> 1024-D
Head:   1024 -> 512 -> 256 -> 128 -> 1 (ReLU + dropout between layers)
The model returns a logit; sigmoid gives P(malignant). Training uses
BCEWithLogitsLoss, which applies the sigmoid internally.

Parameter count: ~2.24M (thesis Table 11: ~2.2M, ~8.8 MB).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class ViewBranch(nn.Module):
    """View-specific convolutional branch (Fig. 4.3) -> 256-D feature vector."""

    def __init__(self, in_ch=1, channels=(32, 64, 128, 256), k=3, dropout=0.2):
        super().__init__()
        layers, c = [], in_ch
        for co in channels:
            layers.append(ConvBlock(c, co, k))
            c = co
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.out_dim = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.pool(self.features(x)).flatten(1))


class MVDCNN(nn.Module):
    def __init__(self, in_channels=1, branch_channels=(32, 64, 128, 256), kernel_size=3,
                 branch_dropout=0.2, head_dims=(512, 256, 128), head_dropout=0.5, num_views=4):
        super().__init__()
        self.num_views = num_views
        self.branches = nn.ModuleList(
            ViewBranch(in_channels, tuple(branch_channels), kernel_size, branch_dropout) for _ in range(num_views)
        )
        dims = [self.branches[0].out_dim * num_views, *head_dims]   # 1024, 512, 256, 128
        head = []
        for a, b in zip(dims[:-1], dims[1:]):
            head += [nn.Linear(a, b), nn.ReLU(inplace=True), nn.Dropout(head_dropout)]
        head.append(nn.Linear(dims[-1], 1))
        self.head = nn.Sequential(*head)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x[:, i]) for i, branch in enumerate(self.branches)]
        return self.head(torch.cat(feats, dim=1)).squeeze(1)       # (B,) logits


def build_model(cfg: dict) -> MVDCNN:
    m = cfg["model"]
    return MVDCNN(m["in_channels"], m["branch_channels"], m["kernel_size"],
                  m["branch_dropout"], m["head_dims"], m["head_dropout"], len(cfg["views"]))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    from .config import load_config

    model = build_model(load_config("configs/config.yaml"))
    out = model(torch.randn(2, 4, 1, 224, 224))
    n = count_parameters(model)
    print(f"output {tuple(out.shape)} | parameters {n:,} ({n / 1e6:.2f}M, {n * 4 / 2**20:.1f} MB fp32)")
