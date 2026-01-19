"model architecture, classifier"
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MembershipCollector(nn.Module):
    """
    Per-view MLP -> nonnegative memberships -> L^3 normalize -> convert to prob-like vector.
    Input : (B, D_view)
    Output: (B, C) sums to 1
    """
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.eps = 1e-12

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = F.softplus(self.net(x))  # (B,C) >=0
        norm = torch.pow(torch.sum(torch.pow(m, 3), dim=1, keepdim=True) + self.eps, 1.0 / 3.0)
        m = m / norm
        p = m / (m.sum(dim=1, keepdim=True) + self.eps)
        return p


class MultiViewFuzzyNet(nn.Module):
    """
    x_views: (B, V, D_view) -> fused probs (B, C)
    """
    def __init__(
        self,
        num_views: int,
        in_dim_per_view: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.eps = 1e-12

        self.collectors = nn.ModuleList(
            [MembershipCollector(in_dim_per_view, hidden_dim, num_classes, dropout) for _ in range(num_views)]
        )

        self.view_weight_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    @staticmethod
    def entropy(p: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return -(p * torch.log(p + eps)).sum(dim=1, keepdim=True)

    def forward(self, x_views: torch.Tensor) -> torch.Tensor:
        B, V, D = x_views.shape
        assert V == self.num_views, f"Expected {self.num_views} views, got {V}"

        probs = []
        entrs = []
        for v in range(V):
            p_v = self.collectors[v](x_views[:, v, :])
            probs.append(p_v)
            entrs.append(self.entropy(p_v, self.eps))

        probs = torch.stack(probs, dim=1)   # (B,V,C)
        entrs = torch.stack(entrs, dim=1)   # (B,V,1)

        scores = self.view_weight_mlp(-entrs)                 # (B,V,1)
        w = torch.softmax(scores.squeeze(-1), dim=1)          # (B,V)
        fused = torch.sum(probs * w.unsqueeze(-1), dim=1)     # (B,C)
        fused = fused / (fused.sum(dim=1, keepdim=True) + self.eps)
        return fused
