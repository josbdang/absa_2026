"""
CE / weighted CE / focal, each reporting its own OPERABILITY.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropy(nn.Module):
    name = "ce"

    def __init__(self, **_: object) -> None:
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets)

    def telemetry(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
        return {"loss_reweighting_fraction": 0.0}


class WeightedCE(nn.Module):
    """w_c = N / (C * n_c). The straightforward imbalance treatment."""

    name = "wce"

    def __init__(self, class_weights: torch.Tensor, **_: object) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.class_weights)

    def telemetry(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
        w = self.class_weights[targets]
        return {
            "effective_class_ratio": float(w.max() / w.min()),
            "mean_sample_weight": float(w.mean()),
        }


class FocalLoss(nn.Module):
    """
    FL(p_t) = -alpha_t (1 - p_t)^gamma log(p_t)   (Lin et al., ICCV 2017)

    NOTE ON THE THESIS-ERA IMPLEMENTATION. The plan's draft computed
        ce = F.cross_entropy(logits, targets, weight=alpha, reduction='none')
        pt = torch.exp(-ce)
    which is WRONG when alpha is supplied: `ce` is then the *weighted* loss, so
    exp(-ce) is not p_t but p_t**alpha. The modulating factor is computed from a
    corrupted probability. We take p_t from the unweighted log-probability and
    apply alpha separately, which is the published formulation.
    """

    name = "focal"

    def __init__(self, gamma: float = 2.0, class_weights: torch.Tensor | None = None,
                 **_: object) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if class_weights is None:
            self.register_buffer("alpha", None)
        else:
            self.register_buffer("alpha", class_weights)

    def _pt(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1)
        return logp.gather(1, targets.unsqueeze(1)).squeeze(1).exp()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = logp.exp()
        loss = -((1.0 - pt) ** self.gamma) * logp
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()

    def telemetry(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
        """
        G7c operability. `modulation_mean` is the mean of (1-p_t)^gamma: the share
        of loss mass surviving the down-weighting. Near 1 => focal is doing nothing
        (every example is hard); near 0 => it has switched the loss off.
        `frac_downweighted_90pct` counts confidently-correct examples, which are
        exactly the ones focal loss exists to suppress. If that fraction is ~0,
        focal loss has no leverage on this data and the arm is inert BY
        CONSTRUCTION, not by experiment -- report it and say so.
        """
        with torch.no_grad():
            pt = self._pt(logits, targets)
            modulation = (1.0 - pt) ** self.gamma
            return {
                "modulation_mean": float(modulation.mean()),
                "modulation_median": float(modulation.median()),
                "frac_downweighted_90pct": float((modulation < 0.1).float().mean()),
                "mean_pt": float(pt.mean()),
            }


def build_loss(name: str, class_weights: torch.Tensor | None = None,
               gamma: float = 2.0) -> nn.Module:
    """    Previously every focal arm received `class_weights` as alpha, because the
    caller always passed them. That makes the "focal" arm *alpha-weighted focal*,
    so its effect is gamma AND class weighting together -- and it cannot be
    compared against WCE to isolate what gamma contributes. The loss ablation
    would have answered a different question from the one it asks.

    The arms are now explicit:
      focal_g1 / focal_g2   -- gamma only, NO alpha. Isolates the modulating term.
      focal_g2_alpha        -- gamma AND alpha. The combined treatment.
    Anything comparing focal against WCE must use the alpha-free arms.
    """
    name = name.lower()
    if name == "ce":
        return CrossEntropy()
    if name == "wce":
        if class_weights is None:
            raise ValueError("wce requires class_weights")
        return WeightedCE(class_weights)
    if name.startswith("focal"):
        use_alpha = name.endswith("_alpha")
        stem = name[:-len("_alpha")] if use_alpha else name
        if stem.endswith("g1"):
            g = 1.0
        elif stem.endswith("g2"):
            g = 2.0
        else:
            g = gamma
        if use_alpha and class_weights is None:
            raise ValueError(f"{name} requires class_weights")
        return FocalLoss(gamma=g, class_weights=class_weights if use_alpha else None)
    if name == "threshold":
        return CrossEntropy()
    raise ValueError(f"unknown loss {name!r}")
