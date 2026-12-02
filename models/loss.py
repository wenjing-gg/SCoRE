"""SCoRE objectives, following the manuscript's equations (11)--(16).

The public interfaces use ``S`` for background/WT segmentation logits,
``z_met`` for patient-level classification logits, and ``z_levels`` for
the four intermediate encoder predictions.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AdaptiveUncertaintyFocalLoss(nn.Module):
    """Equations (11)--(13), averaged over the minibatch.

    ``z`` has shape [B, C] and ``y`` contains the true-class indices t.
    The manuscript uses C = 2, gamma = 2, beta = 1 and epsilon_max = 0.1.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        beta: float = 1.0,
        epsilon_max: float = 0.1,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.beta = beta
        self.epsilon_max = epsilon_max

    def forward(self, z: Tensor, y: Tensor) -> Tensor:
        C = z.shape[-1]
        log_p = F.log_softmax(z, dim=-1)
        p_t = log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1).exp()
        epsilon_t = self.epsilon_max * p_t.pow(self.beta)  # Equation (11).
        y_gt = F.one_hot(y, num_classes=C).to(dtype=z.dtype)
        y_tilde = (1 - epsilon_t[:, None]) * y_gt + epsilon_t[:, None] / C
        L_AUFL = -(1 - p_t).pow(self.gamma) * (y_tilde * log_p).sum(-1)
        return L_AUFL.mean()


def self_distillation_loss(
    z_met: Tensor,
    z_levels: Sequence[Tensor],
    y: Tensor,
    aufl: AdaptiveUncertaintyFocalLoss,
) -> Tensor:
    """Equation (14), with L = 4 supervised encoder levels.

    ``z_levels[l]`` corresponds to z^(l). The final patient-level distribution
    ``p_met = softmax(z_met)`` supplies the reference denoted p^(L) in the
    equation and described as the final output in the accompanying text.
    Each KL term is KL(p^(l) || p_met), with equal weights across levels.
    """
    L = len(z_levels)
    if L != 4:
        raise ValueError("SCoRE supervises four encoder levels (L = 4).")

    log_p_met = F.log_softmax(z_met, dim=-1)
    supervised = torch.stack([aufl(z_l, y) for z_l in z_levels]).mean()
    alignment = []
    for z_l in z_levels:
        log_p_l = F.log_softmax(z_l, dim=-1)
        p_l = log_p_l.exp()
        alignment.append((p_l * (log_p_l - log_p_met)).sum(-1).mean())
    L_aux = supervised + torch.stack(alignment).mean()
    return L_aux


class SoftDiceLoss(nn.Module):
    """Per-sample, per-class soft Dice with squared probability normalization.

    The numerator is 2 * sum(p_seg * y_onehot) + smooth_nr, and the
    denominator is sum(p_seg**2 + y_onehot**2) + smooth_dr. The defaults
    retain the squared-prediction convention of the original implementation.
    Background and WT both contribute to the [B, 2] loss tensor.
    """

    def __init__(self, smooth_nr: float = 1e-5, smooth_dr: float = 1e-5) -> None:
        super().__init__()
        self.smooth_nr = smooth_nr
        self.smooth_dr = smooth_dr

    def forward(self, p_seg: Tensor, y_onehot: Tensor) -> Tensor:
        spatial_axes = tuple(range(2, p_seg.ndim))
        intersection = (p_seg * y_onehot).sum(dim=spatial_axes)
        denominator = (p_seg.square() + y_onehot.square()).sum(dim=spatial_axes)
        return 1 - (2 * intersection + self.smooth_nr) / (denominator + self.smooth_dr)


class CEDiceLoss3D(nn.Module):
    """Equation (15), L_seg = L_CE + L_Dice for two-channel logits.

    ``dice_loss(p_seg, y_onehot)`` supplies the per-sample, per-class soft
    Dice loss. Its output has shape [B, 2] and is averaged here.
    SoftDiceLoss supplies the default normalization and smoothing.
    """

    def __init__(self, dice_loss: nn.Module | None = None) -> None:
        super().__init__()
        self.dice_loss = SoftDiceLoss() if dice_loss is None else dice_loss

    def forward(self, S: Tensor, y_seg: Tensor) -> Tensor:
        """S is [B, 2, D, H, W], y_seg is [B, D, H, W]."""
        p_seg = F.softmax(S, dim=1)
        y_onehot = F.one_hot(y_seg, num_classes=2).movedim(-1, 1)
        y_onehot = y_onehot.to(dtype=S.dtype)
        L_CE = F.cross_entropy(S, y_seg)
        L_Dice = self.dice_loss(p_seg, y_onehot).mean()
        return L_CE + L_Dice


class MultiTaskLoss(nn.Module):
    """Equation (16), jointly weighting the three task objectives.

    ``log_sigma`` stores log(sigma_cls), log(sigma_seg), log(sigma_aux).
    Each sigma is positive through exponentiation. ``L_bal`` is the raw
    balancing objective from equation (10), weighted by 0.01 exactly once.
    """

    def __init__(self, dice_loss: nn.Module | None = None) -> None:
        super().__init__()
        self.aufl = AdaptiveUncertaintyFocalLoss()
        self.segmentation_loss = CEDiceLoss3D(dice_loss)
        self.log_sigma = nn.Parameter(torch.zeros(3))

    def forward(
        self,
        S: Tensor,
        z_met: Tensor,
        z_levels: Sequence[Tensor],
        y_seg: Tensor,
        y_cls: Tensor,
        L_bal: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        L_cls = self.aufl(z_met, y_cls)
        L_seg = self.segmentation_loss(S, y_seg)
        L_aux = self_distillation_loss(z_met, z_levels, y_cls, self.aufl)
        task_losses = torch.stack((L_cls, L_seg, L_aux))
        L_joint = (
            (task_losses / (2 * self.log_sigma.exp().square())).sum()
            + 0.5 * self.log_sigma.sum()
            + 0.01 * L_bal
        )
        return L_joint, {
            "L_cls": L_cls,
            "L_seg": L_seg,
            "L_aux": L_aux,
            "L_bal": L_bal,
            "L_joint": L_joint,
        }


__all__ = [
    "AdaptiveUncertaintyFocalLoss",
    "self_distillation_loss",
    "SoftDiceLoss",
    "CEDiceLoss3D",
    "MultiTaskLoss",
]
