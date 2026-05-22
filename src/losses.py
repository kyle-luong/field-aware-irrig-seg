"""Segmentation losses + field-aware auxiliary losses.

Auxiliary losses (used when in_channels has a field instance map alongside):
- field_consistency_kl  (L_cons in the formulation):
    L_cons = (1/K) sum_k (1/|P_k|) sum_{p in P_k}  KL(mu_k || p_hat(p))
  where mu_k is the mean predicted probability across field k's pixels.
- field_consistency_js  (L_mask variant):
    same per-field grouping, but uses Jensen-Shannon divergence between each
    pixel's prediction and its field prototype.

Both ignore pixels with instance id 0 (no field assigned).
"""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_loss(name: str, num_classes: int, ce_weight: float = 0.5, dice_weight: float = 0.5):
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
    if name == "ce":      return ce
    if name == "dice":    return dice
    if name == "dice_ce": return _Combined(ce, dice, ce_weight, dice_weight)
    raise ValueError(name)


class _Combined(nn.Module):
    def __init__(self, ce, dice, w_ce, w_dice):
        super().__init__()
        self.ce, self.dice, self.w_ce, self.w_dice = ce, dice, w_ce, w_dice

    def forward(self, logits, target):
        return self.w_ce * self.ce(logits, target) + self.w_dice * self.dice(logits, target)


# ---------------------------------------------------------------- field-aware

_EPS = 1e-8


def _field_means_per_pixel(probs: torch.Tensor, inst: torch.Tensor) -> torch.Tensor:
    """For each pixel, return the mean prob vector of its field. Output shape == probs.
    inst: (B, H, W) int; background (id 0) keeps its own prob (won't be used)."""
    B, C, H, W = probs.shape
    out = probs.clone()
    for b in range(B):
        ids = torch.unique(inst[b])
        for k in ids:
            if k.item() == 0:
                continue
            mask = inst[b] == k             # (H, W)
            n = mask.sum()
            if n < 2:
                continue
            mu = probs[b, :, mask].mean(dim=1)        # (C,)
            out[b, :, mask] = mu[:, None]
    return out


def _field_pixel_mask(inst: torch.Tensor) -> torch.Tensor:
    """1 where pixel belongs to a field (id > 0), else 0.  (B, H, W) float."""
    return (inst > 0).float()


def field_consistency_kl(logits: torch.Tensor, inst: torch.Tensor) -> torch.Tensor:
    """KL(mu_k || pixel_pred), averaged over field pixels."""
    log_p = F.log_softmax(logits, dim=1)
    p = log_p.exp()
    mu = _field_means_per_pixel(p, inst).clamp_min(_EPS)
    log_mu = mu.log()
    # KL(mu || p) = sum_c mu * (log mu - log p)
    kl = (mu * (log_mu - log_p)).sum(dim=1)            # (B, H, W)
    mask = _field_pixel_mask(inst)
    denom = mask.sum().clamp_min(1.0)
    return (kl * mask).sum() / denom


def field_consistency_js(logits: torch.Tensor, inst: torch.Tensor) -> torch.Tensor:
    """JS(pixel_pred, mu_k), averaged over field pixels."""
    log_p = F.log_softmax(logits, dim=1)
    p = log_p.exp()
    mu = _field_means_per_pixel(p, inst).clamp_min(_EPS)
    m = (0.5 * (p + mu)).clamp_min(_EPS)
    log_m = m.log()
    log_mu = mu.log()
    # JS = 0.5 KL(p||m) + 0.5 KL(mu||m)
    kl_pm = (p * (log_p - log_m)).sum(dim=1)
    kl_mum = (mu * (log_mu - log_m)).sum(dim=1)
    js = 0.5 * (kl_pm + kl_mum)
    mask = _field_pixel_mask(inst)
    denom = mask.sum().clamp_min(1.0)
    return (js * mask).sum() / denom
