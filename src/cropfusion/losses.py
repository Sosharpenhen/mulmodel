from __future__ import annotations

import torch


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(prediction.dtype)
    return (((prediction - target) ** 2) * weights).sum() / weights.sum().clamp_min(1.0)


def masked_mae(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(prediction.dtype)
    return ((prediction - target).abs() * weights).sum() / weights.sum().clamp_min(1.0)


def corrupt_mask(mask: torch.Tensor, probability: float) -> torch.Tensor:
    if probability <= 0:
        return mask
    keep = (torch.rand_like(mask) >= probability).to(mask.dtype)
    return mask * keep
