"""Masked multimodal fusion."""

from __future__ import annotations
from numbers import Integral
import torch
from torch import nn


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _floating_tensor(value: object, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a PyTorch tensor")
    if not torch.is_floating_point(value):
        raise TypeError(f"{name} must have a floating dtype")
    return value


class MaskedGatedFusion(nn.Module):
    """Fuse observed modality latents with learned normalized gate weights."""

    def __init__(self, latent_dim: int, modalities: int = 2) -> None:
        super().__init__()
        self.latent_dim = _positive_integer(latent_dim, "latent_dim")
        self.modalities = _positive_integer(modalities, "modalities")
        self.gate = nn.Sequential(
            nn.Linear(2 * self.latent_dim + 1, self.latent_dim),
            nn.SiLU(),
            nn.Linear(self.latent_dim, 1),
        )

    def forward(
        self,
        latents: torch.Tensor,
        logvars: torch.Tensor,
        quality: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latents = _floating_tensor(latents, "latents")
        logvars = _floating_tensor(logvars, "logvars")
        quality = _floating_tensor(quality, "quality")
        expected_latent_tail = (self.modalities, self.latent_dim)
        if latents.ndim != 3 or tuple(latents.shape[1:]) != expected_latent_tail:
            raise ValueError(
                f"latents must have shape (N, {self.modalities}, {self.latent_dim})"
            )
        if logvars.shape != latents.shape:
            raise ValueError("logvars must have the same shape as latents")
        if quality.shape != (latents.shape[0], self.modalities, 1):
            raise ValueError(f"quality must have shape (N, {self.modalities}, 1)")
        if not isinstance(mask, torch.Tensor):
            raise TypeError("mask must be a PyTorch tensor")
        if mask.dtype != torch.bool:
            raise TypeError("mask must have boolean dtype")
        if mask.shape != latents.shape[:2]:
            raise ValueError(f"mask must have shape (N, {self.modalities})")

        tensors = (logvars, quality)
        if any(value.dtype != latents.dtype for value in tensors):
            raise ValueError("latents, logvars, and quality must have matching dtypes")
        if any(value.device != latents.device for value in (*tensors, mask)):
            raise ValueError("all fusion inputs must be on the same device")
        parameter = self.gate[0].weight
        if latents.dtype != parameter.dtype or latents.device != parameter.device:
            raise ValueError("fusion inputs must match the module dtype and device")
        if not all(torch.isfinite(value).all() for value in (latents, logvars, quality)):
            raise ValueError("fusion inputs must contain only finite values")
        if mask.shape[0] and torch.any(~mask.any(dim=1)):
            raise ValueError("every row must contain at least one observed modality")

        gate_inputs = torch.cat((latents, logvars, quality), dim=-1)
        observed_logits = self.gate(gate_inputs[mask]).squeeze(-1)
        masked_logits = torch.masked_scatter(
            torch.full(
                mask.shape,
                -torch.inf,
                dtype=latents.dtype,
                device=latents.device,
            ),
            mask,
            observed_logits,
        )
        if not torch.isfinite(masked_logits[mask]).all():
            raise ValueError("fusion gate produced non-finite logits")
        weights = torch.softmax(masked_logits, dim=1)
        observed_latents = latents.masked_fill(~mask.unsqueeze(-1), 0.0)
        fused = torch.sum(weights.unsqueeze(-1) * observed_latents, dim=1)
        if not torch.isfinite(weights).all() or not torch.isfinite(fused).all():
            raise ValueError("fusion produced non-finite outputs")
        return fused, weights
