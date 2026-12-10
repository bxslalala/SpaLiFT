"""Posterior-mean fusion with a bounded, optional molecular spatial residual."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import TYPE_CHECKING

import torch
from torch import nn

from ._encoders import ModalityVAE
from ._fusion import MaskedGatedFusion

if TYPE_CHECKING:
    from .config import V2Config


@dataclass
class V2Output:
    mu: torch.Tensor
    logvar: torch.Tensor
    sample: torch.Tensor
    fused: torch.Tensor
    context: torch.Tensor
    gate_weights: torch.Tensor
    observed_mask: torch.Tensor


def select_output(output: V2Output, indices) -> V2Output:
    """Select loss-center rows without detaching the upstream computation."""
    indices = torch.as_tensor(indices, dtype=torch.long, device=output.fused.device)
    if indices.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    return V2Output(**{field.name: getattr(output, field.name).index_select(0, indices)
                       for field in fields(output)})


class _MolecularGraphResidual(nn.Module):
    """Two message-passing stages; all normalization stays inside this branch."""

    def __init__(self, latent_dim: int, dropout: float):
        super().__init__()
        self.input_norm = nn.LayerNorm(latent_dim)
        self.input_linear = nn.Linear(latent_dim, latent_dim)
        self.hidden_linear = nn.Linear(latent_dim, latent_dim)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, fused: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        hidden = self.input_linear(self.input_norm(fused))
        hidden = torch.sparse.mm(graph, hidden)
        hidden = self.dropout(self.activation(self.hidden_linear(hidden)))
        return torch.sparse.mm(graph, hidden)


class PairedFusionV2(nn.Module):
    """Keep sampling for self reconstruction and fuse observed posterior means."""

    modalities = ("rna", "atac")

    def __init__(self, n_genes: int, config: V2Config):
        super().__init__()
        if config.explicit_coordinates:
            raise ValueError("explicit coordinates are unsupported in the initial v2 model")
        if not 0 <= config.spatial_alpha_init <= config.spatial_alpha_max <= .3:
            raise ValueError("spatial alpha requires 0 <= init <= max <= 0.3")
        if not 0 <= config.spatial_dropout < 1:
            raise ValueError("spatial_dropout must be in [0, 1)")
        self.rna_vae = ModalityVAE(n_genes, config.hidden_dims, config.latent_dim)
        self.atac_vae = ModalityVAE(n_genes, config.hidden_dims, config.latent_dim)
        self.n_genes = self.rna_vae.n_genes
        self.latent_dim = self.rna_vae.latent_dim
        self.fusion = MaskedGatedFusion(self.latent_dim, modalities=2)
        self.spatial_encoder = _MolecularGraphResidual(self.latent_dim, config.spatial_dropout)
        self.spatial_enabled = config.spatial_enabled
        self.alpha_max = float(config.spatial_alpha_max)
        fraction = config.spatial_alpha_init / self.alpha_max if self.alpha_max else 0.
        # Sigmoid reaches endpoints only at infinity, which is unsafe in optimizers.
        # Explicit endpoint experiments keep a finite fixed value; interior alpha learns.
        self._alpha_is_fixed = fraction in (0., 1.)
        self.register_buffer("_fixed_alpha", torch.tensor(float(config.spatial_alpha_init)))
        logit = 0. if self._alpha_is_fixed else math.log(fraction / (1 - fraction))
        self.alpha_logit = nn.Parameter(torch.tensor(logit), requires_grad=not self._alpha_is_fixed)

    @property
    def alpha(self) -> torch.Tensor:
        if self._alpha_is_fixed:
            return self._fixed_alpha
        return self.alpha_max * self.alpha_logit.sigmoid()

    def _validate_encode(self, features, quality, mask):
        if not isinstance(features, torch.Tensor) or not torch.is_floating_point(features):
            raise TypeError("features must be a floating tensor")
        if features.ndim != 3 or features.shape[1:] != (2, self.n_genes):
            raise ValueError(f"features must have shape (N, 2, {self.n_genes})")
        if not isinstance(quality, torch.Tensor) or not torch.is_floating_point(quality):
            raise TypeError("quality must be a floating tensor")
        if quality.shape != (*features.shape[:2], 1):
            raise ValueError("quality must have shape (N, 2, 1)")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError("observed mask must be a bool tensor")
        if mask.shape != features.shape[:2]:
            raise ValueError("observed mask must have shape (N, 2)")
        parameter = self.rna_vae.mu_head.weight
        if features.dtype != parameter.dtype or features.device != parameter.device:
            raise ValueError("features must match model dtype and device")
        if quality.dtype != features.dtype or quality.device != features.device or mask.device != features.device:
            raise ValueError("quality and mask must match features dtype/device")
        if (~mask.any(dim=1)).any():
            raise ValueError("every row must have at least one observed modality")
        if not torch.isfinite(features[mask]).all() or not torch.isfinite(quality[mask]).all():
            raise ValueError("observed features and quality must be finite")

    def encode(self, features, quality, mask, deterministic=False) -> V2Output:
        """Never encode unavailable entries, including their arbitrary NaN placeholders."""
        self._validate_encode(features, quality, mask)
        if not isinstance(deterministic, bool):
            raise TypeError("deterministic must be bool")
        posteriors = {name: [] for name in ("mu", "logvar", "z")}
        clean_quality = []
        for column, vae in enumerate((self.rna_vae, self.atac_vae)):
            observed = mask[:, column]
            rows = observed.nonzero(as_tuple=False).flatten()
            posterior = vae.encode(features[:, column][observed], deterministic=deterministic)
            for name in posteriors:
                posteriors[name].append(features.new_zeros((len(features), self.latent_dim)).index_copy(
                    0, rows, posterior[name]))
            clean_quality.append(quality.new_zeros((len(features), 1)).index_copy(
                0, rows, quality[:, column][observed]))
        mu, logvar, sample = (torch.stack(posteriors[name], dim=1) for name in ("mu", "logvar", "z"))
        fused, weights = self.fusion(mu, logvar, torch.stack(clean_quality, dim=1), mask)
        return V2Output(mu, logvar, sample, fused, fused, weights, mask)

    def spatial(self, fused, graph, enabled=True) -> torch.Tensor:
        """Return fused plus a per-row residual of norm at most alpha * ||fused||."""
        if not enabled or not self.spatial_enabled:
            return fused
        if self._alpha_is_fixed and self._fixed_alpha.item() == 0.:
            return fused
        if fused.ndim != 2 or fused.shape[1] != self.latent_dim:
            raise ValueError(f"fused must have shape (N, {self.latent_dim})")
        if not torch.isfinite(fused).all():
            raise ValueError("fused must be finite")
        if not isinstance(graph, torch.Tensor) or graph.layout != torch.sparse_coo:
            raise TypeError("graph must be a sparse COO tensor")
        if graph.shape != (len(fused), len(fused)) or not graph.is_coalesced():
            raise ValueError("graph must be coalesced and have shape (N, N)")
        if graph.device != fused.device or graph.dtype != fused.dtype:
            raise ValueError("graph must match fused dtype and device")
        if not torch.isfinite(graph.values()).all() or not (graph.values() > 0).all():
            raise ValueError("graph weights must be finite and positive")
        raw = self.spatial_encoder(fused, graph)
        limit = fused.norm(dim=-1, keepdim=True).detach()
        scale = torch.minimum(torch.ones_like(limit), limit / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        context = fused + self.alpha * raw * scale
        if not torch.isfinite(context).all():
            raise ValueError("spatial residual produced non-finite outputs")
        return context

    def decode(self, modality: str, latent: torch.Tensor) -> torch.Tensor:
        """Decode the complete shared gene axis; target masking belongs to the loss."""
        if modality not in self.modalities:
            raise ValueError("modality must be 'rna' or 'atac'")
        return getattr(self, f"{modality}_vae").decode(latent)[0]
