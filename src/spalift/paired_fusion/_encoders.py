"""Probabilistic modality-specific encoders and full-gene decoders."""

from __future__ import annotations

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a positive integer")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _mlp_blocks(widths: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for input_width, output_width in zip(widths[:-1], widths[1:], strict=True):
        layers.extend(
            (
                nn.Linear(input_width, output_width),
                nn.LayerNorm(output_width),
                nn.SiLU(),
            )
        )
    return nn.Sequential(*layers)


class ModalityVAE(nn.Module):
    """Encode one full-gene modality into a diagonal Gaussian posterior."""

    def __init__(
        self,
        n_genes: int,
        hidden_dims: tuple[int, ...],
        latent_dim: int,
    ) -> None:
        super().__init__()
        self.n_genes = _positive_integer(n_genes, "n_genes")
        self.latent_dim = _positive_integer(latent_dim, "latent_dim")
        if not isinstance(hidden_dims, tuple):
            raise TypeError("hidden_dims must be a non-empty tuple")
        if not hidden_dims:
            raise ValueError("hidden_dims must be a non-empty tuple")
        self.hidden_dims = tuple(
            _positive_integer(width, f"hidden_dims[{index}]")
            for index, width in enumerate(hidden_dims)
        )
        if any(width < 2 for width in self.hidden_dims):
            raise ValueError("every hidden dimension must be at least 2")

        self.encoder = _mlp_blocks((self.n_genes, *self.hidden_dims))
        final_width = self.hidden_dims[-1]
        self.mu_head = nn.Linear(final_width, self.latent_dim)
        self.logvar_head = nn.Linear(final_width, self.latent_dim)

        mirrored_dims = tuple(reversed(self.hidden_dims))
        self.decoder = _mlp_blocks((self.latent_dim, *mirrored_dims))
        decoder_width = mirrored_dims[-1]
        self.feature_head = nn.Linear(decoder_width, self.n_genes)
        self.library_head = nn.Linear(decoder_width, 1)

    def _validate_matrix(
        self, values: torch.Tensor, *, columns: int, name: str
    ) -> None:
        if not isinstance(values, torch.Tensor):
            raise TypeError(f"{name} must be a PyTorch tensor")
        if values.ndim != 2 or values.shape[1] != columns:
            raise ValueError(f"{name} must have shape (N, {columns})")
        if not torch.is_floating_point(values):
            raise TypeError(f"{name} must have a floating dtype")
        parameter = self.mu_head.weight
        if values.dtype != parameter.dtype or values.device != parameter.device:
            raise ValueError(f"{name} must match the module dtype and device")
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")

    def encode(
        self, features: torch.Tensor, *, deterministic: bool = False
    ) -> dict[str, torch.Tensor]:
        """Return posterior mean, bounded log variance, and one latent sample."""
        self._validate_matrix(features, columns=self.n_genes, name="features")
        hidden = self.encoder(features)
        mu = self.mu_head(hidden)
        logvar = self.logvar_head(hidden).clamp(min=-12.0, max=8.0)
        if deterministic:
            z = mu
        else:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        if not all(torch.isfinite(value).all() for value in (mu, logvar, z)):
            raise ValueError("encoder produced non-finite posterior values")
        return {"mu": mu, "logvar": logvar, "z": z}

    def decode(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode a latent batch into full-gene features and positive library sizes."""
        self._validate_matrix(latent, columns=self.latent_dim, name="latent")
        hidden = self.decoder(latent)
        reconstruction = F.softplus(self.feature_head(hidden))
        library = F.softplus(self.library_head(hidden)).squeeze(-1) + 1e-6
        if not torch.isfinite(reconstruction).all() or not torch.isfinite(library).all():
            raise ValueError("decoder produced non-finite outputs")
        return reconstruction, library

    def forward(
        self, features: torch.Tensor, *, deterministic: bool = False
    ) -> dict[str, torch.Tensor]:
        """Encode and decode a modality batch without severing autograd."""
        encoded = self.encode(features, deterministic=deterministic)
        reconstruction, library = self.decode(encoded["z"])
        return {
            **encoded,
            "reconstruction": reconstruction,
            "library": library,
        }
