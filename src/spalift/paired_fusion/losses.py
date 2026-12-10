"""Objectives on the actual v2 posterior means, fused and spatial representations.

Reconstruction masks describe full-gene *columns*, while ``observed_mask``
describes encoder input rows. A hidden modality is still a joint decoder target.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import TYPE_CHECKING, Mapping

import torch

from ._losses import masked_reconstruction, symmetric_info_nce

if TYPE_CHECKING:
    from .config import V2Config
    from .model import PairedFusionV2, V2Output


def _real(value: object, name: str, *, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite nonnegative real number")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside its finite allowed range")
    return value


def _tensor(value: object, name: str, ndim: int) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or not torch.is_floating_point(value):
        raise TypeError(f"{name} must be a floating PyTorch tensor")
    if value.ndim != ndim or any(size == 0 for size in value.shape):
        raise ValueError(f"{name} must have {ndim} nonempty dimensions")
    return value


def _match(first: torch.Tensor, second: torch.Tensor, names: str) -> None:
    if first.shape != second.shape or first.dtype != second.dtype or first.device != second.device:
        raise ValueError(f"{names} must have matching shapes, dtype and device")


def _finite(value: torch.Tensor, name: str) -> None:
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def _scalar(value: torch.Tensor, reference: torch.Tensor, name: str) -> torch.Tensor:
    _finite(value, name)
    result = value.to(reference.dtype)
    _finite(result, name)
    return result


def _bool_mask(value: object, shape: tuple[int, ...], reference: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.bool:
        raise TypeError(f"{name} must be a boolean PyTorch tensor")
    if value.shape != shape or value.device != reference.device:
        raise ValueError(f"{name} must have shape {shape} and match the input device")
    return value


def balanced_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    available_mask: torch.Tensor,
    hvg_mask: torch.Tensor,
    hvg_weight: float = 0.5,
) -> torch.Tensor:
    """Mix separate effective-element means over available and available-HVG genes.

    Values outside availability are not inspected or used, including nonfinite
    placeholders. Both effective feature sets must be nonempty even when a mix
    weight is zero, so malformed preprocessing cannot silently pass an ablation.
    """
    pred = _tensor(pred, "prediction", 2)
    target = _tensor(target, "target", 2)
    _match(pred, target, "prediction and target")
    weight = _real(hvg_weight, "hvg_weight", maximum=1.0)
    shape = (pred.shape[1],)
    available = _bool_mask(available_mask, shape, pred, "available_mask")
    hvg = _bool_mask(hvg_mask, shape, pred, "hvg_mask") & available
    if not available.any() or not hvg.any():
        raise ValueError("available_mask and effective HVG mask must each select at least one gene")
    all_mse = masked_reconstruction(pred[:, available], target[:, available])
    hvg_mse = masked_reconstruction(pred[:, hvg], target[:, hvg])
    return (1.0 - weight) * all_mse + weight * hvg_mse


def kl_dimension_mean(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Diagonal-normal KL averaged over spots and latent dimensions (not summed)."""
    mu = _tensor(mu, "mu", 2)
    logvar = _tensor(logvar, "logvar", 2)
    _match(mu, logvar, "mu and logvar")
    _finite(mu, "mu")
    _finite(logvar, "logvar")
    # Float64 intermediates preserve finite float32 products/reductions.
    working_mu, working_logvar = mu.double(), logvar.double()
    result = 0.5 * (working_mu.square() + working_logvar.exp() - 1.0 - working_logvar).mean()
    return _scalar(result, mu, "KL divergence")


def kl_weight(step: int, warmup_steps: int, maximum: float = 1.0) -> float:
    """Linear optimizer-update warmup, with the specified zero-based step convention."""
    for name, value in (("step", step), ("warmup_steps", warmup_steps)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be a nonnegative integer")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")
    maximum = _real(maximum, "maximum")
    return maximum * min(1.0, step / max(1, warmup_steps))


def _validate_output(output: V2Output) -> None:
    mu = _tensor(output.mu, "output.mu", 3)
    if mu.shape[1] != 2:
        raise ValueError("output.mu must have shape (N, 2, D)")
    for name in ("logvar", "sample"):
        value = _tensor(getattr(output, name), f"output.{name}", 3)
        _match(mu, value, f"output.mu and output.{name}")
    for name in ("fused", "context"):
        value = _tensor(getattr(output, name), f"output.{name}", 2)
        _match(mu[:, 0], value, f"output.mu[:, 0] and output.{name}")
        _finite(value, f"output.{name}")
    observed = _bool_mask(output.observed_mask, mu.shape[:2], mu, "observed_mask")
    if not observed.any(dim=1).all():
        raise ValueError("each output row must have at least one observed modality")


def paired_alignment(output: V2Output, temperature: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Paired mean/mean and fused/mean symmetric InfoNCE on paired rows only."""
    _validate_output(output)
    temperature = _real(temperature, "temperature")
    if temperature == 0:
        raise ValueError("temperature must be positive")
    paired = output.observed_mask.all(dim=1)
    if int(paired.sum()) < 2:
        # Empty views keep both real latent paths differentiable without reading
        # masked placeholders, and give zero rather than NaN for singleton NCE.
        zero = output.mu[:0].sum() + output.fused[:0].sum()
        return zero, zero
    rna, atac = output.mu[paired, 0], output.mu[paired, 1]
    fused = output.fused[paired]
    pair = symmetric_info_nce(rna, atac, temperature)
    fusion = 0.5 * (
        symmetric_info_nce(fused, rna, temperature)
        + symmetric_info_nce(fused, atac, temperature)
    )
    return pair, fusion


def compute_objective(
    model: PairedFusionV2,
    output: V2Output,
    targets: Mapping[str, torch.Tensor],
    masks: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    config: V2Config,
    step: int,
    warmup_steps: int,
) -> dict[str, torch.Tensor]:
    """Compute center-row losses; each represented modality contributes equal weight.

    Self reconstruction and KL only use observed rows; if an entire modality is
    absent it does not dilute their mean. Joint reconstruction uses all center
    rows and both targets, including hidden targets. ``weighted_kl`` includes
    warmup beta; the other entries are raw component values. The explicit
    ``kl_reduction='sum'`` control restores the historical latent-dimension sum;
    the default ``'mean'`` retains dimension-averaged KL.
    """
    _validate_output(output)
    if set(targets) != {"rna", "atac"} or set(masks) != {"rna", "atac"}:
        raise ValueError("targets and masks must contain exactly rna and atac")
    weights = {
        name: _real(getattr(config, name + "_weight"), name + "_weight")
        for name in ("self_reconstruction", "joint_reconstruction", "pair_contrastive", "fusion_contrastive")
    }
    hvg_weight = _real(config.hvg_reconstruction_weight, "hvg_reconstruction_weight", maximum=1.0)
    if config.kl_reduction not in ("mean", "sum"):
        raise ValueError("kl_reduction must be 'mean' or the explicit 'sum' control")
    beta = kl_weight(step, warmup_steps, config.kl_mean_beta_max)
    self_terms, joint_terms, kl_terms = [], [], []
    for index, modality in enumerate(("rna", "atac")):
        target = _tensor(targets[modality], f"{modality} target", 2)
        if target.shape[0] != output.mu.shape[0]:
            raise ValueError("targets must contain the same center rows as output")
        if not isinstance(masks[modality], (tuple, list)) or len(masks[modality]) != 2:
            raise ValueError("each modality mask must be (available, hvg)")
        available, hvg = masks[modality]
        joint_terms.append(balanced_mse(model.decode(modality, output.context), target, available, hvg, hvg_weight))
        observed = output.observed_mask[:, index]
        if observed.any():
            self_terms.append(balanced_mse(model.decode(modality, output.sample[observed, index]), target[observed], available, hvg, hvg_weight))
            kl_terms.append(kl_dimension_mean(output.mu[observed, index], output.logvar[observed, index]))
    pair, fusion = paired_alignment(output, config.contrastive_temperature)
    result = {
        "self_reconstruction": torch.stack(self_terms).mean(),
        "joint_reconstruction": torch.stack(joint_terms).mean(),
        "kl": torch.stack(kl_terms).mean(),
        "pair_contrastive": pair,
        "fusion_contrastive": fusion,
    }
    if config.kl_reduction == "sum":
        result["kl"] = result["kl"] * output.mu.shape[-1]
    result["weighted_kl"] = beta * result["kl"]
    result["total"] = result["weighted_kl"] + sum(weights[name] * result[name] for name in weights)
    _finite(result["total"], "total objective")
    return result
