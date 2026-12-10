"""Shared reconstruction and contrastive objectives."""

from __future__ import annotations
import math
from numbers import Real
import torch
from torch.nn import functional as F


def _matrix(value: object, name: str, *, nonempty: bool = True) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a PyTorch tensor")
    if not torch.is_floating_point(value):
        raise TypeError(f"{name} must have a floating dtype")
    if value.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    if nonempty and (value.shape[0] == 0 or value.shape[1] == 0):
        raise ValueError(f"{name} must have non-empty dimensions")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


def _matching(first: torch.Tensor, second: torch.Tensor, names: str) -> None:
    if first.dtype != second.dtype:
        raise ValueError(f"{names} must have matching dtype")
    if first.device != second.device:
        raise ValueError(f"{names} must be on the same device")


def _same_shape(first: torch.Tensor, second: torch.Tensor, names: str) -> None:
    _matching(first, second, names)
    if first.shape != second.shape:
        raise ValueError(f"{names} must have matching shape")


def _temperature(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("temperature must be a positive finite real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("temperature must be a positive finite real number")
    return result


def _working(value: torch.Tensor) -> torch.Tensor:
    """Use float64 so finite float16/32 products and reductions remain representable."""
    return value.to(torch.float64)


def _checked_scalar(value: torch.Tensor, reference: torch.Tensor, name: str) -> torch.Tensor:
    if value.shape != () or not torch.isfinite(value):
        raise ValueError(f"{name} produced a non-finite mathematical result")
    limit = torch.finfo(reference.dtype).max
    if torch.abs(value).detach().item() > limit:
        raise ValueError(
            f"{name} mathematical result cannot be represented in {reference.dtype}"
        )
    result = value.to(reference.dtype)
    if not torch.isfinite(result):
        raise ValueError(f"{name} result cannot be represented in {reference.dtype}")
    return result


def _stable_normalize(values: torch.Tensor) -> torch.Tensor:
    working = _working(values)
    scale = working.abs().amax(dim=1, keepdim=True)
    positive = scale > 0
    safe_scale = torch.where(positive, scale, torch.ones_like(scale))
    scaled = working / safe_scale
    norm = torch.linalg.vector_norm(scaled, dim=1, keepdim=True)
    safe_norm = torch.where(norm > 0, norm, torch.ones_like(norm))
    return torch.where(norm > 0, scaled / safe_norm, torch.zeros_like(scaled))


def masked_reconstruction(
    prediction: torch.Tensor,
    target: torch.Tensor,
    feature_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean squared reconstruction error over selected full-gene features."""
    prediction = _matrix(prediction, "prediction")
    target = _matrix(target, "target")
    _same_shape(prediction, target, "prediction and target")
    if feature_mask is not None:
        if not isinstance(feature_mask, torch.Tensor):
            raise TypeError("feature_mask must be a PyTorch tensor")
        if feature_mask.dtype != torch.bool:
            raise TypeError("feature_mask must have boolean dtype")
        if feature_mask.shape != (prediction.shape[1],):
            raise ValueError(
                f"feature_mask must have shape ({prediction.shape[1]},)"
            )
        if feature_mask.device != prediction.device:
            raise ValueError("feature_mask must be on the prediction device")
        if not torch.any(feature_mask):
            raise ValueError("feature_mask must select at least one feature")
        prediction = prediction[:, feature_mask]
        target = target[:, feature_mask]
    result = (_working(prediction) - _working(target)).square().mean()
    return _checked_scalar(result, prediction, "masked reconstruction")


def symmetric_info_nce(
    left: torch.Tensor, right: torch.Tensor, temperature: float = 0.5
) -> torch.Tensor:
    """Bidirectional paired InfoNCE for equal-sized batches."""
    left = _matrix(left, "left")
    right = _matrix(right, "right")
    _same_shape(left, right, "left and right")
    scale = _temperature(temperature)
    logits = _stable_normalize(left) @ _stable_normalize(right).T / scale
    labels = torch.arange(left.shape[0], device=left.device)
    result = 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    )
    return _checked_scalar(result, left, "symmetric InfoNCE")
