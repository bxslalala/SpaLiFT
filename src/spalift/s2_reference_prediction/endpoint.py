"""Paired endpoint supervision and source-only prediction for the S2 workflow."""

import math

import torch
import numpy as np


MODALITY_IDS = {"atac": 0, "rna": 1}


def _modality_id(value):
    return MODALITY_IDS[value] if isinstance(value, str) else value


def _feature_mask(available, width, device):
    mask = torch.as_tensor(available, device=device)
    if mask.dtype != torch.bool or mask.shape != (width,) or not mask.any():
        raise ValueError("availability must be a nonempty boolean feature mask")
    return mask


def _hvg_mask(available, hvg_indices):
    indices = torch.as_tensor(hvg_indices, dtype=torch.long, device=available.device)
    if indices.ndim != 1 or not len(indices) or torch.any(indices < 0) or torch.any(indices >= len(available)):
        raise ValueError("HVG indices must select existing features")
    hvg = torch.zeros_like(available)
    hvg[indices] = True
    hvg &= available
    if not hvg.any():
        raise ValueError("at least one available HVG is required")
    return hvg


def prediction_loss(prediction, target, target_available, hvg_indices, correlation_weight=.1):
    """Average the full and HVG MSEs and penalize poor gene-wise correlation."""
    if prediction.ndim != 2 or target.shape != prediction.shape or not len(prediction):
        raise ValueError("prediction and target must have equal nonempty matrix shapes")
    available = _feature_mask(target_available, prediction.shape[1], prediction.device)
    hvg = _hvg_mask(available, hvg_indices)
    selected_prediction, selected_target = prediction[:, available], target[:, available]
    if not torch.isfinite(selected_prediction).all() or not torch.isfinite(selected_target).all():
        raise ValueError("available loss values must be finite")
    full_mse = (selected_prediction - selected_target).square().mean()
    p, y = prediction[:, hvg], target[:, hvg]
    hvg_mse = (p - y).square().mean()
    centered_p, centered_y = p - p.mean(0), y - y.mean(0)
    target_ss = centered_y.square().sum(0)
    valid = target_ss > 1e-12
    correlation_penalty = selected_prediction.sum() * 0.
    if correlation_weight and valid.any():
        denominator = torch.sqrt(centered_p[:, valid].square().sum(0).clamp_min(1e-12)
                                 * target_ss[valid])
        correlations = (centered_p[:, valid] * centered_y[:, valid]).sum(0) / denominator
        correlation_penalty = (1. - correlations.clamp(-1., 1.)).mean()
    return .5 * full_mse + .5 * hvg_mse + correlation_weight * correlation_penalty


def input_dropout_mask(available, hvg_indices, rows, probability, generator=None):
    """Hide selected source values while retaining at least one available HVG per row."""
    available = torch.as_tensor(available)
    if available.ndim != 1 or available.dtype != torch.bool or not available.any():
        raise ValueError("available must be a nonempty boolean feature mask")
    if type(rows) != int or rows < 1 or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("rows and dropout probability are invalid")
    choices = torch.where(_hvg_mask(available, hvg_indices))[0]
    mask = available.expand(rows, -1).clone()
    if probability == 0:
        return mask
    retained = torch.rand((rows, len(choices)), device=available.device, generator=generator) >= probability
    empty = ~retained.any(dim=1)
    if empty.any():
        empty_rows = torch.where(empty)[0]
        fallback = torch.randint(len(choices), (len(empty_rows),), device=available.device, generator=generator)
        retained[empty_rows, fallback] = True
    mask[:, choices] = retained
    return mask


@torch.no_grad()
def predict(model, standardized_source, source_modality, target_modality, source_available,
            device, batch_size=64):
    """Decode standardized target profiles using only observed source values."""
    if type(batch_size) != int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    source = np.asarray(standardized_source, dtype=np.float32)
    if source.ndim != 2 or source.shape[1] != model.n_features:
        raise ValueError("source feature shape does not match model")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if next(model.parameters()).device != device:
        raise ValueError("model and inference device disagree")
    available = _feature_mask(source_available, model.n_features, device)
    source_id, target_id = _modality_id(source_modality), _modality_id(target_modality)
    output = np.empty_like(source)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(source), batch_size):
            block = torch.as_tensor(source[start:start + batch_size], device=device)
            mask = available[None, :].expand_as(block)
            value = model.decode(model.encode(block, source_id, mask), target_id)
            if not torch.isfinite(value).all():
                raise ValueError("prediction contains nonfinite values")
            output[start:start + len(block)] = value.cpu().numpy()
    finally:
        model.train(was_training)
    return output
