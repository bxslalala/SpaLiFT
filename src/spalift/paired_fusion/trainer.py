"""Label-free stage selection followed by a fresh, full-slice v2 refit.

Checkpoints are complete stage artifacts for strict inspection/loading. This
entry point deliberately does not claim to resume interrupted minibatch runs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
import hashlib
import json
import math
import random
import time

import numpy as np
import torch

from .config import V2Config
from .data import feature_masks, file_hash, load_pair, make_spatial_split, prepare_pair
from .graphs import build_graph, estimate_distance_cutoff, two_hop_batch
from .losses import compute_objective
from .model import PairedFusionV2, V2Output, select_output
from ._determinism import prepare_environment_for_device, configure as configure_determinism
from ._preprocess import ModalityPreprocessor


MODALITIES = ("rna", "atac")
CHECKPOINT_FORMAT = "s1_fusion_v2_stage_1"


def center_batches(count, batch_size, rng):
    """Visit each training center exactly once, preserving the final short batch."""
    if count < 1 or batch_size < 1:
        raise ValueError("count and batch_size must be positive")
    order = rng.permutation(count)
    for start in range(0, count, batch_size):
        yield order[start:start + batch_size]


def observation_mask(count, enabled, rng, probability=0.1):
    """Independent node masks: paired, RNA-only, or ATAC-only; never neither."""
    if not 0 <= probability <= 0.5:
        raise ValueError("modality dropout probability must lie in [0, .5]")
    mask = np.ones((count, 2), dtype=bool)
    if enabled:
        draws = rng.random(count)
        mask[draws < probability, 1] = False
        mask[(draws >= probability) & (draws < 2 * probability), 0] = False
    return mask


def _encoder_batch(prepared, indices, device, mask=None):
    """Read only encoder inputs, never reconstruction targets; clear masked data."""
    indices = np.asarray(indices, dtype=np.int64)
    features = torch.stack([torch.as_tensor(prepared.features[m][indices], device=device)
                            for m in MODALITIES], dim=1)
    quality = torch.stack([torch.log1p(torch.as_tensor(prepared.libraries[m][indices], device=device))
                           for m in MODALITIES], dim=1).unsqueeze(-1)
    if mask is None:
        mask = np.ones((len(indices), 2), dtype=bool)
    observed = torch.as_tensor(mask, dtype=torch.bool, device=device)
    features = features.masked_fill(~observed.unsqueeze(-1), 0.0)
    quality = quality.masked_fill(~observed.unsqueeze(-1), 0.0)
    return features, quality, observed


def make_optimizer(model, config, phase):
    """Set an explicit fine-tuning parameter policy and include the spatial gate."""
    if phase not in ("molecular", "spatial"):
        raise ValueError("unsupported training phase")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    spatial_ids = {id(p) for p in model.spatial_encoder.parameters()} | {id(model.alpha_logit)}
    molecular = [p for p in model.parameters() if id(p) not in spatial_ids]
    spatial = list(model.spatial_encoder.parameters())
    # Model endpoints are exact fixed buffers; never override that policy.
    if model._alpha_is_fixed:
        model.alpha_logit.requires_grad_(False)
    if phase == "spatial" and config.freeze_encoders_during_spatial:
        for module in (model.rna_vae.encoder, model.atac_vae.encoder, model.fusion):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        for vae in (model.rna_vae, model.atac_vae):
            for head in (vae.mu_head, vae.logvar_head):
                for parameter in head.parameters():
                    parameter.requires_grad_(False)
    if phase == "molecular":
        groups = [{"params": [p for p in molecular if p.requires_grad],
                   "lr": config.molecular_learning_rate}]
    else:
        groups = [{"params": [p for p in molecular if p.requires_grad],
                   "lr": config.finetune_encoder_learning_rate},
                  {"params": spatial, "lr": config.spatial_learning_rate}]
        if model.alpha_logit.requires_grad:
            groups.append({"params": [model.alpha_logit], "lr": config.spatial_learning_rate,
                           "weight_decay": 0.0})
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def component_gradient_norms(model, losses):
    """Audit the real encoder/gate paths once at the start of each phase."""
    groups = {}
    for modality in MODALITIES:
        vae = getattr(model, modality + "_vae")
        groups[modality + "_encoder"] = [p for module in (vae.encoder, vae.mu_head, vae.logvar_head)
                                          for p in module.parameters() if p.requires_grad]
    groups["fusion"] = [p for p in model.fusion.parameters() if p.requires_grad]
    groups["spatial"] = [p for p in model.spatial_encoder.parameters() if p.requires_grad]
    if model.alpha_logit.requires_grad:
        groups["spatial"].append(model.alpha_logit)
    parameters = [p for group in groups.values() for p in group]
    result = {}
    for name in ("self_reconstruction", "joint_reconstruction", "kl", "weighted_kl",
                 "pair_contrastive", "fusion_contrastive"):
        gradients = (torch.autograd.grad(losses[name], parameters, retain_graph=True, allow_unused=True)
                     if losses[name].requires_grad else (None,) * len(parameters))
        offset = 0
        result[name] = {}
        for group_name, group in groups.items():
            values = gradients[offset:offset + len(group)]
            squared = sum(float(torch.linalg.vector_norm(g.detach())) ** 2 for g in values if g is not None)
            result[name][group_name] = math.sqrt(squared)
            offset += len(group)
    return result


def train_epoch(model, prepared, masks, training_indices, graph, optimizer, config,
                *, phase, epoch, global_epoch, step, warmup_steps, rng):
    """Re-encode each subgraph and optimize center losses once per center batch."""
    model.train()
    device = next(model.parameters()).device
    indices = np.asarray(training_indices, dtype=np.int64)
    spatial_enabled = phase == "spatial" and config.spatial_enabled
    totals = {}
    n_steps = 0
    started = time.monotonic()
    grad_norms = []
    component_gradients = None
    for centers in center_batches(len(indices), config.batch_size, rng):
        if spatial_enabled:
            nodes, subgraph, local_centers = two_hop_batch(graph, centers)
            subgraph = subgraph.to(device)
        else:
            nodes, local_centers, subgraph = centers, np.arange(len(centers)), None
        observed = observation_mask(
            len(nodes), global_epoch > config.modality_dropout_start_epoch, rng,
            config.modality_dropout_probability,
        )
        features, quality, observed_tensor = _encoder_batch(prepared, indices[nodes], device, observed)
        output = model.encode(features, quality, observed_tensor, deterministic=False)
        output = replace(output, context=model.spatial(output.fused, subgraph, enabled=spatial_enabled))
        center_output = select_output(output, local_centers)
        targets = {m: torch.as_tensor(prepared.targets[m][indices[centers]], device=device)
                   for m in MODALITIES}
        losses = compute_objective(model, center_output, targets, masks, config, step, warmup_steps)
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError("non-finite training objective")
        if epoch == 1 and n_steps == 0:
            component_gradients = component_gradient_norms(model, losses)
        optimizer.zero_grad(set_to_none=True)
        losses["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], config.gradient_clip,
            error_if_nonfinite=True,
        )
        optimizer.step()
        step += 1
        n_steps += 1
        grad_norms.append(float(grad_norm.detach()))
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * len(centers)
        for name in ("self_reconstruction", "joint_reconstruction", "pair_contrastive", "fusion_contrastive"):
            key = "weighted_" + name
            totals[key] = totals.get(key, 0.0) + float(losses[name].detach()) * getattr(config, name + "_weight") * len(centers)
    result = {key: value / len(indices) for key, value in totals.items()}
    result.update(phase=phase, epoch=epoch, global_epoch=global_epoch, step=step,
                  optimizer_steps=n_steps, n_centers=len(indices),
                  gradient_norm_mean=float(np.mean(grad_norms)),
                  alpha=float(model.alpha.detach()), elapsed_seconds=time.monotonic() - started)
    if component_gradients is not None:
        result["component_gradient_norms"] = component_gradients
    return result, step


@torch.no_grad()
def _encode_all(model, prepared, mask, batch_size=128):
    model.eval()
    device = next(model.parameters()).device
    outputs = []
    for start in range(0, len(mask), batch_size):
        rows = np.arange(start, min(start + batch_size, len(mask)))
        features, quality, observed = _encoder_batch(prepared, rows, device, mask[rows])
        outputs.append(model.encode(features, quality, observed, deterministic=True))
    return V2Output(**{field.name: torch.cat([getattr(o, field.name) for o in outputs])
                       for field in fields(V2Output)})


@torch.no_grad()
def validation_predictions(model, prepared, validation_indices, graph, *, target_modality,
                           spatial_enabled, batch_size=128):
    """Globally mask every validation target before any encoding or propagation.

    Training neighbors may retain measured modalities. Validation target arrays
    are read exclusively by validation_score, after predictions are produced.
    """
    if target_modality not in MODALITIES:
        raise ValueError("unsupported validation target modality")
    model.eval()
    validation_indices = np.asarray(validation_indices, dtype=np.int64)
    count = len(prepared.features["rna"])
    mask = np.ones((count, 2), dtype=bool)
    mask[validation_indices, MODALITIES.index(target_modality)] = False
    output = _encode_all(model, prepared, mask, batch_size)
    device = output.fused.device
    context = model.spatial(output.fused, graph.to(device), enabled=spatial_enabled)
    selected = context[torch.as_tensor(validation_indices, device=device)]
    predictions = []
    for start in range(0, len(selected), batch_size):
        predictions.append(model.decode(target_modality, selected[start:start + batch_size]).cpu().numpy())
    return {"embedding": selected.cpu().numpy(), "prediction": np.concatenate(predictions)}


def normalized_validation_error(prediction, target, training_mean, hvg_mask):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mean = np.asarray(training_mean, dtype=np.float64)
    hvg = np.asarray(hvg_mask)
    if prediction.shape != target.shape or hvg.dtype != np.bool_ or not hvg.any():
        raise ValueError("invalid validation prediction/target/HVG shape")
    denominator = np.square(target[:, hvg] - mean[hvg]).mean()
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("validation training-mean baseline MSE must be finite and positive")
    numerator = np.square(prediction[:, hvg] - target[:, hvg]).mean()
    if not np.isfinite(numerator):
        raise ValueError("non-finite validation prediction error")
    return {"ratio": float(numerator / denominator), "hvg_mse": float(numerator),
            "baseline_hvg_mse": float(denominator)}


def validation_score(model, prepared, training_indices, validation_indices, graph,
                     *, spatial_enabled, batch_size=128):
    metrics = {}
    for modality in MODALITIES:
        result = validation_predictions(model, prepared, validation_indices, graph,
                                        target_modality=modality, spatial_enabled=spatial_enabled,
                                        batch_size=batch_size)
        # This is the only read of held-out reconstruction targets in validation.
        target = prepared.targets[modality][validation_indices]
        mean = prepared.targets[modality][training_indices].mean(axis=0, dtype=np.float64)
        pre = prepared.preprocessors[modality]
        values = normalized_validation_error(result["prediction"], target, mean, pre.hvg_feature_mask())
        available = pre.feature_mask_
        values["all_mse"] = float(np.square(result["prediction"][:, available] - target[:, available]).mean())
        metrics[modality] = values
    metrics["score"] = 0.5 * (metrics["rna"]["ratio"] + metrics["atac"]["ratio"])
    return metrics


@dataclass
class CheckpointSelection:
    minimum_epoch: int
    patience: int
    best_score: float = math.inf
    best_epoch: int | None = None
    failures: int = 0

    def consider(self, epoch, score):
        if not math.isfinite(score):
            raise ValueError("checkpoint selection score must be finite")
        if epoch < self.minimum_epoch:
            return False, False
        if score < self.best_score:
            self.best_score, self.best_epoch, self.failures = float(score), int(epoch), 0
            return True, False
        self.failures += 1
        return False, self.failures >= self.patience


def _json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _config_signature(config):
    values = config.to_dict()
    values.pop("output_dir")
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def save_stage_checkpoint(path, model, optimizer, config, prepared, pair, *, train_indices,
                          validation_indices, hashes, phase, epoch, step, rng):
    state = {
        "format_version": CHECKPOINT_FORMAT, "model_version": config.model_version,
        "loss_version": config.loss_version, "resume_supported": False,
        "artifact_role": "complete stage checkpoint; no interrupted-minibatch resume API",
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "config": config.to_dict(), "config_signature": _config_signature(config),
        "preprocessors": {m: prepared.preprocessors[m].state_dict() for m in MODALITIES},
        "split": {"train_indices": np.asarray(train_indices), "validation_indices": np.asarray(validation_indices),
                  "train_obs_names": np.asarray(pair.obs_names)[train_indices],
                  "validation_obs_names": np.asarray(pair.obs_names)[validation_indices]},
        "obs_names": np.asarray(pair.obs_names), "var_names": np.asarray(pair.var_names),
        "hashes": hashes, "n_genes": pair.rna.shape[1], "n_spots": pair.rna.shape[0],
        "phase": phase, "epoch": epoch, "step": step,
        "rng": {"python": random.getstate(), "numpy_global": np.random.get_state(),
                "numpy_generator": rng.bit_generator.state, "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_stage_checkpoint(path, model, *, expected_hashes=None, expected_config=None):
    """Load a trusted local stage artifact; never use this pickle API on untrusted files.

    Metadata is returned, optimizer is not resumed. All state validation happens
    before any caller-owned model tensor is overwritten.
    """
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    if (state.get("format_version") != CHECKPOINT_FORMAT or
            state.get("model_version") != "s1_fusion_v2" or
            state.get("loss_version") != "s1_objective_v2"):
        raise ValueError("incompatible checkpoint version")
    if state.get("n_genes") != model.n_genes:
        raise ValueError("checkpoint gene shape does not match model")
    if expected_hashes is not None and state.get("hashes") != expected_hashes:
        raise ValueError("checkpoint input/code hash mismatch")
    if expected_config is not None and state.get("config_signature") != _config_signature(expected_config):
        raise ValueError("checkpoint configuration mismatch")
    saved_config = V2Config(**state["config"])
    if state.get("config_signature") != _config_signature(saved_config):
        raise ValueError("checkpoint configuration signature is inconsistent")
    saved_fixed_alpha = saved_config.spatial_alpha_init in (0.0, saved_config.spatial_alpha_max)
    if (saved_config.latent_dim != model.latent_dim or saved_config.spatial_alpha_max != model.alpha_max or
            saved_config.spatial_enabled != model.spatial_enabled or saved_fixed_alpha != model._alpha_is_fixed):
        raise ValueError("checkpoint model configuration mismatch")
    for modality in MODALITIES:
        restored = ModalityPreprocessor.from_state_dict(state["preprocessors"][modality])
        if restored.mean_.shape != (model.n_genes,):
            raise ValueError("checkpoint preprocessing gene shape mismatch")
    expected_state = model.state_dict()
    if set(state["model"]) != set(expected_state):
        raise ValueError("checkpoint model state keys do not match")
    for name, value in state["model"].items():
        if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
            raise ValueError(f"checkpoint model state must be finite tensors: {name}")
        expected = expected_state[name]
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"checkpoint model state shape/dtype mismatch: {name}")
    model.load_state_dict(state["model"], strict=True)
    return state


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return np.random.default_rng(seed)


def _run_hashes(config):
    directory = Path(__file__).parent
    sources = list(directory.glob("*.py"))
    return {"inputs": {"rna": file_hash(config.rna_path), "atac": file_hash(config.atac_path)},
            "code": {path.name: file_hash(path) for path in sorted(sources)}}


@torch.no_grad()
def save_embeddings(path, model, prepared, pair, graph, *, spatial_enabled, batch_size=128):
    output = _encode_all(model, prepared, np.ones((len(pair.obs_names), 2), dtype=bool), batch_size)
    context = model.spatial(output.fused, graph.to(output.fused.device), enabled=spatial_enabled)
    np.savez_compressed(path, fused=output.fused.cpu().numpy(), context=context.cpu().numpy(),
                        cluster=context.cpu().numpy(), mu=output.mu.cpu().numpy(),
                        logvar=output.logvar.cpu().numpy(), gate_weights=output.gate_weights.cpu().numpy(),
                        obs_names=np.asarray(pair.obs_names, dtype=str), spatial=pair.spatial)


def _append_history(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def _fit_stages(pair, prepared, config, output_dir, train, validation, hashes, device, durations=None):
    """Select with held-out spots or refit exact previously selected durations."""
    rng = _seed_everything(config.seed)
    model = PairedFusionV2(pair.rna.shape[1], config).to(device)
    masks = feature_masks(pair, prepared, device)
    distance_cutoff = estimate_distance_cutoff(pair.spatial[train], config.spatial_distance_factor)
    graph = build_graph(pair.spatial[train], config.spatial_neighbors, config.spatial_distance_factor,
                        distance_cutoff=distance_cutoff)
    validation_graph = build_graph(pair.spatial, config.spatial_neighbors, config.spatial_distance_factor,
                                   distance_cutoff=distance_cutoff)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.jsonl"
    if history_path.exists():
        raise FileExistsError(f"refusing to overwrite training history: {history_path}")
    batches_per_epoch = math.ceil(len(train) / config.batch_size)
    warmup_steps = config.kl_warmup_epochs * batches_per_epoch
    step = 0
    global_epoch = 0
    selected = {}
    for phase in ("molecular", "spatial"):
        budget = (config.molecular_epochs if phase == "molecular" else config.spatial_epochs)
        if durations is not None:
            budget = int(durations[phase])
        if phase == "spatial" and budget == 0:
            selected[phase] = 0
            continue
        optimizer = make_optimizer(model, config, phase)
        minimum = max(1, config.kl_warmup_epochs) if phase == "molecular" else 1
        selection = CheckpointSelection(minimum, config.validation_patience)
        checkpoint = output_dir / f"{phase}_{'best' if durations is None else 'final'}.pt"
        for epoch in range(1, budget + 1):
            global_epoch += 1
            record, step = train_epoch(
                model, prepared, masks, train, graph, optimizer, config,
                phase=phase, epoch=epoch, global_epoch=global_epoch, step=step,
                warmup_steps=warmup_steps, rng=rng,
            )
            record["graph_distance_cutoff"] = distance_cutoff
            should_stop = False
            if durations is None and (epoch % config.validation_interval == 0 or epoch == budget):
                metrics = validation_score(model, prepared, train, validation, validation_graph,
                                           spatial_enabled=phase == "spatial" and config.spatial_enabled,
                                           batch_size=config.batch_size)
                record["validation"] = metrics
                improved, should_stop = selection.consider(epoch, metrics["score"])
                record["checkpoint_selected"] = improved
                if improved:
                    save_stage_checkpoint(checkpoint, model, optimizer, config, prepared, pair,
                                          train_indices=train, validation_indices=validation, hashes=hashes,
                                          phase=phase, epoch=epoch, step=step, rng=rng)
            _append_history(history_path, record)
            if should_stop:
                break
        if durations is None:
            if selection.best_epoch is None:
                raise ValueError("molecular budget ended before an eligible post-warmup checkpoint")
            selected[phase] = selection.best_epoch
            state = load_stage_checkpoint(checkpoint, model, expected_hashes=hashes, expected_config=config)
            # Follow the selected stage duration, not the discarded later epochs.
            step = int(state["step"])
            global_epoch = sum(selected.values())
            torch.set_rng_state(state["rng"]["torch_cpu"])
            if state["rng"]["torch_cuda"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["rng"]["torch_cuda"])
            rng.bit_generator.state = state["rng"]["numpy_generator"]
            random.setstate(state["rng"]["python"])
            np.random.set_state(state["rng"]["numpy_global"])
        else:
            selected[phase] = budget
            save_stage_checkpoint(checkpoint, model, optimizer, config, prepared, pair,
                                  train_indices=train, validation_indices=validation, hashes=hashes,
                                  phase=phase, epoch=budget, step=step, rng=rng)
    return model, selected, step, validation_graph


def run_pipeline(config: V2Config, device="cpu", mode="full"):
    """Execute select -> fresh refit; annotation columns never enter this API."""
    if mode not in ("full", "select", "refit"):
        raise ValueError("mode must be full, select, or refit")
    device = torch.device(device)
    prepare_environment_for_device(str(device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if config.molecular_epochs < max(1, config.kl_warmup_epochs):
        raise ValueError("molecular_epochs must reach the KL warmup boundary")
    torch.set_num_threads(config.threads)
    determinism = configure_determinism(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes = _run_hashes(config)
    pair = load_pair(config.rna_path, config.atac_path)
    train, validation = make_spatial_split(pair.spatial)
    selected_path = output_dir / "selected_durations.json"
    if mode in ("full", "select"):
        if selected_path.exists():
            raise FileExistsError(f"selection already exists: {selected_path}")
        prepared = prepare_pair(pair, train, config)
        model, durations, step, graph = _fit_stages(
            pair, prepared, config, output_dir / "selection", train, validation, hashes, device,
        )
        selection = {"model_version": config.model_version, "loss_version": config.loss_version,
                     "durations": durations, "config_signature": _config_signature(config), "hashes": hashes,
                     "train_obs_names": pair.obs_names[train].tolist(),
                     "validation_obs_names": pair.obs_names[validation].tolist(),
                     "selection_step": step, "selection_uses_labels": False}
        _json_write(selected_path, selection)
        del prepared, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        selection = json.loads(selected_path.read_text(encoding="utf-8"))
        if selection.get("config_signature") != _config_signature(config) or selection.get("hashes") != hashes:
            raise ValueError("selected duration configuration/input/code hash mismatch")
        durations = selection["durations"]
    metadata = {"model_version": config.model_version, "loss_version": config.loss_version,
                "mode": mode, "data_role": "development", "config": config.to_dict(), "hashes": hashes,
                "n_spots": len(pair.obs_names), "n_genes": len(pair.var_names), "device": str(device),
                "determinism": determinism,
                "selected_durations": durations, "resume_supported": False,
                "selection_uses_labels": False, "fresh_full_refit": mode in ("full", "refit")}
    if mode in ("full", "refit"):
        full = np.arange(len(pair.obs_names), dtype=np.int64)
        prepared = prepare_pair(pair, full, config)
        model, _, step, graph = _fit_stages(pair, prepared, config, output_dir / "refit", full,
                                           np.empty(0, dtype=np.int64), hashes, device, durations)
        save_embeddings(output_dir / "embedding.npz", model, prepared, pair, graph,
                        spatial_enabled=config.spatial_enabled and durations["spatial"] > 0,
                        batch_size=config.batch_size)
        metadata["refit_optimizer_steps"] = step
        metadata["embeddings_path"] = str(output_dir / "embedding.npz")
    if device.type == "cuda":
        metadata["cuda_peak_memory_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        metadata["cuda_peak_memory_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        metadata["cuda_device_name"] = torch.cuda.get_device_name(device)
    metadata["torch_version"] = torch.__version__
    metadata["numpy_version"] = np.__version__
    _json_write(output_dir / "metadata.json", metadata)
    print(json.dumps({"status": "complete", "output_dir": str(output_dir), "selected_durations": durations}), flush=True)
    return metadata
