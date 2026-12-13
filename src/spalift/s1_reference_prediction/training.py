"""Train a paired endpoint predictor with optional cross-slice Pij-weighted DSM."""
from pathlib import Path
import hashlib
import json
import math

import torch
import numpy as np

from ..model import SpaLIFT
from ..objectives import bridge_loss
from ..histology import load_he
from .data import TASK_LAYOUTS
from .endpoint import MODALITY_IDS, input_dropout_mask, predict, prediction_loss


BRIDGE_INTERVAL = 4
DEFAULT_PIJ_WEIGHT = 0.05
PIJ_BATCH_SIZE = 8  # Up to 8 x 8 pairs, like the 64 terms of a paired DSM step.


def _coverage(summary):
    valid, eligible = summary["valid_gene_count"], summary["eligible_gene_count"]
    if (isinstance(valid, (bool, np.bool_)) or isinstance(eligible, (bool, np.bool_))
            or not isinstance(valid, (int, np.integer)) or not isinstance(eligible, (int, np.integer))
            or not 0 <= valid <= eligible):
        raise ValueError("correlation coverage counts are invalid")
    correlation = summary.get("gene_pearson_mean")
    correlation = 0. if correlation is None else float(correlation)
    if not math.isfinite(correlation):
        correlation = 0.
    if not -1.00000001 <= correlation <= 1.00000001:
        raise ValueError("gene Pearson must lie in [-1,1]")
    return float(np.clip(correlation, -1., 1.) * valid / eligible) if eligible else 0.


def coverage_adjusted_score(summary, mean_summary):
    """Lower is better; undefined predicted correlations contribute zero."""
    rmse, reference = float(summary["rmse"]), float(mean_summary["rmse"])
    if not math.isfinite(rmse) or not math.isfinite(reference) or min(rmse, reference) < 0:
        raise ValueError("RMSE values must be finite and nonnegative")
    relative = rmse / reference if reference > 0 else (0. if rmse == 0 else math.inf)
    return float(relative + .25 * (1. - _coverage(summary)))


def fast_profile_summary(prediction, truth, feature_mask):
    """Pearson/error statistics using the same positive centered-SS rule as full metrics."""
    prediction, truth, mask = np.asarray(prediction), np.asarray(truth), np.asarray(feature_mask)
    if prediction.ndim != 2 or prediction.shape != truth.shape or not len(truth):
        raise ValueError("validation profiles must have equal nonempty matrix shapes")
    if mask.dtype != np.bool_ or mask.shape != (truth.shape[1],) or not mask.any():
        raise ValueError("evaluation mask must select available genes")
    # Accumulate by gene so validation does not allocate several full
    # double-precision copies of the held-out profiles.
    selected = np.flatnonzero(mask)
    squared_error = absolute_error = correlation_sum = predicted_ss = observed_ss = 0.
    valid_count = eligible_count = 0
    for start in range(0, len(selected), 512):
        columns = selected[start:start + 512]
        p = np.asarray(prediction[:, columns], np.float64)
        y = np.asarray(truth[:, columns], np.float64)
        if not np.isfinite(p).all() or not np.isfinite(y).all():
            raise ValueError("validation profiles must be finite")
        error = p - y
        squared_error += float(np.sum(error * error))
        absolute_error += float(np.sum(np.abs(error)))
        p -= p.mean(0)
        y -= y.mean(0)
        pss, yss = np.sum(p * p, axis=0), np.sum(y * y, axis=0)
        valid = (pss > 0) & (yss > 0)
        correlations = np.sum(p[:, valid] * y[:, valid], axis=0) / np.sqrt(pss[valid] * yss[valid])
        correlation_sum += float(np.clip(correlations, -1., 1.).sum())
        valid_count += int(valid.sum())
        eligible_count += int((yss > 0).sum())
        predicted_ss += float(pss.sum())
        observed_ss += float(yss.sum())
    size = len(truth) * len(selected)
    summary = dict(rmse=math.sqrt(squared_error / size), mae=absolute_error / size,
                   gene_pearson_mean=correlation_sum / valid_count if valid_count else None,
                   valid_gene_count=valid_count, eligible_gene_count=eligible_count,
                   defined_correlation_coverage=valid_count / eligible_count if eligible_count else None,
                   feature_count=len(selected), spot_count=len(truth),
                   prediction_variance_ratio=predicted_ss / observed_ss if observed_ss > 0 else None)
    summary["coverage_adjusted_pearson"] = _coverage(summary)
    return summary


def _safe(value):
    return float(value) if math.isfinite(float(value)) else None


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _schema(record):
    direction = record.get("direction")
    if direction not in TASK_LAYOUTS:
        raise ValueError("unsupported S1 prediction direction")
    layout = TASK_LAYOUTS[direction]
    paired = list(layout["paired_slices"])
    query = layout["query_key"]
    source = query.split("/")[1]
    target = layout["forbidden_key"].split("/")[1]
    keys = [f"{sample}/{modality}" for sample in paired for modality in ("rna", "atac")] + [query]
    sample_ids = {sample: index for index, sample in enumerate(sorted({key.split('/')[0] for key in keys}))}
    weights = {sample: 1.0 / len(paired) for sample in paired}
    if (record.get("paired_slices") != paired or record.get("query_key") != query
            or record.get("slice_ids") != sample_ids):
        raise ValueError("S1 sample/context layout or dynamic slice mapping disagrees")
    if any(type(index) != int for index in record["slice_ids"].values()):
        raise ValueError("sample indices must be integers")
    actual_weights = record.get("validation_weights", {})
    if set(actual_weights) != set(weights) or any(
            not isinstance(actual_weights[sample], (float, int))
            or not math.isfinite(actual_weights[sample])
            or not math.isclose(actual_weights[sample], value, rel_tol=0, abs_tol=1e-12)
            for sample, value in weights.items()):
        raise ValueError("each S1 reference must have validation weight 0.5")
    return keys, source, target


def _validate(bundle):
    keys, source, target = _schema(bundle)
    contexts = bundle["contexts"]
    if set(contexts) != set(keys):
        raise ValueError("expected two paired S1 references and the query source only")
    reference = contexts[keys[0]]
    for key in keys:
        context = contexts[key]
        if context.key != key or not np.array_equal(context.genes, reference.genes):
            raise ValueError("context identity or ordered genes disagree")
        train, val = np.asarray(context.train_indices), np.asarray(context.val_indices)
        test = np.asarray(context.test_indices) if context.test_indices is not None else np.array([], dtype=int)
        combined = np.concatenate((train, val))
        if not len(train) or len(test) or combined.dtype.kind not in "iu":
            raise ValueError("S1 tasks require train/validation indices and no internal test subset")
        if (np.any(combined < 0) or np.any(combined >= len(context.spots))
                or len(np.unique(combined)) != len(combined)):
            raise ValueError("training and validation rows must be valid and disjoint")
        if key == bundle["query_key"]:
            if len(val) or len(train) != len(context.spots):
                raise ValueError("query source adaptation must use all rows")
        elif not len(val):
            raise ValueError("every paired anchor needs validation rows")
    for sample in bundle["paired_slices"]:
        a, b = contexts[f"{sample}/rna"], contexts[f"{sample}/atac"]
        if any(not np.array_equal(getattr(a, field), getattr(b, field))
               for field in ("spots", "train_indices", "val_indices", "coordinates")):
            raise ValueError("paired identities, coordinates and split membership must match within each sample")
    if set(bundle["preprocessors"]) != set(MODALITY_IDS):
        raise ValueError("both task-specific preprocessors are required")
    for modality in MODALITY_IDS:
        if not np.array_equal(bundle["evaluation_masks"][modality], bundle["preprocessors"][modality].available):
            raise ValueError("main evaluation must include all annotation-available genes")
    return keys, source, target


def load_prediction_model(path, device):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("format") != "s1-reference-v1":
        raise ValueError("expected an S1-only checkpoint, retrain with the two S1 references")
    keys, _, _ = _schema(state)
    architecture = state["architecture"]
    if (state.get("modality_ids") != MODALITY_IDS or state.get("contexts") != keys
            or architecture.get("n_slices") != len(state["slice_ids"])
            or architecture.get("n_modalities") != len(MODALITY_IDS)
            or architecture.get("n_features") != len(state.get("genes", []))):
        raise ValueError("checkpoint source contexts and architecture disagree")
    if bool(architecture.get('he_dim')) != bool(state.get('he_audit')):
        raise ValueError('checkpoint H&E inputs disagree with architecture')
    model = SpaLIFT(**architecture)
    model.load_state_dict(state["model_state"], strict=True)
    model.to(device).eval()
    return model, state


def validate_pij(pij_weight, max_updates, warmup):
    if (isinstance(pij_weight, bool) or not isinstance(pij_weight, (int, float))
            or not math.isfinite(pij_weight) or pij_weight < 0):
        raise ValueError("pij_weight must be finite and nonnegative")
    if pij_weight and max_updates < warmup + BRIDGE_INTERVAL:
        raise ValueError(f"pij_weight requires at least warmup + {BRIDGE_INTERVAL} updates")


def train_task(bundle, output_dir, seed=42, max_updates=1800,
               validation_interval=100, patience=5, warmup=100, device="cuda", hidden_dims=(512, 256),
               *, pij_weight=DEFAULT_PIJ_WEIGHT, he_manifest=None):
    """Fit one direction and seed from the five observed contexts.

    By default, training adds a differentiable bridge between independent
    query-source and reference target batches, alternating between the two
    S1 references on successive bridge updates. Set pij_weight=0 to
    disable this term while keeping the paired objectives.
    """
    for name, value in (("max_updates", max_updates), ("validation_interval", validation_interval), ("patience", patience)):
        if type(value) != int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(warmup) != int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")
    validate_pij(pij_weight, max_updates, warmup)
    keys, source, target = _validate(bundle)
    if pij_weight and any(len(bundle["contexts"][f"{sample}/{target}"].train_indices) < 2
                          for sample in bundle["paired_slices"]):
        raise ValueError("pij requires at least two training candidates in each S1 reference")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    he, he_audit, he_dim = {}, {}, 0
    if he_manifest is not None:
        if not pij_weight:
            raise ValueError('H&E requires a positive pij_weight')
        for key in [bundle['query_key'], *(f'{sample}/{target}' for sample in bundle['paired_slices'])]:
            context = bundle['contexts'][key]
            features, he_audit[context.slice] = load_he(he_manifest, context.slice, context.spots, context.coordinates)
            if he_dim and features.shape[1] != he_dim:
                raise ValueError('H&E feature dimensions disagree across slices')
            he_dim = features.shape[1]
            he[key] = features
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "data_access_and_splits.json", bundle["audit"])
    devices = ([torch.cuda.current_device() if device.index is None else device.index] if device.type == "cuda" else [])
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        return _train(bundle, output, keys, source, target, seed,
                      max_updates, validation_interval, patience, warmup, device, hidden_dims,
                      float(pij_weight), he, he_audit, he_dim)


def _train(bundle, output, keys, source, target, seed,
           max_updates, validation_interval, patience, warmup, device, hidden_dims,
           pij_weight, he, he_audit, he_dim):
    contexts, pres = bundle["contexts"], bundle["preprocessors"]
    paired, slice_ids = bundle["paired_slices"], bundle["slice_ids"]
    validation_weights = dict(bundle["validation_weights"])
    sampling_weights = {sample: 1.0 / len(paired) for sample in paired}
    # Keep anchor choice independent of batch and auxiliary-task RNG consumption.
    anchor_rng = np.random.default_rng(seed)
    batch_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    hvg = np.asarray(bundle["hvg_indices"], dtype=np.int64)
    available = {key: torch.as_tensor(contexts[key].available, device=device) for key in keys}
    model = SpaLIFT(len(contexts[keys[0]].genes), 2, len(slice_ids), latent_dim=64,
                    hidden_dims=tuple(hidden_dims), heads=4, encoder_feature_indices=hvg.tolist(), he_dim=he_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    used = {key: set() for key in keys}
    anchor_updates = {sample: 0 for sample in paired}
    bridge_tasks = [(f"{sample}/{a}", f"{sample}/{b}") for sample in paired
                    for a, b in (("rna", "atac"), ("atac", "rna"))] + [(key, key) for key in keys]
    bridge_counts = {f"{a}->{b}": 0 for a, b in bridge_tasks}
    trained_slices, bridge_updates = set(), 0
    query_key = bundle["query_key"]
    pij_updates = 0
    if pij_weight:
        # Keep paired batches, dropout and the existing DSM draws identical in both arms.
        pij_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        pij_time = torch.Generator(device=device).manual_seed(seed + 103)
        pij_noise = torch.Generator(device=device).manual_seed(seed + 104)
        for sample in paired:
            bridge_counts[f"{query_key}->{sample}/{target}"] = 0
    audit = bundle["audit"]
    audit_hash = hashlib.sha256(json.dumps(audit, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    target_pre = pres[target]
    support = target_pre.available & (target_pre.mean > 0)
    target_sum = np.zeros(len(support), dtype=np.float64)
    target_rows = 0
    for sample in paired:
        context = contexts[f"{sample}/{target}"]
        normalized = target_pre.log_normalize(context.matrix[context.train_indices])
        target_sum += np.asarray(normalized.sum(0)).ravel()
        target_rows += len(context.train_indices)
    pooled_mean = (target_sum / target_rows).astype(np.float32)
    evaluation_mask = bundle["evaluation_masks"][target]
    validation = {}
    for sample in paired:
        context = contexts[f"{sample}/{target}"]
        truth = target_pre.log_normalize(context.matrix[context.val_indices]).toarray().astype(np.float32)
        validation[sample] = dict(truth=truth, indices=context.val_indices,
            mean_summary=fast_profile_summary(np.broadcast_to(pooled_mean, truth.shape), truth, evaluation_mask))
    best, best_score, stale, history = None, math.inf, 0, []

    def choose_indices(key, size=64, rng=batch_rng):
        rows = contexts[key].train_indices
        return rng.choice(rows, size=min(size, len(rows)), replace=False)

    def batch(key, rows):
        used[key].update(map(int, rows))
        # Densify only the sampled rows, not all five full-gene matrices.
        context = contexts[key]
        return torch.as_tensor(context.batch(rows, pres[context.modality]), device=device)

    def endpoint(x, source_key, target_key, dropout=0.):
        mask = input_dropout_mask(available[source_key], hvg, len(x), dropout)
        z = model.encode(x, MODALITY_IDS[contexts[source_key].modality], mask)
        return model.decode(z, MODALITY_IDS[contexts[target_key].modality])

    def save_checkpoint(step, selection):
        state = dict(format="s1-reference-v1", direction=bundle["direction"], contexts=keys,
                     paired_slices=paired, query_key=bundle["query_key"],
                     slice_ids=dict(slice_ids), slices=sorted(slice_ids), modality_ids=dict(MODALITY_IDS),
                     modalities=["atac", "rna"], architecture=model.architecture,
                     model_state={name: value.detach().cpu() for name, value in model.state_dict().items()},
                     preprocessing={modality: pre.state() for modality, pre in pres.items()},
                     genes=contexts[keys[0]].genes.tolist(), seed=seed, step=step, input_dropout=.1,
                     sampling_weights=sampling_weights,
                     validation_weights=validation_weights, selection=selection,
                     training_target_nonzero=torch.as_tensor(support),
                     pij_weight=pij_weight, pij_updates=pij_updates,
                     trained_score_slices=sorted(trained_slices), bridge_task_counts=dict(bridge_counts),
                     audit_semantic_hashes=dict(audit.get("semantic_sha256", {})),
                     semantic_hash_version=audit.get("semantic_hash_version"), audit_sha256=audit_hash)
        if he_audit:
            state["he_audit"] = he_audit
        path = output / "best_prediction.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    for step in range(1, max_updates + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sample = str(anchor_rng.choice(paired, p=[sampling_weights[s] for s in paired]))
        source_key, target_key = f"{sample}/{source}", f"{sample}/{target}"
        rows = choose_indices(source_key)
        x, y = batch(source_key, rows), batch(target_key, rows)
        primary = prediction_loss(endpoint(x, source_key, target_key, .1), y, available[target_key], hvg)
        reverse = prediction_loss(endpoint(y, target_key, source_key), x, available[source_key], hvg)
        auxiliary_key = keys[(step - 1) % len(keys)]
        auxiliary = batch(auxiliary_key, choose_indices(auxiliary_key))
        reconstruction = prediction_loss(endpoint(auxiliary, auxiliary_key, auxiliary_key), auxiliary,
                                         available[auxiliary_key], hvg, correlation_weight=0.)
        total = primary + .25 * reverse + .25 * reconstruction
        bridge = pij_loss = None
        if step > warmup and (step - warmup) % BRIDGE_INTERVAL == 0:
            a, b = bridge_tasks[bridge_updates % len(bridge_tasks)]
            bridge_rows = choose_indices(a)
            bridge_source = batch(a, bridge_rows)
            bridge_target = bridge_source if a == b else batch(b, bridge_rows)
            bridge = bridge_loss(model, bridge_source, bridge_target,
                                 MODALITY_IDS[contexts[a].modality], MODALITY_IDS[contexts[b].modality],
                                 slice_ids[contexts[b].slice], paired=True, source_mask=available[a], target_mask=available[b])
            total = total + .05 * bridge
            bridge_counts[f"{a}->{b}"] += 1
            trained_slices.add(contexts[b].slice)
            bridge_updates += 1
            if pij_weight:
                # Keep a single target-slice condition per DSM batch. Cycle
                # references independently of the paired-supervision sampler.
                reference_slice = paired[pij_updates % len(paired)]
                reference_key = f"{reference_slice}/{target}"
                query_rows = choose_indices(query_key, PIJ_BATCH_SIZE, pij_rng)
                reference_rows = choose_indices(reference_key, PIJ_BATCH_SIZE, pij_rng)
                query = batch(query_key, query_rows)
                reference = batch(reference_key, reference_rows)
                conditioning = {}
                if he:
                    conditioning = dict(source_he=torch.as_tensor(he[query_key][query_rows], device=device),
                                        target_he=torch.as_tensor(he[reference_key][reference_rows], device=device))
                pij_loss = bridge_loss(model, query, reference, MODALITY_IDS[source], MODALITY_IDS[target],
                                       slice_ids[reference_slice], paired=False,
                                       source_mask=available[query_key], target_mask=available[reference_key],
                                       time_generator=pij_time, noise_generator=pij_noise, **conditioning)
                total = total + pij_weight * pij_loss
                bridge_counts[f"{query_key}->{reference_key}"] += 1
                trained_slices.add(reference_slice)
                pij_updates += 1
        if not torch.isfinite(total):
            raise ValueError("nonfinite training loss")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        anchor_updates[sample] += 1
        if step % validation_interval and step != max_updates:
            continue
        # A pre-bridge checkpoint cannot represent a run with learned correspondence.
        if pij_weight and not pij_updates:
            continue
        anchors, scores = {}, {}
        for anchor in paired:
            data, key = validation[anchor], f"{anchor}/{source}"
            calibrated = np.empty_like(data["truth"])
            negative = 0
            for start in range(0, len(calibrated), 64):
                rows = slice(start, start + 64)
                validation_x = contexts[key].batch(data["indices"][rows], pres[source])
                standardized = predict(model, validation_x, source, target, contexts[key].available, device)
                raw = target_pre.inverse(standardized)
                negative += int((raw[:, evaluation_mask] < 0).sum())
                calibrated[rows] = np.maximum(raw, 0.)
            calibrated[:, ~support] = 0.
            metrics = fast_profile_summary(calibrated, data["truth"], evaluation_mask)
            metrics["negative_fraction_before_clip"] = negative / (len(calibrated) * metrics["feature_count"])
            value = coverage_adjusted_score(metrics, data["mean_summary"])
            scores[anchor] = value
            anchors[anchor] = dict(score=_safe(value), summary=metrics, mean_summary=data["mean_summary"])
        aggregate = float(sum(validation_weights[sample] * scores[sample] for sample in paired))
        selection = dict(score=_safe(aggregate), aggregate_score=_safe(aggregate), anchors=anchors,
                         method="endpoint_rule_D", weighting="fixed_sample_weights", validation_weights=validation_weights,
                         correlation="mean_defined_Pearson * valid_gene_count / truth_variable_gene_count")
        improved = math.isfinite(aggregate) and (best is None or aggregate < best_score - 1e-8)
        if improved:
            best_score, stale = aggregate, 0
            best = dict(step=step, score=aggregate, selection=selection, pij_updates=pij_updates)
            save_checkpoint(step, selection)
        elif step >= warmup:
            stale += 1
        record = dict(step=step, training_loss=float(total.detach().cpu()), primary_loss=float(primary.detach().cpu()),
                      reverse_loss=float(reverse.detach().cpu()), reconstruction_loss=float(reconstruction.detach().cpu()),
                      bridge_loss=float(bridge.detach().cpu()) if bridge is not None else None,
                      pij_loss=float(pij_loss.detach().cpu()) if pij_loss is not None else None,
                      pij_updates=pij_updates,
                      aggregate_score=_safe(aggregate), anchors=anchors, improved=improved, stale=stale)
        history.append(record)
        _write_json(output / "history.json", history)
        print(json.dumps(dict(direction=bundle["direction"], seed=seed,
                              step=step, aggregate_score=_safe(aggregate), anchor_updates=anchor_updates,
                              pij_updates=record["pij_updates"]), allow_nan=False), flush=True)
        if step >= warmup and stale >= patience:
            break
    if best is None:
        raise ValueError("no finite validation selection score; no prediction checkpoint is publishable")
    checkpoint = str((output / "best_prediction.pt").resolve())
    summary = dict(direction=bundle["direction"], seed=seed, input_dropout=.1,
                   paired_slices=paired, query_key=query_key,
                   actual_steps=step, requested_updates=max_updates, stopped_early=step < max_updates,
                   validation_interval=validation_interval, patience=patience, warmup=warmup,
                   sampling_weights=sampling_weights, validation_weights=validation_weights, slice_ids=dict(slice_ids),
                   anchor_updates=anchor_updates, bridge_updates=bridge_updates, bridge_task_counts=bridge_counts,
                   pij_weight=pij_weight, pij_updates=pij_updates, pij_batch_size=PIJ_BATCH_SIZE,
                   trained_score_slices=sorted(trained_slices), training_rows_used={key: sorted(rows) for key, rows in used.items()},
                   best=best, history=history, checkpoint_path=checkpoint, checkpoints={"prediction": checkpoint},
                   audit_semantic_hashes=dict(audit.get("semantic_sha256", {})), audit_sha256=audit_hash,
                   training_target_nonzero_count=int(support.sum()), learning_rate=1e-4, batch_size=64)
    if he_audit:
        summary["he_audit"] = he_audit
    _write_json(output / "training_summary.json", summary)
    return summary
