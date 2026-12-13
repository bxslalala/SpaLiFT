"""P-weighted molecular score matching; chunking preserves all pair gradients."""
import torch
from torch.utils.checkpoint import checkpoint
from .bridge import BridgeSchedule,bridge_sample,bridge_noise,normalized_score_target

def _mask(mask,x):
    if mask is None: return torch.ones_like(x,dtype=torch.bool)
    if mask.ndim==1: mask=mask[None,:].expand_as(x)
    if mask.shape!=x.shape or mask.dtype!=torch.bool:
        raise ValueError("feature mask must be boolean with matching shape")
    return mask

def bridge_loss(model,source,target,source_modality,target_modality,target_slice,*,
                paired,source_mask=None,target_mask=None,loss_mask=None,
                schedule=BridgeSchedule(),chunk_size=32,times=None,noise=None,
                time_generator=None,noise_generator=None,source_he=None,target_he=None):
    if paired and (source_he is not None or target_he is not None):
        raise ValueError('H&E conditioning requires an unpaired correspondence task')
    if isinstance(chunk_size,bool) or not isinstance(chunk_size,int) or chunk_size<1:
        raise ValueError("chunk_size must be positive")
    schedule.validate_dtype(source.dtype)
    sm=_mask(source_mask,source);tm=_mask(target_mask,target)
    lm=tm if loss_mask is None else tm & _mask(loss_mask,target)
    if not lm.any(1).all():
        raise ValueError("every target row needs at least one loss feature")
    clean_target=torch.where(tm,target,0)
    if not torch.isfinite(clean_target).all():
        raise ValueError("available target values must be finite")
    z=model.encode(source,source_modality,sm)
    endpoints=model.decode(z,target_modality)
    if paired:
        if len(source)!=len(target): raise ValueError("paired rows must match")
        si=torch.arange(len(source),device=source.device);tj=si
        weights=source.new_ones(len(source))
    else:
        zt=model.encode(clean_target,target_modality,tm)
        p=model.correspondence(z,zt,source_he,target_he)
        si=torch.arange(len(source),device=source.device).repeat_interleave(len(target))
        tj=torch.arange(len(target),device=source.device).repeat(len(source))
        weights=p.flatten()
    count=len(si)
    if times is not None and times.shape!=(count,): raise ValueError("times shape mismatch")
    if noise is not None and noise.shape!=(count,source.shape[1]): raise ValueError("noise shape mismatch")
    numerator=source.new_zeros(())
    # The network activations, molecular pair states and random noise are recomputed
    # during backward instead of retained for the entire N_source*N_target product.
    for start in range(0,count,chunk_size):
        end=min(start+chunk_size,count)
        a=clean_target[tj[start:end]];b=endpoints[si[start:end]]
        selected=lm[tj[start:end]]
        t=(torch.rand(end-start,device=source.device,dtype=source.dtype,generator=time_generator)*(1-2*schedule.eps)+schedule.eps
           if times is None else times[start:end])
        if torch.any((t<=0)|(t>=1)): raise ValueError("loss times must be strictly interior")
        fixed_noise=None if noise is None else noise[start:end]
        # Checkpoint restores PyTorch's global RNG, but not explicit generators.
        # Replay a small per-chunk RNG state instead of retaining every pair's
        # noise matrix.  The caller's stream advances only during forward.
        chunk_generator=None
        chunk_noise_state=None
        if fixed_noise is None and noise_generator is not None:
            chunk_noise_state=noise_generator.get_state()
            chunk_generator=torch.Generator(device=source.device)
            chunk_generator.set_state(chunk_noise_state)
        # Bind per-chunk constants: checkpoint recomputes after this loop advances.
        def per_pair(a,b,t,selected,fixed_noise=fixed_noise,
                     chunk_generator=chunk_generator,chunk_noise_state=chunk_noise_state):
            if chunk_generator is not None:
                chunk_generator.set_state(chunk_noise_state)
            eps=(bridge_noise(a,schedule.noise_family,generator=chunk_generator)
                 if fixed_noise is None else fixed_noise)
            state=bridge_sample(a,b,t,eps,schedule)
            u=model.scaled_score(state,t,b,target_modality,target_slice)
            errors=(u-normalized_score_target(eps,schedule.noise_family)).square()
            return torch.where(selected,errors,0).sum(1)/selected.sum(1)
        if torch.is_grad_enabled():
            losses=checkpoint(per_pair,a,b,t,selected,use_reentrant=False)
        else:
            losses=per_pair(a,b,t,selected)
        if chunk_generator is not None:
            noise_generator.set_state(chunk_generator.get_state())
        numerator=numerator+(weights[start:end]*losses).sum()
    result=numerator/weights.sum()
    if not torch.isfinite(result): raise ValueError("nonfinite score loss")
    return result
